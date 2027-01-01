from __future__ import annotations

import asyncio
import os
import re
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from .config import ROOT_DIR, settings
from .registry import AttachedLora, ModelEntry, ModelLaunchConfig, registry
from .telemetry import telemetry

# Regexes to parse live llama-server stderr/stdout performance & memory diagnostics
_RE_LIVE_PREFILL = re.compile(
    r"prompt processing,\s*n_tokens\s*=\s*(\d+),\s*progress\s*=\s*([\d.]+),\s*t\s*=\s*([\d.]+)\s*s\s*/\s*([\d.]+)\s*tokens per second"
)
_RE_PROMPT_EVAL = re.compile(
    r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*,\s*([\d.]+)\s*tokens per second"
)
_RE_DECODE_EVAL = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*,\s*([\d.]+)\s*tokens per second"
)
_RE_OFFLOAD = re.compile(r"offloaded\s+(\d+/\d+)\s+layers to GPU")
_RE_MODEL_BUF = re.compile(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s*MiB")
_RE_KV_BUF = re.compile(r"CUDA0 KV buffer size\s*=\s*([\d.]+)\s*MiB")
_RE_SLOTS_INIT = re.compile(r"n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+),\s*kv_unified\s*=\s*'?(true|false)'?")


def build_llama_args(
    entry: ModelEntry,
    cfg: ModelLaunchConfig,
    resolved_loras: list[AttachedLora],
) -> list[str]:
    """Build hardware-optimized llama-server CLI flags for a model & its attached LoRAs."""
    args: list[str] = [
        "-m",
        entry.path,
        "--host",
        settings.llama_host,
        "--port",
        str(settings.llama_port),
        "-c",
        str(cfg.ctx_size),
        "-fa",
        cfg.flash_attn,
        "-ctk",
        cfg.cache_type_k,
        "-ctv",
        cfg.cache_type_v,
        "-b",
        str(cfg.batch_size),
        "-ub",
        str(cfg.ubatch_size),
        "-np",
        str(cfg.parallel_slots),
        "-t",
        str(cfg.threads),
        "-cram",
        str(cfg.cache_ram_mb),
        "-sps",
        f"{cfg.slot_prompt_similarity:.2f}",
        "--temp",
        f"{cfg.temp:.3g}",
        "--top-p",
        f"{cfg.top_p:.3g}",
        "--top-k",
        str(cfg.top_k),
        "--reasoning-format",
        cfg.reasoning_format,
        "--jinja",
        "--metrics",
        "--slots",
        "--no-webui",
    ]

    # GPU offload + auto VRAM fit
    if cfg.fit == "on":
        args.extend(["-fit", "on", "-fitt", str(cfg.fit_target_mb)])
    else:
        args.extend(["-fit", "off"])

    if cfg.ngl and cfg.ngl.lower() != "auto":
        args.extend(["-ngl", cfg.ngl])

    # Batching, unified KV & prompt cache
    args.append("-cb" if cfg.cont_batching else "-nocb")
    args.append("-kvu" if cfg.kv_unified else "-no-kvu")
    args.append("--cache-prompt" if cfg.cache_prompt else "--no-cache-prompt")
    args.append("--repack" if cfg.repack else "--no-repack")
    args.append("--op-offload" if cfg.op_offload else "--no-op-offload")

    if cfg.mlock:
        args.append("--mlock")
    if cfg.no_mmap:
        args.append("--no-mmap")

    # MoE CPU offloading (for huge MoE models)
    if cfg.cpu_moe:
        args.append("--cpu-moe")
    elif cfg.n_cpu_moe > 0:
        args.extend(["--n-cpu-moe", str(cfg.n_cpu_moe)])

    if cfg.reasoning_effort:
        args.extend(["--reasoning-effort", cfg.reasoning_effort])

    # Speculative decoding (either zero-VRAM ngram lookup or draft model)
    if cfg.spec_type and cfg.spec_type != "none":
        if cfg.spec_type.startswith("ngram-"):
            args.extend(["--spec-type", cfg.spec_type])
        elif cfg.spec_type.startswith("draft-") and cfg.drafter_path and Path(cfg.drafter_path).is_file():
            args.extend(
                [
                    "--spec-type",
                    cfg.spec_type,
                    "-md",
                    cfg.drafter_path,
                    "--spec-draft-n-max",
                    str(cfg.spec_draft_n_max),
                    "-ngld",
                    "999",
                ]
            )

    # Runtime LoRA adapters: load via --lora + --lora-init-without-apply, then apply scales
    # live via POST /lora-adapters (avoids Windows ':' parsing bug & enables instant hot-toggling)
    valid_lora_paths: list[str] = []
    for item in resolved_loras:
        if Path(item.path).is_file():
            valid_lora_paths.append(registry.relative_or_abs_path(item.path))
    if valid_lora_paths:
        args.extend(["--lora", ",".join(valid_lora_paths), "--lora-init-without-apply"])

    return args


class LlamaServerManager:
    """Manages llama-server subprocess lifecycle, model hot-switching, and live LoRA scaling."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._reader_tasks: list[asyncio.Task[Any]] = []
        self._watch_task: Optional[asyncio.Task[Any]] = None

        self.status: str = "stopped"  # stopped | loading | ready | switching | error
        self.current_model_id: Optional[str] = None
        self.target_model_id: Optional[str] = None
        self.last_error: str = ""
        self.started_at: Optional[float] = None
        self.load_time_ms: float = 0.0
        self.launch_command: list[str] = []
        self.loaded_loras: list[dict[str, Any]] = []  # [{id, lora_id, path, scale, enabled}]
        self.binary_path: Optional[Path] = settings.resolved_llama_bin

    def get_state(self) -> dict[str, Any]:
        active_cfg = None
        if self.current_model_id:
            entry = registry.get_model(self.current_model_id)
            if entry:
                c = entry.config
                active_cfg = {
                    "ctx_size": c.ctx_size,
                    "parallel_slots": c.parallel_slots,
                    "cache_type_k": c.cache_type_k,
                    "cache_type_v": c.cache_type_v,
                    "flash_attn": c.flash_attn,
                    "kv_unified": c.kv_unified,
                    "batch_size": c.batch_size,
                    "ubatch_size": c.ubatch_size,
                    "spec_type": c.spec_type,
                    "ngl": c.ngl,
                    "size_gb": entry.size_gb,
                    "quantization": entry.quantization,
                    "architecture": entry.architecture,
                    "block_count": entry.block_count,
                }
        return {
            "status": self.status,
            "current_model_id": self.current_model_id,
            "target_model_id": self.target_model_id,
            "last_error": self.last_error,
            "pid": self._proc.pid if self._proc and self._proc.returncode is None else None,
            "started_at": self.started_at,
            "uptime_s": round(time.time() - self.started_at, 1) if self.started_at and self.status == "ready" else 0.0,
            "load_time_ms": round(self.load_time_ms, 1),
            "loaded_loras": self.loaded_loras,
            "active_config": active_cfg,
            "binary_path": str(self.binary_path) if self.binary_path else "",
            "llama_url": settings.llama_base_url,
            "launch_command": " ".join(self.launch_command),
        }

    def preview_command(self, model_id: str, config_override: Optional[ModelLaunchConfig] = None) -> str:
        entry = registry.get_model(model_id)
        if not entry:
            return ""
        cfg = config_override or entry.config
        bin_str = str(self.binary_path or "llama-server.exe")
        args = build_llama_args(entry, cfg, cfg.loras)
        return " ".join([f'"{bin_str}"' if " " in bin_str else bin_str] + [f'"{a}"' if " " in a else a for a in args])

    async def _broadcast_state(self) -> None:
        await telemetry.broadcast({"type": "engine_state", "engine": self.get_state()})

    async def _terminate_current(self) -> None:
        if self._watch_task:
            self._watch_task.cancel()
            try:
                await self._watch_task
            except asyncio.CancelledError:
                pass
            self._watch_task = None

        proc = self._proc
        self._proc = None
        if proc and proc.returncode is None:
            telemetry.add_log("gateway", f"Stopping llama-server (PID {proc.pid}) to release VRAM...", level="info")
            try:
                proc.terminate()
                await asyncio.wait_for(proc.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                telemetry.add_log("gateway", f"Force-killing llama-server (PID {proc.pid})", level="warn")
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass

        for t in self._reader_tasks:
            t.cancel()
        if self._reader_tasks:
            await asyncio.gather(*self._reader_tasks, return_exceptions=True)
        self._reader_tasks.clear()

        self.loaded_loras = []
        self.started_at = None
        telemetry.vram_model_mb = 0.0
        telemetry.vram_kv_mb = 0.0
        telemetry.offloaded_layers = ""
        telemetry.live_prefill_active = False
        telemetry.live_decode_active = False

    async def unload_model(self) -> dict[str, Any]:
        async with self._lock:
            await self._terminate_current()
            self.status = "stopped"
            self.current_model_id = None
            self.target_model_id = None
            self.last_error = ""
            self.launch_command = []
            telemetry.add_log("gateway", "Model unloaded; VRAM freed.", level="info")
            await self._broadcast_state()
            return self.get_state()

    async def load_model(
        self,
        model_id: str,
        *,
        force_reload: bool = False,
        lora_overrides: Optional[list[AttachedLora]] = None,
    ) -> dict[str, Any]:
        async with self._lock:
            entry = registry.get_model(model_id)
            if not entry:
                raise KeyError(f"Model not found: {model_id}")

            if not Path(entry.path).is_file():
                raise FileNotFoundError(f"Model file missing on disk: {entry.path}")

            self.binary_path = settings.resolved_llama_bin
            if not self.binary_path or not self.binary_path.is_file():
                self.status = "error"
                self.last_error = "llama-server.exe not found (set LLAMA_BIN or place in ./bin/llama-cpp/)"
                telemetry.add_log("gateway", self.last_error, level="error")
                await self._broadcast_state()
                raise FileNotFoundError(self.last_error)

            cfg = entry.config
            target_loras = lora_overrides if lora_overrides is not None else cfg.loras

            # If already loaded with the same model & same attached LoRA file paths, just live-update scales!
            if (
                not force_reload
                and self.status == "ready"
                and self.current_model_id == entry.id
                and self._proc
                and self._proc.returncode is None
                and self._same_lora_files(target_loras)
            ):
                if target_loras:
                    await self._apply_lora_scales_unlocked(target_loras)
                return self.get_state()

            was_loaded = self.current_model_id is not None
            self.status = "switching" if was_loaded else "loading"
            self.target_model_id = entry.id
            self.last_error = ""
            await self._broadcast_state()

            await self._terminate_current()
            # Brief settle for CUDA driver VRAM reclamation when switching large models
            if was_loaded:
                await asyncio.sleep(0.4)

            args = build_llama_args(entry, cfg, target_loras)
            cmd = [str(self.binary_path), *args]
            self.launch_command = cmd

            telemetry.add_log(
                "gateway",
                f"Loading model '{entry.id}' ({entry.size_gb} GB, ctx={cfg.ctx_size}, kv={cfg.cache_type_k}/{cfg.cache_type_v}, fa={cfg.flash_attn}, np={cfg.parallel_slots}, loras={len(target_loras)})",
                level="info",
            )

            env = os.environ.copy()
            # Ensure DLLs in llama-server directory are resolvable
            bin_dir = str(self.binary_path.parent)
            env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

            t0 = time.perf_counter()
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(ROOT_DIR),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )

            self._reader_tasks = [
                asyncio.create_task(self._read_stream(self._proc.stdout, "llama")),
                asyncio.create_task(self._read_stream(self._proc.stderr, "llama")),
            ]

            ready = await self._wait_until_ready(self._proc, timeout=180.0)
            if not ready:
                rc = self._proc.returncode if self._proc else -1
                await self._terminate_current()
                self.status = "error"
                self.current_model_id = None
                self.last_error = f"llama-server failed to start for '{entry.id}' (exit code {rc}). Check server logs."
                telemetry.add_log("gateway", self.last_error, level="error")
                await self._broadcast_state()
                raise RuntimeError(self.last_error)

            self.load_time_ms = (time.perf_counter() - t0) * 1000.0
            self.current_model_id = entry.id
            self.target_model_id = None
            self.started_at = time.time()
            self.status = "ready"

            # Sync & apply initial LoRA scales immediately after health check passes
            await self._sync_and_apply_loras_unlocked(target_loras)

            self._watch_task = asyncio.create_task(self._watch_process(self._proc))
            telemetry.add_log(
                "gateway",
                f"Model '{entry.id}' READY in {self.load_time_ms / 1000.0:.2f}s (PID {self._proc.pid})",
                level="info",
            )
            await self._broadcast_state()
            return self.get_state()

    def _same_lora_files(self, target_loras: list[AttachedLora]) -> bool:
        loaded_paths = [Path(x["path"]).resolve() for x in self.loaded_loras if x.get("path")]
        target_paths = [Path(x.path).resolve() for x in target_loras if Path(x.path).is_file()]
        return loaded_paths == target_paths

    async def _wait_until_ready(self, proc: asyncio.subprocess.Process, timeout: float = 180.0) -> bool:
        deadline = time.monotonic() + timeout
        async with httpx.AsyncClient(timeout=httpx.Timeout(2.0, connect=0.5)) as client:
            while time.monotonic() < deadline:
                if proc.returncode is not None:
                    return False
                try:
                    resp = await client.get(f"{settings.llama_base_url}/health")
                    if resp.status_code == 200:
                        return True
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.25)
        return False

    async def _watch_process(self, proc: asyncio.subprocess.Process) -> None:
        rc = await proc.wait()
        if self._proc is proc:
            self.status = "error" if rc != 0 else "stopped"
            self.last_error = f"llama-server exited unexpectedly with code {rc}" if rc != 0 else ""
            self.current_model_id = None
            self.loaded_loras = []
            telemetry.add_log("gateway", f"llama-server process exited (code={rc})", level="error" if rc != 0 else "info")
            await self._broadcast_state()

    async def _read_stream(self, stream: Optional[asyncio.StreamReader], source: str) -> None:
        if not stream:
            return
        while True:
            raw = await stream.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if not line.strip():
                continue

            level = "info"
            low = line.lower()
            if "error" in low or "failed" in low or "out of memory" in low or "cuda error" in low:
                level = "error"
            elif "warn" in low or " W " in line:
                level = "warn"

            # Parse real-time prefill/decode timings & VRAM usage
            m_live = _RE_LIVE_PREFILL.search(line)
            if m_live:
                level = "timing"
                telemetry.update_live_prefill(
                    tps=float(m_live.group(4)),
                    progress=float(m_live.group(2)),
                    tokens=int(m_live.group(1)),
                )
            else:
                m_pe = _RE_PROMPT_EVAL.search(line)
                if m_pe:
                    level = "timing"
                    telemetry.record_log_prefill_done(
                        prompt_ms=float(m_pe.group(1)),
                        tokens=int(m_pe.group(2)),
                        tps=float(m_pe.group(3)),
                    )
                else:
                    m_de = _RE_DECODE_EVAL.search(line)
                    if m_de:
                        level = "timing"
                        telemetry.record_log_decode_done(
                            decode_ms=float(m_de.group(1)),
                            tokens=int(m_de.group(2)),
                            tps=float(m_de.group(3)),
                        )

            m_off = _RE_OFFLOAD.search(line)
            if m_off:
                telemetry.offloaded_layers = m_off.group(1)
            m_mb = _RE_MODEL_BUF.search(line)
            if m_mb:
                telemetry.vram_model_mb = round(float(m_mb.group(1)), 1)
            m_kv = _RE_KV_BUF.search(line)
            if m_kv:
                telemetry.vram_kv_mb = round(float(m_kv.group(1)), 1)

            telemetry.add_log(source, line, level=level)

    async def _sync_and_apply_loras_unlocked(self, target_loras: list[AttachedLora]) -> None:
        valid = [item for item in target_loras if Path(item.path).is_file()]
        if not valid:
            self.loaded_loras = []
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            try:
                r = await client.get(f"{settings.llama_base_url}/lora-adapters")
                server_adapters = r.json() if r.status_code == 200 else []
            except Exception:
                server_adapters = []

            self.loaded_loras = []
            payload = []
            for idx, item in enumerate(valid):
                adapter_id = server_adapters[idx]["id"] if idx < len(server_adapters) else idx
                eff_scale = float(item.scale) if item.enabled else 0.0
                payload.append({"id": adapter_id, "scale": eff_scale})
                self.loaded_loras.append(
                    {
                        "id": adapter_id,
                        "lora_id": item.lora_id,
                        "path": item.path,
                        "scale": float(item.scale),
                        "enabled": bool(item.enabled),
                    }
                )

            if payload:
                resp = await client.post(f"{settings.llama_base_url}/lora-adapters", json=payload)
                if resp.status_code == 200:
                    telemetry.add_log("gateway", f"Applied {len(payload)} runtime LoRA adapter(s): {payload}", level="info")
                else:
                    telemetry.add_log("gateway", f"POST /lora-adapters returned {resp.status_code}: {resp.text}", level="warn")

    async def _apply_lora_scales_unlocked(self, target_loras: list[AttachedLora]) -> None:
        by_path = {str(Path(x.path).resolve()): x for x in target_loras}
        payload = []
        for loaded in self.loaded_loras:
            p = str(Path(loaded["path"]).resolve())
            if p in by_path:
                loaded["scale"] = float(by_path[p].scale)
                loaded["enabled"] = bool(by_path[p].enabled)
            eff_scale = loaded["scale"] if loaded["enabled"] else 0.0
            payload.append({"id": loaded["id"], "scale": eff_scale})

        if not payload:
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            resp = await client.post(f"{settings.llama_base_url}/lora-adapters", json=payload)
            if resp.status_code != 200:
                raise RuntimeError(f"Failed to update LoRA adapters ({resp.status_code}): {resp.text}")
        telemetry.add_log("gateway", f"Hot-swapped LoRA scales (0ms reload): {payload}", level="info")
        await self._broadcast_state()

    async def apply_live_loras(self, updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Instantly adjust loaded LoRA scales/toggles without restarting llama-server."""
        async with self._lock:
            if self.status != "ready":
                raise RuntimeError("No active model running to apply live LoRAs")
            by_id = {int(u["id"]): u for u in updates if "id" in u}
            by_lora_id = {str(u["lora_id"]): u for u in updates if "lora_id" in u}
            payload = []
            for loaded in self.loaded_loras:
                upd = by_id.get(loaded["id"]) or by_lora_id.get(loaded["lora_id"])
                if upd is not None:
                    if "scale" in upd:
                        loaded["scale"] = float(upd["scale"])
                    if "enabled" in upd:
                        loaded["enabled"] = bool(upd["enabled"])
                eff_scale = loaded["scale"] if loaded["enabled"] else 0.0
                payload.append({"id": loaded["id"], "scale": eff_scale})

            if payload:
                async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                    resp = await client.post(f"{settings.llama_base_url}/lora-adapters", json=payload)
                    if resp.status_code != 200:
                        raise RuntimeError(f"llama-server /lora-adapters error {resp.status_code}: {resp.text}")

            # Persist updated scales back to the current model's config
            if self.current_model_id:
                entry = registry.get_model(self.current_model_id)
                if entry:
                    entry.config.loras = [
                        AttachedLora(
                            lora_id=x["lora_id"],
                            path=x["path"],
                            scale=x["scale"],
                            enabled=x["enabled"],
                        )
                        for x in self.loaded_loras
                    ]
                    registry.update_model_config(entry.id, entry.config)

            telemetry.add_log("gateway", f"Live LoRA update applied (zero restart): {payload}", level="info")
            await self._broadcast_state()
            return self.loaded_loras

    async def ensure_model_ready(self, requested_model: Optional[str] = None) -> tuple[str, Optional[str]]:
        """Ensure the requested model (with optional @lora syntax) is loaded and ready.

        Returns (resolved_model_id, optional_inline_lora_id).
        """
        inline_lora: Optional[str] = None
        target_id = (requested_model or "").strip()

        if "@" in target_id:
            base_part, lora_part = target_id.split("@", 1)
            target_id = base_part.strip()
            inline_lora = lora_part.strip() or None

        if not target_id or target_id.lower() in {"default", "auto", "current"}:
            if self.status == "ready" and self.current_model_id:
                target_id = self.current_model_id
            else:
                initial = registry.resolve_initial_model_id()
                if not initial:
                    raise RuntimeError("No GGUF models available in Hermes or ./models directory")
                target_id = initial

        entry = registry.get_model(target_id)
        if not entry:
            # If user passed an unknown model string while a model is loaded, raise 404 clearly
            raise KeyError(f"Requested model '{target_id}' is not installed locally")

        # If inline @lora was requested and not attached, attach it temporarily or switch cleanly
        if inline_lora:
            lora_entry = registry.get_lora(inline_lora)
            if not lora_entry:
                raise KeyError(f"Requested LoRA adapter '{inline_lora}' not found")
            already_attached = any(
                Path(x["path"]).resolve() == Path(lora_entry.path).resolve() for x in self.loaded_loras
            )
            if not already_attached or self.current_model_id != entry.id or self.status != "ready":
                loras = [
                    AttachedLora(lora_id=lora_entry.id, path=lora_entry.path, scale=1.0, enabled=True)
                ]
                await self.load_model(entry.id, lora_overrides=loras)
            else:
                await self.apply_live_loras(
                    [
                        {
                            "id": x["id"],
                            "enabled": Path(x["path"]).resolve() == Path(lora_entry.path).resolve(),
                            "scale": x["scale"] if x["scale"] > 0 else 1.0,
                        }
                        for x in self.loaded_loras
                    ]
                )
            return entry.id, lora_entry.id

        if self.status != "ready" or self.current_model_id != entry.id:
            await self.load_model(entry.id)

        return entry.id, None


engine = LlamaServerManager()
