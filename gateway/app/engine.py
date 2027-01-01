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


def _normalize_device_arg(gpu_spec: str) -> str:
    """Convert Basalt-style GPU selector ('0', '0,1', 'CUDA0', 'none', 'auto') to llama-server --device."""
    raw = (gpu_spec or "").strip()
    if not raw or raw.lower() == "auto":
        return ""
    if raw.lower() in ("none", "cpu"):
        return "none"
    parts = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        if t.isdigit():
            parts.append(f"CUDA{t}")
        else:
            parts.append(t)
    return ",".join(parts)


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
        "--min-p",
        f"{cfg.min_p:.3g}",
        "--repeat-penalty",
        f"{cfg.repeat_penalty:.3g}",
        "--repeat-last-n",
        str(cfg.repeat_last_n),
        "--presence-penalty",
        f"{cfg.presence_penalty:.3g}",
        "--frequency-penalty",
        f"{cfg.frequency_penalty:.3g}",
        "--reasoning",
        cfg.reasoning,
        "--reasoning-format",
        cfg.reasoning_format,
        "--jinja",
        "--metrics",
        "--slots",
        "--no-webui",
    ]

    if cfg.threads_batch and cfg.threads_batch > 0:
        args.extend(["-tb", str(cfg.threads_batch)])

    dev_arg = _normalize_device_arg(cfg.gpu)
    if dev_arg:
        args.extend(["--device", dev_arg])
    if cfg.main_gpu and cfg.main_gpu > 0:
        args.extend(["-mg", str(cfg.main_gpu)])
    if (cfg.tensor_split or "").strip():
        args.extend(["-ts", cfg.tensor_split.strip()])

    # GPU offload + auto VRAM fit
    if cfg.fit == "on":
        args.extend(["-fit", "on", "-fitt", str(cfg.fit_target_mb)])
    else:
        args.extend(["-fit", "off"])

    if dev_arg != "none" and cfg.ngl and cfg.ngl.lower() != "auto":
        args.extend(["-ngl", cfg.ngl])

    # Batching, unified KV & prompt cache
    args.append("-cb" if cfg.cont_batching else "-nocb")
    args.append("-kvu" if cfg.kv_unified else "-no-kvu")
    if cfg.kv_unified and cfg.kv_unified_per_slot and cfg.kv_unified_per_slot > 0:
        args.extend(["--kv-unified-per-slot", str(cfg.kv_unified_per_slot)])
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
    if cfg.reasoning_budget is not None and cfg.reasoning_budget >= 0:
        args.extend(["--reasoning-budget", str(cfg.reasoning_budget)])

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
        self._active_model: ModelEntry | None = None
        self.target_model_id: Optional[str] = None
        self.last_error: str = ""
        self.started_at: Optional[float] = None
        self.load_time_ms: float = 0.0
        self.launch_command: list[str] = []
        self.loaded_loras: list[dict[str, Any]] = []  # [{id, lora_id, path, scale, enabled}]
        self.binary_path: Optional[Path] = settings.resolved_llama_bin
        self.devices: list[dict[str, str]] = []

    async def probe_devices(self) -> list[dict[str, str]]:
        """Query llama-server --list-devices once to list real CUDA/Vulkan/CPU targets."""
        self.binary_path = settings.resolved_llama_bin
        if not self.binary_path or not self.binary_path.is_file():
            return []
        try:
            env = os.environ.copy()
            env["PATH"] = str(self.binary_path.parent) + os.pathsep + env.get("PATH", "")
            proc = await asyncio.create_subprocess_exec(
                str(self.binary_path),
                "--list-devices",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=8.0)
            text = (stdout or b"").decode("utf-8", errors="replace") + "\n" + (stderr or b"").decode("utf-8", errors="replace")
            found: list[dict[str, str]] = []
            for line in text.splitlines():
                m = re.match(r"^\s*([A-Za-z0-9_]+):\s+(.+?)\s*$", line)
                if m and m.group(1).lower() != "available devices":
                    found.append({"id": m.group(1), "label": m.group(2)})
            self.devices = found
        except Exception:
            pass
        return self.devices

    @property
    def reload_required(self) -> bool:
        active = self._active_model
        if self.status != "ready" or not active:
            return False
        saved = registry.models.get(active.id)
        if not saved:
            return False
        # An API alias changes immediately without touching llama-server.
        return (
            saved.path != active.path
            or saved.config.model_dump(exclude={"alias"}) != active.config.model_dump(exclude={"alias"})
        )

    def get_state(self) -> dict[str, Any]:
        active_cfg = None
        active = self._active_model
        if active:
            active_cfg = active.config.model_dump(exclude={"loras"})
            active_cfg["alias"] = registry.models.get(active.id, active).config.alias
            active_cfg.update(active.model_dump(include={"size_gb", "quantization", "architecture", "block_count"}))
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
            "reload_required": self.reload_required,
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

        self._clear_active_state()

    def _clear_active_state(self) -> None:
        self._active_model = None
        self.current_model_id = None
        self.loaded_loras = []
        self.started_at = None
        self.load_time_ms = 0.0
        telemetry.slots = []
        telemetry.kv_cache_ratio = 0.0
        telemetry.llama_prom = {}
        telemetry.vram_model_mb = 0.0
        telemetry.vram_kv_mb = 0.0
        telemetry.offloaded_layers = ""
        telemetry.live_prefill_active = False
        telemetry.live_decode_active = False

    async def unload_model(self) -> dict[str, Any]:
        async with self._lock:
            await self._terminate_current()
            self.status = "stopped"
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

            binary_path = settings.resolved_llama_bin
            if not binary_path or not binary_path.is_file():
                if self.status != "ready":
                    self.status = "error"
                self.last_error = "llama-server.exe not found (set LLAMA_BIN or place in ./bin/llama-cpp/)"
                telemetry.add_log("gateway", self.last_error, level="error")
                await self._broadcast_state()
                raise FileNotFoundError(self.last_error)
            self.binary_path = binary_path

            # Snapshot before the first await. The registry can be edited or
            # rescanned while the process starts and while it is running.
            entry = entry.model_copy(deep=True)
            cfg = entry.config
            target_loras = lora_overrides if lora_overrides is not None else cfg.loras
            for adapter in target_loras:
                if adapter.enabled and adapter.scale and not Path(adapter.path).is_file():
                    raise FileNotFoundError(f"LoRA file missing on disk: {adapter.path}")

            # If already loaded with the same model & same attached LoRA file paths, just live-update scales!
            if (
                not force_reload
                and self.status == "ready"
                and self.current_model_id == entry.id
                and self._proc
                and self._proc.returncode is None
                and self._same_lora_files(target_loras)
                and self._active_model
                and self._active_model.path == entry.path
                and self._active_model.config.model_dump(exclude={"alias", "loras"})
                == cfg.model_dump(exclude={"alias", "loras"})
            ):
                if target_loras:
                    await self._apply_lora_scales_unlocked(target_loras)
                self._active_model = entry
                await self._broadcast_state()
                return self.get_state()

            was_loaded = self.current_model_id is not None
            self.status = "switching" if was_loaded else "loading"
            self.target_model_id = entry.id
            self.last_error = ""
            try:
                await self._broadcast_state()
                await self._terminate_current()
                if was_loaded:
                    await asyncio.sleep(0.4)  # Allow the CUDA driver to reclaim VRAM.
                await self._start_process(entry, target_loras)
            except (Exception, asyncio.CancelledError) as exc:
                await self._terminate_current()
                self.target_model_id = None
                if isinstance(exc, asyncio.CancelledError):
                    self.status = "stopped"
                else:
                    self.status = "error"
                    self.last_error = str(exc)
                    telemetry.add_log("gateway", self.last_error, level="error")
                await self._broadcast_state()
                raise

            self.current_model_id = entry.id
            self._active_model = entry
            self.target_model_id = None
            self.started_at = time.time()
            self.status = "ready"
            assert self._proc is not None
            self._watch_task = asyncio.create_task(self._watch_process(self._proc))
            telemetry.add_log(
                "gateway",
                f"Model '{entry.id}' READY in {self.load_time_ms / 1000.0:.2f}s (PID {self._proc.pid})",
                level="info",
            )
            await self._broadcast_state()
            return self.get_state()

    async def _start_process(self, entry: ModelEntry, target_loras: list[AttachedLora]) -> None:
        cfg = entry.config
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
            reason = f"exit code {rc}" if rc is not None else "timed out after 180s"
            raise RuntimeError(f"llama-server failed to start for '{entry.id}' ({reason}). Check server logs.")

        await self._sync_and_apply_loras_unlocked(target_loras)
        self.load_time_ms = (time.perf_counter() - t0) * 1000.0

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
            self._clear_active_state()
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

    async def _post_loras(self, adapters: list[dict[str, Any]]) -> None:
        """Send a proposed state, publishing it only after llama-server accepts it."""
        payload = [
            {"id": item["id"], "scale": item["scale"] if item["enabled"] else 0.0}
            for item in adapters
        ]
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            response = await client.post(f"{settings.llama_base_url}/lora-adapters", json=payload)
            if response.status_code != 200:
                raise RuntimeError(f"Failed to update LoRA adapters ({response.status_code}): {response.text}")
        self.loaded_loras = adapters
        telemetry.add_log("gateway", f"Applied runtime LoRA adapters: {payload}", level="info")

    async def _sync_and_apply_loras_unlocked(self, target_loras: list[AttachedLora]) -> None:
        valid = [item for item in target_loras if Path(item.path).is_file()]
        if not valid:
            return
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            try:
                r = await client.get(f"{settings.llama_base_url}/lora-adapters")
                server_adapters = r.json() if r.status_code == 200 else []
            except (httpx.HTTPError, ValueError):
                server_adapters = []

        await self._post_loras([
            {**item.model_dump(), "id": server_adapters[i]["id"] if i < len(server_adapters) else i}
            for i, item in enumerate(valid)
        ])

    async def _apply_lora_scales_unlocked(self, target_loras: list[AttachedLora]) -> None:
        by_path = {Path(x.path).resolve(): x for x in target_loras}
        proposed = [
            {**by_path[Path(x["path"]).resolve()].model_dump(), "id": x["id"]}
            for x in self.loaded_loras
        ]
        if proposed != self.loaded_loras:
            await self._post_loras(proposed)

    async def apply_live_loras(self, updates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Apply dashboard updates without overwriting other pending settings."""
        async with self._lock:
            if self.status != "ready" or not self._active_model:
                raise RuntimeError("No active model running to apply live LoRAs")
            proposed = [dict(item) for item in self.loaded_loras]
            for update in updates:
                match = next((
                    item for item in proposed
                    if ("id" in update or "lora_id" in update)
                    and update.get("id", item["id"]) == item["id"]
                    and update.get("lora_id", item["lora_id"]) == item["lora_id"]
                ), None)
                if not match:
                    raise ValueError("LoRA adapter is not loaded. Refresh the adapter list.")
                match["scale"] = float(update.get("scale", match["scale"]))
                match["enabled"] = bool(update.get("enabled", match["enabled"]))
            if not updates:
                return self.loaded_loras

            previous = self.loaded_loras
            await self._post_loras(proposed)
            # Only change scales on attached adapters. An inline @lora can be
            # resident for requests without being part of the saved defaults.
            by_path = {Path(x["path"]).resolve(): x for x in proposed}

            def with_scales(cfg: ModelLaunchConfig) -> ModelLaunchConfig:
                new = cfg.model_copy(deep=True)
                for adapter in new.loras:
                    live = by_path.get(Path(adapter.path).resolve())
                    if live:
                        adapter.scale = live["scale"]
                        adapter.enabled = live["enabled"]
                return new

            entry = registry.models.get(self._active_model.id)
            if entry:
                try:
                    registry.update_model_config(entry.id, with_scales(entry.config))
                except Exception:
                    await self._post_loras(previous)
                    raise
            self._active_model.config = with_scales(self._active_model.config)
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

        # Make the adapter available, but leave the global scale unchanged.
        # The proxy sends the selected id/scale with this one request.
        if inline_lora:
            lora_entry = registry.get_lora(inline_lora)
            if not lora_entry or not Path(lora_entry.path).is_file():
                raise KeyError(f"Requested LoRA adapter '{inline_lora}' not found")
            path = Path(lora_entry.path).resolve()
            if self.current_model_id != entry.id or self.status != "ready" or not any(
                Path(x["path"]).resolve() == path for x in self.loaded_loras
            ):
                loras = list(entry.config.loras)
                if not any(Path(x.path).resolve() == path for x in loras):
                    loras.append(AttachedLora(lora_id=lora_entry.id, path=lora_entry.path, enabled=False))
                await self.load_model(entry.id, lora_overrides=loras)
            for item in self.loaded_loras:
                if Path(item["path"]).resolve() == path:
                    return entry.id, item["lora_id"]
            raise RuntimeError(f"LoRA adapter '{inline_lora}' could not be loaded")

        if self.status != "ready" or self.current_model_id != entry.id:
            await self.load_model(entry.id)

        return entry.id, None


engine = LlamaServerManager()
