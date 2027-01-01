from __future__ import annotations

import asyncio
import json
import re
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

import httpx
from fastapi import WebSocket

from .config import LOGS_DIR, settings

_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)$")


@dataclass
class LogEntry:
    id: int
    ts: str
    epoch: float
    level: str   # "info" | "warn" | "error" | "timing"
    source: str  # "llama" | "gateway" | "hf"
    text: str


@dataclass
class RequestMetric:
    id: int
    ts: str
    epoch: float
    model: str
    endpoint: str
    stream: bool
    prompt_tokens: int
    cached_tokens: int
    generated_tokens: int
    prefill_tps: float
    decode_tps: float
    prompt_ms: float
    decode_ms: float
    ttft_ms: float
    total_ms: float
    cache_hit_ratio: float
    loras: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class GpuSnapshot:
    available: bool = False
    name: str = ""
    vram_used_mb: float = 0.0
    vram_total_mb: float = 0.0
    vram_pct: float = 0.0
    gpu_util_pct: float = 0.0
    temp_c: float = 0.0
    power_w: float = 0.0
    power_limit_w: float = 0.0


class TelemetryHub:
    """Central live telemetry, server log ring buffer, GPU monitor, and WebSocket broadcaster."""

    def __init__(self) -> None:
        self._log_seq = 0
        self._req_seq = 0
        self.logs: deque[LogEntry] = deque(maxlen=2500)
        self.requests: deque[RequestMetric] = deque(maxlen=120)
        self.series: deque[dict[str, Any]] = deque(maxlen=120)

        # Live streaming / in-flight performance counters
        self.live_prefill_tps: float = 0.0
        self.live_prefill_progress: float = 0.0
        self.live_prefill_tokens: int = 0
        self.live_prefill_active: bool = False

        self.live_decode_tps: float = 0.0
        self.live_decode_tokens: int = 0
        self.live_decode_active: bool = False

        self.active_requests: int = 0

        # Last & aggregate metrics
        self.last_prefill_tps: float = 0.0
        self.last_decode_tps: float = 0.0
        self.last_ttft_ms: float = 0.0
        self.last_cache_hit_ratio: float = 0.0
        self.peak_prefill_tps: float = 0.0
        self.peak_decode_tps: float = 0.0

        self.total_requests: int = 0
        self.total_prompt_tokens: int = 0
        self.total_cached_tokens: int = 0
        self.total_generated_tokens: int = 0

        # Engine internal telemetry (from llama-server /metrics, /slots, stderr)
        self.gpu: GpuSnapshot = GpuSnapshot()
        self.kv_cache_ratio: float = 0.0
        self.slots: list[dict[str, Any]] = []
        self.llama_prom: dict[str, float] = {}
        self.vram_model_mb: float = 0.0
        self.vram_kv_mb: float = 0.0
        self.offloaded_layers: str = ""

        # WebSocket subscribers & batched log delivery
        self._clients: set[WebSocket] = set()
        self._pending_logs: list[dict[str, Any]] = []
        self._log_file_path = LOGS_DIR / "server.log"
        self._bg_tasks: list[asyncio.Task[Any]] = []
        self._running = False

        # Pending log-parsed timings (used when non-JSON or direct calls hit llama-server)
        self._last_log_prefill_tps: float = 0.0
        self._last_log_prefill_ms: float = 0.0
        self._last_log_prefill_tokens: int = 0

    def start_background(self, engine_ref: Any) -> None:
        if self._running:
            return
        self._running = True
        self._bg_tasks = [
            asyncio.create_task(self._gpu_poll_loop(), name="gpu-poll"),
            asyncio.create_task(self._engine_poll_loop(engine_ref), name="engine-poll"),
            asyncio.create_task(self._log_flush_loop(), name="log-flush"),
        ]

    async def stop_background(self) -> None:
        self._running = False
        for t in self._bg_tasks:
            t.cancel()
        if self._bg_tasks:
            await asyncio.gather(*self._bg_tasks, return_exceptions=True)
        self._bg_tasks.clear()

    async def register_ws(self, ws: WebSocket) -> None:
        await ws.accept()
        self._clients.add(ws)

    def unregister_ws(self, ws: WebSocket) -> None:
        self._clients.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        if not self._clients:
            return
        msg = json.dumps(payload, ensure_ascii=False)
        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

    def add_log(self, source: str, text: str, level: str = "info") -> LogEntry:
        self._log_seq += 1
        now = time.time()
        ts = datetime.fromtimestamp(now, tz=timezone.utc).astimezone().strftime("%H:%M:%S.%f")[:-3]
        entry = LogEntry(
            id=self._log_seq,
            ts=ts,
            epoch=now,
            level=level,
            source=source,
            text=text,
        )
        self.logs.append(entry)
        if self._clients:
            self._pending_logs.append(asdict(entry))

        try:
            with self._log_file_path.open("a", encoding="utf-8") as f:
                f.write(f"[{ts}] [{source.upper()}] [{level.upper()}] {text}\n")
        except OSError:
            pass
        return entry

    def update_live_prefill(self, tps: float, progress: float, tokens: int) -> None:
        self.live_prefill_tps = round(tps, 2)
        self.live_prefill_progress = round(min(max(progress, 0.0), 1.0), 4)
        self.live_prefill_tokens = tokens
        self.live_prefill_active = progress < 1.0
        if tps > 0:
            self.last_prefill_tps = round(tps, 2)
            if tps > self.peak_prefill_tps:
                self.peak_prefill_tps = round(tps, 2)

    def record_log_prefill_done(self, prompt_ms: float, tokens: int, tps: float) -> None:
        self.live_prefill_active = False
        self.live_prefill_progress = 1.0
        self.live_prefill_tps = round(tps, 2)
        self.live_prefill_tokens = tokens
        self._last_log_prefill_tps = round(tps, 2)
        self._last_log_prefill_ms = round(prompt_ms, 2)
        self._last_log_prefill_tokens = tokens
        if tps > 0:
            self.last_prefill_tps = round(tps, 2)
            if tps > self.peak_prefill_tps:
                self.peak_prefill_tps = round(tps, 2)

    def record_log_decode_done(self, decode_ms: float, tokens: int, tps: float) -> None:
        self.live_decode_active = False
        self.live_decode_tps = round(tps, 2)
        self.live_decode_tokens = tokens
        if tps > 0:
            self.last_decode_tps = round(tps, 2)
            if tps > self.peak_decode_tps:
                self.peak_decode_tps = round(tps, 2)

    def update_live_decode(self, tps: float, tokens: int, active: bool = True) -> None:
        self.live_decode_tps = round(tps, 2)
        self.live_decode_tokens = tokens
        self.live_decode_active = active
        if tps > 0:
            self.last_decode_tps = round(tps, 2)
            if tps > self.peak_decode_tps:
                self.peak_decode_tps = round(tps, 2)

    async def record_request(
        self,
        *,
        model: str,
        endpoint: str,
        stream: bool,
        prompt_tokens: int,
        cached_tokens: int,
        generated_tokens: int,
        prefill_tps: float,
        decode_tps: float,
        prompt_ms: float,
        decode_ms: float,
        ttft_ms: float,
        total_ms: float,
        loras: Optional[list[dict[str, Any]]] = None,
    ) -> RequestMetric:
        # Fallback to log-parsed prefill speed if upstream omitted timings
        if prefill_tps <= 0 and self._last_log_prefill_tps > 0 and prompt_tokens > 0:
            prefill_tps = self._last_log_prefill_tps
            prompt_ms = self._last_log_prefill_ms

        total_in = prompt_tokens + cached_tokens
        cache_hit = round((cached_tokens / total_in) * 100.0, 1) if total_in > 0 else 0.0

        self._req_seq += 1
        now = time.time()
        ts = datetime.fromtimestamp(now, tz=timezone.utc).astimezone().strftime("%H:%M:%S")
        rec = RequestMetric(
            id=self._req_seq,
            ts=ts,
            epoch=now,
            model=model,
            endpoint=endpoint,
            stream=stream,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            generated_tokens=generated_tokens,
            prefill_tps=round(prefill_tps, 2),
            decode_tps=round(decode_tps, 2),
            prompt_ms=round(prompt_ms, 1),
            decode_ms=round(decode_ms, 1),
            ttft_ms=round(ttft_ms, 1),
            total_ms=round(total_ms, 1),
            cache_hit_ratio=cache_hit,
            loras=loras or [],
        )
        self.requests.append(rec)

        self.total_requests += 1
        self.total_prompt_tokens += prompt_tokens
        self.total_cached_tokens += cached_tokens
        self.total_generated_tokens += generated_tokens

        if prefill_tps > 0:
            self.last_prefill_tps = rec.prefill_tps
            self.peak_prefill_tps = max(self.peak_prefill_tps, rec.prefill_tps)
        if decode_tps > 0:
            self.last_decode_tps = rec.decode_tps
            self.peak_decode_tps = max(self.peak_decode_tps, rec.decode_tps)
        if ttft_ms > 0:
            self.last_ttft_ms = rec.ttft_ms
        self.last_cache_hit_ratio = cache_hit

        self.series.append(
            {
                "ts": ts,
                "epoch": now,
                "prefill_tps": rec.prefill_tps,
                "decode_tps": rec.decode_tps,
                "ttft_ms": rec.ttft_ms,
                "vram_used_mb": self.gpu.vram_used_mb,
                "gpu_util_pct": self.gpu.gpu_util_pct,
                "kv_cache_ratio": self.kv_cache_ratio,
                "model": model,
            }
        )

        self.add_log(
            "gateway",
            (
                f"{endpoint} model={model} | prefill={rec.prefill_tps:.1f} tok/s "
                f"({prompt_tokens} tok, cache={cached_tokens}/{cache_hit:.0f}%) | "
                f"decode={rec.decode_tps:.1f} tok/s ({generated_tokens} tok) | "
                f"TTFT={rec.ttft_ms:.0f}ms total={rec.total_ms:.0f}ms"
            ),
            level="timing",
        )
        await self.broadcast({"type": "request_done", "record": asdict(rec)})
        return rec

    def _averages(self) -> dict[str, float]:
        prefills = [r.prefill_tps for r in self.requests if r.prefill_tps > 0]
        decodes = [r.decode_tps for r in self.requests if r.decode_tps > 0]
        ttfts = [r.ttft_ms for r in self.requests if r.ttft_ms > 0]
        total_in = self.total_prompt_tokens + self.total_cached_tokens
        return {
            "avg_prefill_tps": round(sum(prefills) / len(prefills), 2) if prefills else 0.0,
            "avg_decode_tps": round(sum(decodes) / len(decodes), 2) if decodes else 0.0,
            "avg_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else 0.0,
            "avg_cache_hit_ratio": round((self.total_cached_tokens / total_in) * 100.0, 1) if total_in > 0 else 0.0,
        }

    def snapshot(self) -> dict[str, Any]:
        avgs = self._averages()
        return {
            "live": {
                "prefill_tps": self.live_prefill_tps,
                "prefill_progress": self.live_prefill_progress,
                "prefill_tokens": self.live_prefill_tokens,
                "prefill_active": self.live_prefill_active,
                "decode_tps": self.live_decode_tps,
                "decode_tokens": self.live_decode_tokens,
                "decode_active": self.live_decode_active,
                "active_requests": self.active_requests,
            },
            "summary": {
                "last_prefill_tps": self.last_prefill_tps,
                "avg_prefill_tps": avgs["avg_prefill_tps"],
                "peak_prefill_tps": self.peak_prefill_tps,
                "last_decode_tps": self.last_decode_tps,
                "avg_decode_tps": avgs["avg_decode_tps"],
                "peak_decode_tps": self.peak_decode_tps,
                "last_ttft_ms": self.last_ttft_ms,
                "avg_ttft_ms": avgs["avg_ttft_ms"],
                "last_cache_hit_ratio": self.last_cache_hit_ratio,
                "avg_cache_hit_ratio": avgs["avg_cache_hit_ratio"],
                "total_requests": self.total_requests,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_cached_tokens": self.total_cached_tokens,
                "total_generated_tokens": self.total_generated_tokens,
            },
            "gpu": asdict(self.gpu),
            "engine_hw": {
                "kv_cache_ratio": round(self.kv_cache_ratio * 100.0, 1),
                "vram_model_mb": self.vram_model_mb,
                "vram_kv_mb": self.vram_kv_mb,
                "offloaded_layers": self.offloaded_layers,
            },
            "slots": self.slots,
            "prometheus": self.llama_prom,
            "series": list(self.series),
            "recent_requests": [asdict(r) for r in list(self.requests)[-30:]],
        }

    def get_logs(self, limit: int = 400, source: Optional[str] = None) -> list[dict[str, Any]]:
        items = list(self.logs)
        if source and source != "all":
            items = [e for e in items if e.source == source]
        return [asdict(e) for e in items[-limit:]]

    def clear_logs(self) -> None:
        self.logs.clear()

    async def _log_flush_loop(self) -> None:
        while self._running:
            await asyncio.sleep(0.08)
            if self._pending_logs and self._clients:
                batch = self._pending_logs[:200]
                del self._pending_logs[:200]
                await self.broadcast({"type": "logs", "entries": batch})
            elif len(self._pending_logs) > 500:
                del self._pending_logs[:-200]

    async def _gpu_poll_loop(self) -> None:
        while self._running:
            try:
                proc = await asyncio.create_subprocess_exec(
                    "nvidia-smi",
                    "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit",
                    "--format=csv,noheader,nounits",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=3.0)
                if proc.returncode == 0 and stdout:
                    line = stdout.decode("utf-8", errors="replace").strip().splitlines()[0]
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 7:
                        def _f(val: str) -> float:
                            try:
                                return float(val)
                            except ValueError:
                                return 0.0

                        used = _f(parts[1])
                        total = _f(parts[2])
                        self.gpu = GpuSnapshot(
                            available=True,
                            name=parts[0],
                            vram_used_mb=round(used, 1),
                            vram_total_mb=round(total, 1),
                            vram_pct=round((used / total) * 100.0, 1) if total > 0 else 0.0,
                            gpu_util_pct=round(_f(parts[3]), 1),
                            temp_c=round(_f(parts[4]), 1),
                            power_w=round(_f(parts[5]), 1),
                            power_limit_w=round(_f(parts[6]), 1),
                        )
            except Exception:
                pass
            await asyncio.sleep(1.5)

    async def _engine_poll_loop(self, engine_ref: Any) -> None:
        async with httpx.AsyncClient(timeout=httpx.Timeout(1.5, connect=0.8)) as client:
            while self._running:
                if engine_ref.status == "ready":
                    try:
                        r_metrics, r_slots = await asyncio.gather(
                            client.get(f"{settings.llama_base_url}/metrics"),
                            client.get(f"{settings.llama_base_url}/slots"),
                            return_exceptions=True,
                        )
                        if isinstance(r_metrics, httpx.Response) and r_metrics.status_code == 200:
                            parsed: dict[str, float] = {}
                            for raw in r_metrics.text.splitlines():
                                if not raw or raw.startswith("#"):
                                    continue
                                m = _PROM_LINE_RE.match(raw.strip())
                                if m:
                                    name = m.group(1).replace("llamacpp:", "")
                                    try:
                                        parsed[name] = float(m.group(2))
                                    except ValueError:
                                        pass
                            self.llama_prom = parsed
                            if "kv_cache_usage_ratio" in parsed:
                                self.kv_cache_ratio = parsed["kv_cache_usage_ratio"]
                            elif "n_tokens_max" in parsed and self.slots:
                                n_ctx_ref = max((s.get("n_ctx", 0) for s in self.slots), default=0)
                                if n_ctx_ref > 0:
                                    self.kv_cache_ratio = min(1.0, parsed["n_tokens_max"] / n_ctx_ref)
                        if isinstance(r_slots, httpx.Response) and r_slots.status_code == 200:
                            raw_slots = r_slots.json()
                            if isinstance(raw_slots, list):
                                compact_slots = []
                                for s in raw_slots:
                                    next_tok = (s.get("next_token") or [{}])
                                    n_decoded = next_tok[0].get("n_decoded", 0) if isinstance(next_tok, list) and next_tok else 0
                                    compact_slots.append(
                                        {
                                            "id": s.get("id", 0),
                                            "is_processing": bool(s.get("is_processing", False)),
                                            "n_ctx": s.get("n_ctx", 0),
                                            "n_past": s.get("n_past", 0),
                                            "id_task": s.get("id_task", -1),
                                            "n_decoded": n_decoded,
                                        }
                                    )
                                self.slots = compact_slots
                    except Exception:
                        pass
                else:
                    self.slots = []
                    self.kv_cache_ratio = 0.0

                if self._clients:
                    await self.broadcast(
                        {
                            "type": "telemetry",
                            "telemetry": self.snapshot(),
                            "engine": engine_ref.get_state(),
                        }
                    )
                await asyncio.sleep(1.0)


telemetry = TelemetryHub()
