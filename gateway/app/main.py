from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .api_dashboard import router as dashboard_router
from .config import GATEWAY_DIR, get_lan_ip, settings
from .engine import engine
from .hf_hub import hf_hub
from .openai_proxy import close_proxy_client, router as openai_router
from .registry import registry
from .telemetry import telemetry
from .updater import updater

STATIC_DIR = GATEWAY_DIR / "static"


async def _auto_boot_default_model() -> None:
    """Auto-load the initial Hermes model in the background so the dashboard responds immediately."""
    await asyncio.sleep(0.25)
    initial_id = registry.resolve_initial_model_id()
    if not initial_id:
        telemetry.add_log("gateway", "No GGUF models discovered on startup. Download one in the Hugging Face tab.", level="warn")
        return
    try:
        await engine.load_model(initial_id)
    except Exception as exc:
        telemetry.add_log("gateway", f"Auto-load of '{initial_id}' failed: {exc}", level="error")


async def _startup_update_check() -> None:
    """Run llama.cpp version check on startup (and auto-install if AUTO_UPDATE_LLAMA_CPP=true)."""
    await asyncio.sleep(0.1)
    try:
        res = await updater.check_for_update(trigger="startup")
        if settings.auto_update_llama_cpp and res.get("update_available"):
            telemetry.add_log("updater", "AUTO_UPDATE_LLAMA_CPP=true — starting automatic update install...", level="info")
            await updater.install_update(engine)
    except Exception as exc:
        telemetry.add_log("updater", f"Startup update check error: {exc}", level="warn")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    lan_ip = get_lan_ip()
    telemetry.start_background(engine)
    telemetry.add_log(
        "gateway",
        f"LocalLLMEngine started on http://{lan_ip}:{settings.gateway_port} (API: /v1, Dashboard: /)",
        level="info",
    )
    telemetry.add_log(
        "gateway",
        f"Discovered {len(registry.list_models())} models & {len(registry.list_loras())} LoRAs | Binary: {settings.resolved_llama_bin}",
        level="info",
    )

    update_task: asyncio.Task[None] | None = None
    if settings.check_llama_update_on_start:
        update_task = asyncio.create_task(_startup_update_check(), name="startup-llama-update-check")

    boot_task: asyncio.Task[None] | None = None
    if settings.auto_load_default_model:
        boot_task = asyncio.create_task(_auto_boot_default_model(), name="auto-boot-model")

    try:
        yield
    finally:
        if update_task and not update_task.done():
            update_task.cancel()
        if boot_task and not boot_task.done():
            boot_task.cancel()
        await hf_hub.shutdown()
        await engine.unload_model()
        await close_proxy_client()
        await telemetry.stop_background()


app = FastAPI(
    title="LocalLLMEngine",
    version="1.0.0",
    description="High-performance llama.cpp OpenAI-compatible gateway, model switcher, runtime LoRA manager, Hugging Face Hub downloader, and live telemetry dashboard.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(openai_router)
app.include_router(dashboard_router)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", tags=["Health"])
async def gateway_health() -> dict[str, str | None]:
    return {
        "status": "ok",
        "engine_status": engine.status,
        "current_model": engine.current_model_id,
    }
