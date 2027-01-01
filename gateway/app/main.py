from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .api_dashboard import router as dashboard_router
from .config import GATEWAY_DIR, get_lan_ip, settings
from .engine import engine
from .hf_hub import hf_hub
from .openai_proxy import close_proxy_client, router as openai_router
from .registry import ConfigConflictError, registry
from .telemetry import telemetry
from .updater import updater

STATIC_DIR = GATEWAY_DIR / "static"


async def _auto_boot_default_model(after_update: asyncio.Task[None] | None = None) -> None:
    """Auto-load the initial Hermes model in the background so the dashboard responds immediately."""
    if after_update:
        await after_update
    await asyncio.sleep(0.25)
    if engine.status != "stopped":
        return
    initial_id = registry.resolve_initial_model_id()
    if not initial_id:
        telemetry.add_log("gateway", "No GGUF models discovered on startup. Download one in the Hugging Face tab.", level="warn")
        return
    try:
        await engine.load_model(initial_id)
    except Exception as exc:
        telemetry.add_log("gateway", f"Auto-load of '{initial_id}' failed: {exc}", level="error")


async def _startup_update_check(auto_install: bool) -> None:
    """Run llama.cpp version check on startup (and auto-install if AUTO_UPDATE_LLAMA_CPP=true)."""
    await asyncio.sleep(0.1)
    try:
        res = await updater.check_for_update(trigger="startup")
        if auto_install and res.get("update_available"):
            telemetry.add_log("updater", "AUTO_UPDATE_LLAMA_CPP=true — starting automatic update install...", level="info")
            await updater.install_update(engine)
    except Exception as exc:
        telemetry.add_log("updater", f"Startup update check error: {exc}", level="warn")


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    lan_ip = get_lan_ip()
    await engine.probe_devices()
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

    startup = registry.startup_settings
    update_task: asyncio.Task[None] | None = None
    if startup.check_llama_update_on_start:
        update_task = asyncio.create_task(
            _startup_update_check(startup.auto_update_llama_cpp), name="startup-llama-update-check"
        )
    else:
        # Populate the installed build without contacting the release service.
        await updater.detect_local_version()

    boot_task: asyncio.Task[None] | None = None
    if startup.auto_load_default_model:
        before_load = update_task if startup.auto_update_llama_cpp else None
        boot_task = asyncio.create_task(_auto_boot_default_model(before_load), name="auto-boot-model")

    try:
        yield
    finally:
        tasks = [t for t in (update_task, boot_task) if t is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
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


@app.exception_handler(ConfigConflictError)
async def config_conflict(_request: Request, exc: ConfigConflictError) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc)})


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
