from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from .config import get_lan_ip, settings
from .engine import engine
from .hf_hub import hf_hub
from .registry import AttachedLora, ModelLaunchConfig, registry
from .telemetry import telemetry
from .updater import updater

router = APIRouter(tags=["Dashboard API"])


class LoadModelRequest(BaseModel):
    force_reload: bool = False


class UpdateConfigRequest(BaseModel):
    config: ModelLaunchConfig
    reload_if_active: bool = False


class LiveLoraUpdateItem(BaseModel):
    id: Optional[int] = None
    lora_id: Optional[str] = None
    scale: float = Field(ge=-4.0, le=4.0)
    enabled: bool = True


class LiveLoraUpdateRequest(BaseModel):
    adapters: list[LiveLoraUpdateItem]


class AttachLorasRequest(BaseModel):
    model_id: str
    loras: list[AttachedLora]
    reload_if_active: bool = True


class HFDownloadRequest(BaseModel):
    repo_id: str
    filename: str
    files: Optional[list[str]] = None
    target: Literal["model", "lora"] = "model"
    revision: str = "main"


class HFTokenRequest(BaseModel):
    token: str


def _vram_fit_status(size_gb: float) -> str:
    total_gb = (telemetry.gpu.vram_total_mb / 1024.0) if telemetry.gpu.vram_total_mb > 0 else 16.0
    if size_gb <= total_gb * 0.72:
        return "fits_vram"
    if size_gb <= total_gb * 0.96:
        return "tight_fit"
    return "cpu_spill"


@router.get("/api/status")
async def get_status() -> dict[str, Any]:
    lan_ip = get_lan_ip()
    return {
        "engine": engine.get_state(),
        "telemetry": telemetry.snapshot(),
        "updater": updater.get_state(),
        "server": {
            "host": settings.gateway_host,
            "port": settings.gateway_port,
            "lan_ip": lan_ip,
            "local_url": f"http://127.0.0.1:{settings.gateway_port}",
            "lan_url": f"http://{lan_ip}:{settings.gateway_port}",
            "openai_base_url": f"http://{lan_ip}:{settings.gateway_port}/v1",
            "auth_enabled": bool(settings.effective_api_key),
            "hermes_dir": str(settings.resolved_hermes_models_dir or ""),
            "models_dir": str(settings.resolved_models_dir),
            "loras_dir": str(settings.resolved_loras_dir),
            "hf_token_configured": hf_hub.has_token(),
        },
        "counts": {
            "models": len([m for m in registry.list_models() if not m.is_drafter]),
            "drafters": len([m for m in registry.list_models() if m.is_drafter]),
            "loras": len(registry.list_loras()),
        },
    }


@router.get("/api/models")
async def get_models() -> dict[str, Any]:
    models_out = []
    for m in registry.list_models():
        d = m.model_dump()
        d["loaded"] = engine.status == "ready" and engine.current_model_id == m.id
        d["loading"] = engine.status in ("loading", "switching") and engine.target_model_id == m.id
        d["vram_fit"] = _vram_fit_status(m.size_gb)
        d["cli_preview"] = engine.preview_command(m.id)
        models_out.append(d)
    return {
        "models": models_out,
        "current_model_id": engine.current_model_id,
        "engine_status": engine.status,
    }


@router.post("/api/models/rescan")
async def rescan_models() -> dict[str, Any]:
    models, loras = registry.scan()
    telemetry.add_log("gateway", f"Rescanned disk: {len(models)} models, {len(loras)} LoRAs discovered.", level="info")
    await telemetry.broadcast({"type": "registry_updated"})
    return {"models_count": len(models), "loras_count": len(loras)}


@router.post("/api/models/unload")
async def unload_model() -> dict[str, Any]:
    state = await engine.unload_model()
    return {"engine": state}


@router.post("/api/models/{model_id:path}/load")
async def load_model(model_id: str, body: Optional[LoadModelRequest] = None) -> dict[str, Any]:
    force = body.force_reload if body else False
    try:
        state = await engine.load_model(model_id, force_reload=force)
        return {"engine": state}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.put("/api/models/{model_id:path}/config")
async def update_model_config(model_id: str, body: UpdateConfigRequest) -> dict[str, Any]:
    try:
        entry = registry.update_model_config(model_id, body.config)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    telemetry.add_log("gateway", f"Saved optimization config for '{entry.id}'.", level="info")
    if body.reload_if_active and engine.current_model_id == entry.id and engine.status == "ready":
        await engine.load_model(entry.id, force_reload=True)
    return {"model": entry.model_dump(), "cli_preview": engine.preview_command(entry.id)}


@router.post("/api/models/{model_id:path}/reset-config")
async def reset_model_config(model_id: str) -> dict[str, Any]:
    try:
        entry = registry.reset_model_config(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    telemetry.add_log("gateway", f"Reset '{entry.id}' to Hermes/hardware defaults.", level="info")
    return {"model": entry.model_dump(), "cli_preview": engine.preview_command(entry.id)}


@router.post("/api/models/{model_id:path}/preset/{preset_name}")
async def apply_optimization_preset(
    model_id: str,
    preset_name: Literal["balanced", "speed", "context", "throughput"],
) -> dict[str, Any]:
    entry = registry.get_model(model_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")

    cfg = entry.config.model_copy(deep=True)
    if preset_name == "balanced":
        entry = registry.reset_model_config(entry.id)
        return {"model": entry.model_dump(), "cli_preview": engine.preview_command(entry.id)}
    elif preset_name == "speed":
        cfg.parallel_slots = 1
        cfg.flash_attn = "on"
        cfg.cache_type_k = "q8_0"
        cfg.cache_type_v = "q8_0"
        cfg.batch_size = 2048
        cfg.ubatch_size = 2048
        cfg.kv_unified = True
        cfg.cache_prompt = True
        cfg.cache_ram_mb = 8192
        cfg.repack = True
        cfg.op_offload = True
        cfg.spec_type = "ngram-cache"
    elif preset_name == "context":
        cfg.parallel_slots = 1
        cfg.flash_attn = "on"
        cfg.cache_type_k = "q4_0"
        cfg.cache_type_v = "q4_0"
        cfg.kv_unified = True
        cfg.fit = "on"
        cfg.ctx_size = min(entry.native_context or 262144, 196608 if entry.size_gb <= 9.0 else 131072)
        cfg.ubatch_size = 1024
        cfg.cache_ram_mb = 12288
    elif preset_name == "throughput":
        cfg.parallel_slots = 4 if entry.size_gb <= 9.0 else 2
        cfg.cont_batching = True
        cfg.kv_unified = True
        cfg.flash_attn = "on"
        cfg.cache_type_k = "q8_0"
        cfg.cache_type_v = "q8_0"
        cfg.batch_size = 4096
        cfg.ubatch_size = 1024
        cfg.cache_ram_mb = 16384

    updated = registry.update_model_config(entry.id, cfg)
    telemetry.add_log("gateway", f"Applied '{preset_name}' optimization preset to '{entry.id}'.", level="info")
    return {"model": updated.model_dump(), "cli_preview": engine.preview_command(updated.id)}


@router.post("/api/models/{model_id:path}/preview-cmd")
async def preview_model_cmd(model_id: str, config: ModelLaunchConfig) -> dict[str, str]:
    cmd = engine.preview_command(model_id, config_override=config)
    if not cmd:
        raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
    return {"command": cmd}


@router.get("/api/loras")
async def get_loras() -> dict[str, Any]:
    return {
        "loras": [l.model_dump() for l in registry.list_loras()],
        "loaded_loras": engine.loaded_loras,
        "current_model_id": engine.current_model_id,
        "engine_status": engine.status,
    }


@router.post("/api/loras/live")
async def update_live_loras(body: LiveLoraUpdateRequest) -> dict[str, Any]:
    try:
        updated = await engine.apply_live_loras([a.model_dump(exclude_none=True) for a in body.adapters])
        return {"loaded_loras": updated}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/api/loras/attach")
async def attach_loras(body: AttachLorasRequest) -> dict[str, Any]:
    entry = registry.get_model(body.model_id)
    if not entry:
        raise HTTPException(status_code=404, detail=f"Model not found: {body.model_id}")

    resolved: list[AttachedLora] = []
    for item in body.loras:
        if Path(item.path).is_file():
            resolved.append(item)
        else:
            found = registry.get_lora(item.lora_id)
            if found:
                resolved.append(
                    AttachedLora(
                        lora_id=found.id,
                        path=found.path,
                        scale=item.scale,
                        enabled=item.enabled,
                    )
                )

    cfg = entry.config.model_copy(deep=True)
    cfg.loras = resolved
    registry.update_model_config(entry.id, cfg)

    if body.reload_if_active and engine.current_model_id == entry.id and engine.status == "ready":
        # If exact same files, live update; otherwise cleanly reload with new --lora list
        await engine.load_model(entry.id, force_reload=False)

    return {
        "model_id": entry.id,
        "loras": [x.model_dump() for x in cfg.loras],
        "engine": engine.get_state(),
    }


@router.get("/api/logs")
async def get_logs(limit: int = Query(default=400, ge=10, le=2500), source: str = "all") -> dict[str, Any]:
    return {"logs": telemetry.get_logs(limit=limit, source=source)}


@router.post("/api/logs/clear")
async def clear_logs() -> dict[str, bool]:
    telemetry.clear_logs()
    return {"ok": True}


# ==============================================================================
# Hugging Face Hub Search & Download Endpoints
# ==============================================================================


@router.get("/api/hf/search")
async def hf_search(
    q: str = "",
    filter: str = Query(default="gguf", pattern="^(gguf|lora|all)$"),
    sort: str = Query(default="downloads", pattern="^(downloads|likes|lastModified|trendingScore)$"),
    limit: int = Query(default=24, ge=1, le=60),
) -> dict[str, Any]:
    try:
        return await hf_hub.search_repos(query=q, filter_mode=filter, sort=sort, limit=limit)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/hf/repo/{repo_id:path}/files")
async def hf_repo_files(repo_id: str, revision: str = "main") -> dict[str, Any]:
    try:
        return await hf_hub.get_repo_files(repo_id=repo_id, revision=revision)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.post("/api/hf/download")
async def hf_start_download(body: HFDownloadRequest) -> dict[str, Any]:
    try:
        job = await hf_hub.start_download(
            repo_id=body.repo_id,
            filename=body.filename,
            files=body.files,
            target=body.target,
            revision=body.revision,
        )
        return {"download": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/api/hf/downloads")
async def hf_list_downloads() -> dict[str, Any]:
    return {"downloads": hf_hub.list_downloads()}


@router.post("/api/hf/downloads/{download_id}/cancel")
async def hf_cancel_download(download_id: str, delete_partial: bool = False) -> dict[str, Any]:
    try:
        job = await hf_hub.cancel_download(download_id, delete_partial=delete_partial)
        return {"download": job}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/api/hf/downloads/{download_id}")
async def hf_delete_download_record(download_id: str) -> dict[str, bool]:
    hf_hub.remove_download_record(download_id)
    return {"ok": True}


@router.post("/api/hf/token")
async def hf_set_token(body: HFTokenRequest) -> dict[str, bool]:
    hf_hub.set_token(body.token)
    return {"configured": hf_hub.has_token()}


# ==============================================================================
# llama.cpp Auto-Updater Endpoints
# ==============================================================================


@router.get("/api/updater/status")
async def get_updater_status() -> dict[str, Any]:
    return {"updater": updater.get_state()}


@router.post("/api/updater/check")
async def trigger_updater_check() -> dict[str, Any]:
    return {"updater": await updater.check_for_update(trigger="manual")}


@router.post("/api/updater/install")
async def trigger_updater_install() -> dict[str, Any]:
    try:
        res = await updater.install_update(engine)
        return {"updater": res, "engine": engine.get_state()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ==============================================================================
# Live WebSocket Telemetry & Logs Stream
# ==============================================================================


@router.websocket("/ws/telemetry")
async def ws_telemetry(ws: WebSocket) -> None:
    await telemetry.register_ws(ws)
    try:
        await ws.send_json(
            {
                "type": "init",
                "engine": engine.get_state(),
                "telemetry": telemetry.snapshot(),
                "updater": updater.get_state(),
                "logs": telemetry.get_logs(limit=300),
                "downloads": hf_hub.list_downloads(),
            }
        )
        while True:
            # Keepalive / optional client ping handling
            msg = await ws.receive_text()
            if msg == "ping":
                await ws.send_json({"type": "pong"})
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        telemetry.unregister_ws(ws)
