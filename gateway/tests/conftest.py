from pathlib import Path

import httpx
import pytest

from app import api_dashboard, config_store, engine, main, openai_proxy, registry, updater
from app.config import settings
from app.telemetry import telemetry


@pytest.fixture
def local_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> registry.ModelRegistry:
    """Keep writes, discovery and startup settings independent of the local installation."""
    models = tmp_path / "models"
    models.mkdir()
    for model_id in ("Demo", "Other"):
        (models / f"{model_id}.gguf").write_bytes(b"GGUF")
    monkeypatch.setattr(settings, "models_dir", str(models))
    monkeypatch.setattr(settings, "loras_dir", str(models / "loras"))
    for key in ("hermes_models_dir", "hermes_presets_path", "extra_model_dirs", "gateway_api_key"):
        monkeypatch.setattr(settings, key, "")
    for key in ("DEFAULT_MODEL", "AUTO_LOAD_DEFAULT_MODEL", "CHECK_LLAMA_UPDATE_ON_START", "AUTO_UPDATE_LLAMA_CPP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(telemetry, "_log_file_path", tmp_path / "server.log")
    monkeypatch.setattr(registry, "LEGACY_CONFIG_STORE_PATH", tmp_path / "models_config.json")
    for module in (registry, config_store):
        monkeypatch.setattr(module, "ENGINE_CONFIG_PATH", tmp_path / "engine_config.json")
    isolated = registry.ModelRegistry()
    for module in (registry, config_store, api_dashboard, main, engine, updater, openai_proxy):
        monkeypatch.setattr(module, "registry", isolated)
    return isolated


@pytest.fixture
async def client(local_registry):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test") as client:
        yield client
