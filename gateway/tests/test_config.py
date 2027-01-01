import asyncio
import json
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app import main, registry
from app.config import settings
from app.config_store import validate_config_text


def test_jsonc_reports_the_offending_model_and_line() -> None:
    result = validate_config_text('''{
      "engine": {"ctx_size": 2048},
      "models": {
        "One": {"ctx": 4096, "alias": "https://example.org/*ok*/"},
        "Two": {
          /* comment */
          "ctx": 1,
          "ctz": 2048
        }
      }
    }''')
    assert not result["ok"]
    assert {(p["field"], p["line"]) for p in result["problems"]} == {
        ("models.Two.ctx", 7), ("models.Two.ctz", 8)
    }
    for invalid in ('{"engine":null}', '{"models":null}', '{"engine":{}, "engine":{}}',
                    '{} /*', '{"engine":{"ctx": 2/**/048}}', '{"engnie":{}}'):
        assert not validate_config_text(invalid)["ok"]


def test_numeric_inputs_accept_engine_and_model_defaults() -> None:
    class NumberInputs(HTMLParser):
        def __init__(self):
            super().__init__()
            self.inputs = []

        def handle_starttag(self, tag, attrs):
            field = dict(attrs)
            if tag == "input" and field.get("type") == "number" and "name" in field:
                self.inputs.append(field)

    parser = NumberInputs()
    parser.feed((main.STATIC_DIR / "index.html").read_text(encoding="utf-8"))
    assert {"ctx_size", "batch_size", "ubatch_size"} <= {f["name"] for f in parser.inputs}
    for defaults in (registry.GlobalEngineDefaults(), registry.ModelLaunchConfig()):
        for field in parser.inputs:
            key = field["name"]
            if not hasattr(defaults, key):
                continue
            value = Decimal(str(getattr(defaults, key)))
            minimum = Decimal(field["min"])
            assert minimum <= value <= Decimal(field["max"]), key
            step = field.get("step", "1")
            assert step == "any" or (value - minimum) % Decimal(step) == 0, key


async def test_editor_preserves_inheritance_and_offline_models(local_registry, tmp_path: Path, client) -> None:
    local_registry.replace_all_from_document(local_registry.global_defaults, {"Offline": {"alias": "kept"}})
    editor = (await client.post("/api/config/read")).json()
    doc = json.loads(editor["text"])
    assert doc["models"]["Offline"] == {"alias": "kept"}
    doc["engine"]["ctx_size"] = 4096
    doc["models"]["Demo"]["alias"] = "changed"
    saved = await client.post("/api/config/save", json={"text": json.dumps(doc), "revision": editor["revision"]})
    assert saved.status_code == 200
    assert local_registry.get_model("Other").config.ctx_size == 4096
    assert local_registry.get_model("Demo").config.alias == "changed"
    stored = json.loads((tmp_path / "engine_config.json").read_text(encoding="utf-8"))
    assert "Other" not in stored["models"]
    assert stored["models"]["Offline"] == {"alias": "kept"}
    assert (await client.post("/api/config/save", json={"text": '{"engine":{"ctx":8192}}'})).is_success
    assert registry.ModelRegistry().get_model("Demo").config.alias == "changed"


async def test_stale_edit_does_not_overwrite_saved_changes(client) -> None:
    editor = (await client.post("/api/config/read")).json()
    version = editor["revision"]
    assert (await client.get("/api/models")).json()["revision"] == version
    saved = await client.put("/api/models/Demo/config", json={"config": {"alias": "new"}, "revision": version})
    assert saved.is_success
    for response in (
        await client.post("/api/config/save", json={"text": editor["text"], "revision": version}),
        await client.put("/api/config/global", json={"engine": {}, "revision": version}),
        await client.put("/api/models/Demo/config", json={"config": {}, "revision": version}),
    ):
        assert response.status_code == 409
    assert registry.ModelRegistry().get_model("new").id == "Demo"


async def test_store_failures_keep_disk_and_in_memory_settings(local_registry, monkeypatch, tmp_path, client) -> None:
    model = local_registry.get_model("Demo")
    local_registry.update_model_config("Demo", model.config.model_copy(update={"alias": "original"}))
    original = registry.ENGINE_CONFIG_PATH.read_bytes()
    with monkeypatch.context() as patch:
        def fail_replace(*args):
            raise PermissionError("file in use")
        patch.setattr(Path, "replace", fail_replace)
        with pytest.raises(PermissionError):
            local_registry.reset_model_config("Demo")
        with pytest.raises(PermissionError):
            local_registry.update_model_config("Demo", model.config.model_copy(update={"alias": "lost"}))
    assert model.config.alias == "original"
    assert registry.ENGINE_CONFIG_PATH.read_bytes() == original
    assert not list(tmp_path.glob(".engine_config-*"))
    registry.ENGINE_CONFIG_PATH.write_text("{broken")
    registry.LEGACY_CONFIG_STORE_PATH.write_text("{}")
    assert (await client.put("/api/models/Demo/config", json={"config": {}})).status_code == 409
    registry.ModelRegistry()
    assert registry.ENGINE_CONFIG_PATH.read_text() == "{broken"


async def test_startup_uses_saved_flags_and_respects_no_auto_load(local_registry, monkeypatch) -> None:
    local_registry.update_global_defaults(local_registry.global_defaults.model_copy(update={
        "default_model": "Other", "auto_load_default_model": True,
        "check_llama_update_on_start": False, "auto_update_llama_cpp": False,
    }))
    monkeypatch.setattr(main.engine, "probe_devices", AsyncMock())
    monkeypatch.setattr(main.updater, "detect_local_version", AsyncMock())
    monkeypatch.setattr(main.engine, "unload_model", AsyncMock())
    monkeypatch.setattr(main.telemetry, "start_background", lambda engine: None)
    monkeypatch.setattr(main, "_startup_update_check", AsyncMock())
    monkeypatch.setattr(main, "_auto_boot_default_model", AsyncMock())
    async with main.lifespan(main.app):
        await asyncio.sleep(0)
    main._auto_boot_default_model.assert_awaited_once_with(None)
    main._startup_update_check.assert_not_awaited()
    main.updater.detect_local_version.assert_awaited_once()
    assert main.updater.get_state()["auto_check_on_start"] is False
    assert local_registry.resolve_initial_model_id() == "Other"

    monkeypatch.setenv("AUTO_LOAD_DEFAULT_MODEL", "false")
    monkeypatch.setattr(settings, "auto_load_default_model", False)
    local_registry.global_defaults.check_llama_update_on_start = True
    local_registry.global_defaults.auto_update_llama_cpp = True
    async with main.lifespan(main.app):
        await asyncio.sleep(0)
    main._auto_boot_default_model.assert_awaited_once()
    main._startup_update_check.assert_awaited_once_with(True)
    assert main.updater.get_state()["auto_install_on_start"] is True
