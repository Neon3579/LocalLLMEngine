import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app import api_dashboard, openai_proxy
from app.config import settings
from app.engine import LlamaServerManager
from app.registry import AttachedLora
from app.telemetry import telemetry


class FakeServer:
    pid = 123
    returncode = None
    stdout = stderr = None

    def __init__(self):
        self.done = asyncio.Event()

    async def wait(self):
        await self.done.wait()
        return self.returncode

    def terminate(self):
        self.returncode = 0
        self.done.set()


@pytest.fixture
async def manager(local_registry, monkeypatch, tmp_path):
    binary = tmp_path / "llama-server.exe"
    binary.touch()
    monkeypatch.setattr(settings, "llama_bin", str(binary))
    manager = LlamaServerManager()
    monkeypatch.setattr(api_dashboard, "engine", manager)
    monkeypatch.setattr(openai_proxy, "engine", manager)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=lambda *a, **kw: FakeServer()))
    monkeypatch.setattr(manager, "_wait_until_ready", AsyncMock(return_value=True))
    try:
        yield manager
    finally:
        await manager.unload_model()


async def test_saved_config_and_running_config_only_converge_on_reload(manager, local_registry):
    config = local_registry.models["Demo"].config
    loaded = await manager.load_model("Demo")
    assert not loaded["reload_required"]
    new = config.model_copy(update={"alias": "named"})
    local_registry.update_model_config("Demo", new)
    assert not manager.reload_required
    local_registry.update_model_config("named", new.model_copy(update={"ctx_size": 4096}))
    local_registry.scan()
    assert manager.reload_required
    assert manager.get_state()["active_config"]["ctx_size"] == config.ctx_size
    refreshed = await manager.load_model("named")
    assert not refreshed["reload_required"]
    assert refreshed["active_config"]["ctx_size"] == 4096
    assert manager._wait_until_ready.await_count == 2
    telemetry.slots = [{"id": 0, "n_ctx": 4096}]
    telemetry.kv_cache_ratio = 0.6
    assert (await manager.unload_model())["active_config"] is None
    assert not telemetry.slots and not telemetry.kv_cache_ratio


async def test_failed_start_cleans_up_process_and_target(manager, monkeypatch):
    process = FakeServer()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=process))
    monkeypatch.setattr(manager, "_sync_and_apply_loras_unlocked", AsyncMock(side_effect=RuntimeError("LoRA failed")))
    with pytest.raises(RuntimeError, match="LoRA failed"):
        await manager.load_model("Demo")
    state = manager.get_state()
    assert process.done.is_set()
    assert state["status"] == "error"
    assert state["current_model_id"] is state["target_model_id"] is state["active_config"] is None
    assert state["pid"] is None


async def test_reload_failure_is_distinct_from_save_failure(client, manager, monkeypatch):
    await manager.load_model("Demo")
    monkeypatch.setattr(manager, "_start_process", AsyncMock(side_effect=OSError("unable to start")))
    response = await client.post("/api/config/save", json={
        "text": '{"models": {"Demo": {"ctx": 8192}}}', "reload_if_active": True,
    })
    body = response.json()
    assert response.is_success and body["saved"] and body["reload_error"] == "unable to start"
    assert body["server_engine"]["status"] == "error"
    after = (await client.post("/api/config/read")).json()
    assert after["revision"] == body["revision"]
    assert json.loads(after["text"])["models"]["Demo"]["ctx_size"] == 8192


async def test_stream_handles_split_utf8_and_upstream_read_failure(manager, client, monkeypatch):
    await manager.load_model("Demo")
    packet = 'data: {"choices":[{"delta":{"content":"한"}}]}\n\ndata: [DONE]\n\n'.encode()

    class SplitStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            split = packet.index("한".encode()) + 1
            yield packet[:split]
            yield packet[split:]

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"part"
            raise httpx.ReadError("connection lost")

    responses = iter([httpx.Response(200, stream=SplitStream()), httpx.Response(503, stream=BrokenStream())])
    transport = httpx.MockTransport(lambda request: next(responses))
    async with httpx.AsyncClient(transport=transport, base_url="http://llama") as upstream:
        monkeypatch.setattr(openai_proxy, "get_proxy_client", lambda: upstream)
        body = {"model": "Demo", "stream": True}
        before = telemetry.total_requests
        response = await client.post("/v1/chat/completions", json=body)
        assert response.content == packet
        assert telemetry.total_requests == before + 1
        assert telemetry.requests[-1].generated_tokens == 1
        assert telemetry.active_requests == 0
        failed = await client.post("/v1/chat/completions", json=body)
        assert failed.status_code == 502
        assert telemetry.active_requests == 0


def add_adapter(registry, name):
    path = settings.resolved_loras_dir / f"{name}.gguf"
    path.write_bytes(b"GGUF")
    registry.scan()
    return AttachedLora(lora_id=name, path=str(path))


async def test_inline_adapter_is_per_request_and_does_not_change_defaults(manager, local_registry, client, monkeypatch):
    base = add_adapter(local_registry, "base")
    add_adapter(local_registry, "extra")
    base.scale = 0.5
    cfg = local_registry.models["Demo"].config.model_copy(update={"loras": [base]})
    local_registry.update_model_config("Demo", cfg)

    async def sync(adapters):
        manager.loaded_loras = [{"id": idx, **a.model_dump()} for idx, a in enumerate(adapters)]

    monkeypatch.setattr(manager, "_sync_and_apply_loras_unlocked", sync)
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [], "usage": {"completion_tokens": 1}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle), base_url="http://llama") as upstream:
        monkeypatch.setattr(openai_proxy, "get_proxy_client", lambda: upstream)
        for model in ("Demo@extra", "Demo", "Demo@extra", "Demo@base"):
            response = await client.post("/v1/chat/completions", json={"model": model, "messages": []})
            assert response.status_code == 200
        bad = await client.post("/v1/chat/completions", json={"model": "Demo", "lora": [{"id": 0, "scale": "bad"}]})
        assert bad.status_code == 400
    assert [r.get("lora") for r in requests] == [
        [{"id": 1, "scale": 1.0}], None, [{"id": 1, "scale": 1.0}], [{"id": 0, "scale": 0.5}]
    ]
    assert [m.loras[0]["lora_id"] for m in list(telemetry.requests)[-4:]] == ["extra", "base", "extra", "base"]
    assert [l["enabled"] for l in manager.loaded_loras] == [True, False]
    assert local_registry.models["Demo"].config.loras == [base]
    assert manager._wait_until_ready.await_count == 1
    assert not manager.reload_required


async def test_live_lora_updates_only_commit_after_backend_success(manager, local_registry, monkeypatch):
    adapter = add_adapter(local_registry, "style")
    config = local_registry.models["Demo"].config.model_copy(update={"loras": [adapter]})
    local_registry.update_model_config("Demo", config)
    monkeypatch.setattr(httpx.AsyncClient, "get", AsyncMock(return_value=httpx.Response(200, json=[{"id": 4}])))
    send = AsyncMock(return_value=httpx.Response(200))
    monkeypatch.setattr(httpx.AsyncClient, "post", send)
    await manager.load_model("Demo")
    send.return_value = httpx.Response(500, text="backend error")
    with pytest.raises(RuntimeError, match="backend error"):
        await manager.apply_live_loras([{"id": 4, "scale": 0.0}])
    assert manager.loaded_loras[0]["scale"] == 1.0
    assert local_registry.models["Demo"].config.loras[0].scale == 1.0
    send.return_value = httpx.Response(200)
    await manager.apply_live_loras([{"id": 4, "scale": 0.0, "enabled": False}])
    assert manager.loaded_loras[0]["scale"] == 0.0
    assert not local_registry.models["Demo"].config.loras[0].enabled
    assert not manager.reload_required
