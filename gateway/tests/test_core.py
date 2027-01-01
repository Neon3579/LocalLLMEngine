from __future__ import annotations

import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.engine import build_llama_args
from app.gguf_meta import infer_quantization_from_name, parse_split_shard, read_gguf_metadata
from app.main import app
from app.registry import AttachedLora, ModelEntry, ModelLaunchConfig, parse_hermes_presets, registry
from app.updater import _parse_version_text, select_best_windows_assets


def _write_synthetic_gguf(path: Path, kvs: dict[str, tuple[str, object]]) -> None:
    """Create a tiny valid GGUF v3 header for testing."""
    with path.open("wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for key, (kind, val) in kvs.items():
            kb = key.encode("utf-8")
            f.write(struct.pack("<Q", len(kb)) + kb)
            if kind == "str":
                vb = str(val).encode("utf-8")
                f.write(struct.pack("<IQ", 8, len(vb)) + vb)
            elif kind == "u32":
                f.write(struct.pack("<II", 4, int(val)))
            elif kind == "f32":
                f.write(struct.pack("<If", 6, float(val)))


def test_gguf_metadata_parser_model_and_lora(tmp_path: Path) -> None:
    model_file = tmp_path / "TestModel-Q4_K_M.gguf"
    _write_synthetic_gguf(
        model_file,
        {
            "general.architecture": ("str", "qwen3"),
            "general.name": ("str", "Test Qwen3"),
            "general.type": ("str", "model"),
            "qwen3.context_length": ("u32", 131072),
            "qwen3.block_count": ("u32", 36),
        },
    )
    meta = read_gguf_metadata(model_file)
    assert meta.gguf_version == 3
    assert meta.architecture == "qwen3"
    assert meta.context_length == 131072
    assert meta.block_count == 36
    assert meta.quantization == "Q4_K_M"
    assert meta.is_lora is False

    lora_file = tmp_path / "custom-adapter.gguf"
    _write_synthetic_gguf(
        lora_file,
        {
            "general.architecture": ("str", "qwen3"),
            "general.type": ("str", "adapter"),
            "adapter.type": ("str", "lora"),
            "adapter.lora.alpha": ("f32", 16.0),
        },
    )
    lmeta = read_gguf_metadata(lora_file)
    assert lmeta.is_lora is True
    assert lmeta.adapter_type == "lora"
    assert lmeta.lora_alpha == pytest.approx(16.0)


def test_quantization_and_split_shard_detection() -> None:
    assert infer_quantization_from_name("Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf") == "Ora-2.5bpw"
    assert infer_quantization_from_name("Qwen3-30B-A3B-IQ3_S_RCO.gguf") == "IQ3_S_RCO"
    assert infer_quantization_from_name("Nanbeige4.3-3B-Korean-Q8_0.gguf") == "Q8_0"

    sp = parse_split_shard("BigModel-Q4_K_M-00001-of-00003.gguf")
    assert sp == ("BigModel-Q4_K_M", 1, 3)
    assert parse_split_shard("SingleModel-Q4_K_M.gguf") is None


def test_hermes_presets_parser(tmp_path: Path) -> None:
    ini = tmp_path / "presets.ini"
    ini.write_text(
        '# hermes-decision: {"model_id": "Demo-30B", "window": 98304, "spilled": false}\n'
        "[Demo-30B]\n"
        "ctx-size = 98304\n"
        "cache-type-k = q8_0\n"
        "cache-type-v = q8_0\n"
        "flash-attn = on\n",
        encoding="utf-8",
    )
    parsed = parse_hermes_presets(ini)
    assert "Demo-30B" in parsed
    assert parsed["Demo-30B"]["ctx-size"] == "98304"
    assert parsed["Demo-30B"]["_decision"]["spilled"] is False


def test_build_llama_args_optimization_and_lora(tmp_path: Path) -> None:
    model_path = tmp_path / "demo.gguf"
    model_path.write_bytes(b"GGUF")
    lora_path = tmp_path / "demo-lora.gguf"
    lora_path.write_bytes(b"GGUF")

    cfg = ModelLaunchConfig(
        ctx_size=98304,
        ngl="999",
        fit="on",
        fit_target_mb=1024,
        flash_attn="on",
        cache_type_k="q8_0",
        cache_type_v="q8_0",
        batch_size=2048,
        ubatch_size=1024,
        parallel_slots=2,
        kv_unified=True,
        cache_prompt=True,
        cache_ram_mb=8192,
        spec_type="ngram-cache",
        loras=[AttachedLora(lora_id="demo-lora", path=str(lora_path), scale=1.1, enabled=True)],
    )
    entry = ModelEntry(
        id="demo",
        filename="demo.gguf",
        path=str(model_path),
        source="local",
        size_bytes=1024,
        size_gb=0.01,
        config=cfg,
    )
    args = build_llama_args(entry, cfg, cfg.loras)
    assert "-fa" in args and args[args.index("-fa") + 1] == "on"
    assert "-ctk" in args and args[args.index("-ctk") + 1] == "q8_0"
    assert "-kvu" in args
    assert "-cb" in args
    assert "--metrics" in args
    assert "--slots" in args
    assert "--spec-type" in args and args[args.index("--spec-type") + 1] == "ngram-cache"
    assert "--lora" in args
    assert "--lora-init-without-apply" in args
    assert "--lora-scaled" not in args  # Avoids Windows ':' split bug


def test_updater_version_and_windows_cuda_asset_selection() -> None:
    ver_line, build_num, commit = _parse_version_text(
        "version: 1.1.0-dev (build 12969, commit 74e7f4465)\nbuilt with Clang 22.1.8"
    )
    assert build_num == 12969
    assert commit == "74e7f4465"
    assert "12969" in ver_line

    assets = [
        {"name": "llama-b13876-bin-win-cpu-x64.zip", "size": 27_000_000, "browser_download_url": "https://example/cpu.zip"},
        {"name": "llama-b13876-bin-win-cuda-12.4-x64.zip", "size": 375_000_000, "browser_download_url": "https://example/cu124.zip"},
        {"name": "llama-b13876-bin-win-cuda-13.5-x64.zip", "size": 220_000_000, "browser_download_url": "https://example/cu135.zip"},
        {"name": "cudart-llama-bin-win-cuda-13.5-x64.zip", "size": 406_000_000, "browser_download_url": "https://example/cudart135.zip"},
        {"name": "llama-b13876-bin-win-cuda-13.5-arm64.zip", "size": 208_000_000, "browser_download_url": "https://example/arm.zip"},
    ]
    main_a, cudart_a = select_best_windows_assets(assets, preferred_cuda_major=13)
    assert main_a is not None and main_a.name == "llama-b13876-bin-win-cuda-13.5-x64.zip"
    assert cudart_a is not None and cudart_a.name == "cudart-llama-bin-win-cuda-13.5-x64.zip"


def test_routes_and_registry_health() -> None:
    models, _ = registry.scan()
    assert isinstance(models, list)

    # Test dashboard & OpenAI models routes without triggering model auto-load or network check
    from app.config import settings

    prev_load = settings.auto_load_default_model
    prev_upd = settings.check_llama_update_on_start
    settings.auto_load_default_model = False
    settings.check_llama_update_on_start = False
    try:
        with TestClient(app) as client:
            r_root = client.get("/")
            assert r_root.status_code == 200
            assert "LocalLLMEngine" in r_root.text

            r_v1 = client.get("/v1/models")
            assert r_v1.status_code == 200
            data = r_v1.json()
            assert data["object"] == "list"
            assert isinstance(data["data"], list)

            r_status = client.get("/api/status")
            assert r_status.status_code == 200
            st = r_status.json()
            assert "engine" in st and "telemetry" in st and "server" in st and "updater" in st

            r_upd = client.get("/api/updater/status")
            assert r_upd.status_code == 200
    finally:
        settings.auto_load_default_model = prev_load
        settings.check_llama_update_on_start = prev_upd
