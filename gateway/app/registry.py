from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .config import DATA_DIR, ROOT_DIR, settings
from .gguf_meta import GGUFMetadata, parse_split_shard, read_gguf_metadata

LEGACY_CONFIG_STORE_PATH = DATA_DIR / "models_config.json"
ENGINE_CONFIG_PATH = DATA_DIR / "engine_config.json"


class ConfigConflictError(RuntimeError):
    """The live registry no longer matches the file on disk."""



KvCacheType = Literal["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q5_0", "q5_1", "q4_0", "q4_1", "iq4_nl"]
SpecType = Literal[
    "none",
    "ngram-cache",
    "ngram-mod",
    "ngram-simple",
    "draft-dflash",
    "draft-dflash2",
    "draft-simple",
    "draft-eagle3",
    "draft-mtp",
]


class AttachedLora(BaseModel):
    lora_id: str
    path: str
    scale: float = Field(default=1.0, ge=-4.0, le=4.0)
    enabled: bool = True


class GlobalEngineDefaults(BaseModel):
    default_model: str = ""
    auto_load_default_model: bool = True
    ctx_size: int = Field(default=65536, ge=512, le=2097152)
    cache_type_k: KvCacheType = "q8_0"
    cache_type_v: KvCacheType = "q8_0"
    flash_attn: Literal["on", "off", "auto"] = "on"
    gpu: str = "auto"  # "auto" | "0" | "CUDA0" | "0,1" | "none"
    main_gpu: int = Field(default=0, ge=0, le=16)
    tensor_split: str = ""
    ngl: str = "auto"
    fit: Literal["on", "off"] = "on"
    fit_target_mb: int = Field(default=1024, ge=0, le=16384)
    parallel_slots: int = Field(default=2, ge=1, le=32)
    kv_unified: bool = True
    kv_unified_per_slot: int = Field(default=0, ge=0, le=2097152)
    cont_batching: bool = True
    cache_prompt: bool = True
    cache_ram_mb: int = Field(default=8192, ge=-1, le=65536)
    slot_prompt_similarity: float = Field(default=0.10, ge=0.0, le=1.0)
    batch_size: int = Field(default=2048, ge=64, le=16384)
    ubatch_size: int = Field(default=1024, ge=64, le=16384)
    threads: int = Field(default=8, ge=1, le=128)
    threads_batch: int = Field(default=0, ge=0, le=128)
    repack: bool = True
    op_offload: bool = True
    spec_type: SpecType = "none"
    reasoning: Literal["auto", "on", "off"] = "auto"
    reasoning_effort: Literal["", "none", "low", "medium", "high"] = ""
    reasoning_format: Literal["auto", "deepseek", "deepseek-legacy", "none"] = "auto"
    reasoning_budget: int = Field(default=-1, ge=-1, le=262144)
    temp: float = Field(default=1.0, ge=0.0, le=3.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=64, ge=0, le=1000)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.0, ge=0.5, le=2.5)
    repeat_last_n: int = Field(default=64, ge=-1, le=8192)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    check_llama_update_on_start: bool = True
    auto_update_llama_cpp: bool = False


class ModelLaunchConfig(BaseModel):
    alias: str = ""
    ctx_size: int = Field(default=65536, ge=512, le=2097152)
    gpu: str = "auto"  # "auto" | "0" | "CUDA0" | "0,1" | "none"
    main_gpu: int = Field(default=0, ge=0, le=16)
    tensor_split: str = ""
    ngl: str = "auto"  # "auto" | "all" | "999" | "0".."999"
    fit: Literal["on", "off"] = "on"
    fit_target_mb: int = Field(default=1024, ge=0, le=16384)
    flash_attn: Literal["on", "off", "auto"] = "on"
    cache_type_k: KvCacheType = "q8_0"
    cache_type_v: KvCacheType = "q8_0"
    batch_size: int = Field(default=2048, ge=64, le=16384)
    ubatch_size: int = Field(default=1024, ge=64, le=16384)
    parallel_slots: int = Field(default=2, ge=1, le=32)
    cont_batching: bool = True
    kv_unified: bool = True
    kv_unified_per_slot: int = Field(default=0, ge=0, le=2097152)
    cache_prompt: bool = True
    cache_ram_mb: int = Field(default=8192, ge=-1, le=65536)
    slot_prompt_similarity: float = Field(default=0.10, ge=0.0, le=1.0)
    threads: int = Field(default=8, ge=1, le=128)
    threads_batch: int = Field(default=0, ge=0, le=128)
    repack: bool = True
    op_offload: bool = True
    mlock: bool = False
    no_mmap: bool = False
    cpu_moe: bool = False
    n_cpu_moe: int = Field(default=0, ge=0, le=256)
    spec_type: SpecType = "none"
    drafter_path: str = ""
    spec_draft_n_max: int = Field(default=4, ge=1, le=32)
    reasoning: Literal["auto", "on", "off"] = "auto"
    reasoning_effort: Literal["", "none", "low", "medium", "high"] = ""
    reasoning_format: Literal["auto", "deepseek", "deepseek-legacy", "none"] = "auto"
    reasoning_budget: int = Field(default=-1, ge=-1, le=262144)
    temp: float = Field(default=1.0, ge=0.0, le=3.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=64, ge=0, le=1000)
    min_p: float = Field(default=0.05, ge=0.0, le=1.0)
    repeat_penalty: float = Field(default=1.0, ge=0.5, le=2.5)
    repeat_last_n: int = Field(default=64, ge=-1, le=8192)
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    loras: list[AttachedLora] = Field(default_factory=list)


class ModelEntry(BaseModel):
    id: str
    filename: str
    path: str
    source: Literal["hermes", "local", "extra"]
    size_bytes: int
    size_gb: float
    shard_count: int = 1
    quantization: str = "GGUF"
    architecture: str = ""
    general_name: str = ""
    native_context: Optional[int] = None
    block_count: Optional[int] = None
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    is_drafter: bool = False
    hermes_spilled: Optional[bool] = None
    hermes_preset: bool = False
    config: ModelLaunchConfig = Field(default_factory=ModelLaunchConfig)


class LoraEntry(BaseModel):
    id: str
    filename: str
    path: str
    source: Literal["local", "hermes", "extra"]
    size_bytes: int
    size_mb: float
    architecture: str = ""
    lora_alpha: Optional[float] = None


def parse_hermes_presets(presets_path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """Parse Hermes Agent presets.ini and # hermes-decision comments."""
    if not presets_path or not presets_path.is_file():
        return {}

    result: dict[str, dict[str, Any]] = {}
    pending_decision: dict[str, Any] = {}
    current_section: Optional[str] = None

    try:
        lines = presets_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return {}

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.match(r"#\s*hermes-decision:\s*(\{.*\})", line)
            if m:
                try:
                    pending_decision = json.loads(m.group(1))
                except json.JSONDecodeError:
                    pending_decision = {}
            continue
        if line.startswith("[") and line.endswith("]"):
            current_section = line[1:-1].strip()
            entry = result.setdefault(current_section, {})
            if pending_decision and pending_decision.get("model_id") == current_section:
                entry["_decision"] = pending_decision
            pending_decision = {}
            continue
        if current_section and "=" in line:
            k, v = line.split("=", 1)
            result[current_section][k.strip().lower()] = v.strip()

    return result


def env_global_defaults() -> GlobalEngineDefaults:
    return GlobalEngineDefaults(
        default_model=settings.default_model,
        auto_load_default_model=settings.auto_load_default_model,
        ctx_size=settings.default_ctx_size,
        cache_type_k=settings.default_cache_type_k,  # type: ignore[arg-type]
        cache_type_v=settings.default_cache_type_v,  # type: ignore[arg-type]
        flash_attn=settings.default_flash_attn if settings.default_flash_attn in ("on", "off", "auto") else "on",
        fit=settings.default_fit if settings.default_fit in ("on", "off") else "on",
        fit_target_mb=settings.default_fit_target_mb,
        parallel_slots=settings.default_parallel_slots,
        kv_unified=settings.default_kv_unified,
        cache_ram_mb=settings.default_cache_ram_mb,
        batch_size=settings.default_batch_size,
        ubatch_size=settings.default_ubatch_size,
        threads=settings.default_threads,
        spec_type=settings.default_spec_type,  # type: ignore[arg-type]
        reasoning_effort=settings.default_reasoning_effort,  # type: ignore[arg-type]
        temp=settings.default_temp,
        top_p=settings.default_top_p,
        top_k=settings.default_top_k,
        check_llama_update_on_start=settings.check_llama_update_on_start,
        auto_update_llama_cpp=settings.auto_update_llama_cpp,
    )


def build_default_config_for_model(
    model_id: str,
    meta: GGUFMetadata,
    size_bytes: int,
    hermes_preset: Optional[dict[str, Any]] = None,
    global_defaults: Optional[GlobalEngineDefaults] = None,
) -> tuple[ModelLaunchConfig, Optional[bool]]:
    """Construct hardware-optimized launch settings from global defaults + Hermes preset."""
    gd = global_defaults or env_global_defaults()
    cfg = ModelLaunchConfig(
        ctx_size=gd.ctx_size,
        gpu=gd.gpu,
        main_gpu=gd.main_gpu,
        tensor_split=gd.tensor_split,
        ngl=gd.ngl,
        fit=gd.fit,
        fit_target_mb=gd.fit_target_mb,
        flash_attn=gd.flash_attn,
        cache_type_k=gd.cache_type_k,
        cache_type_v=gd.cache_type_v,
        batch_size=gd.batch_size,
        ubatch_size=gd.ubatch_size,
        parallel_slots=gd.parallel_slots,
        cont_batching=gd.cont_batching,
        kv_unified=gd.kv_unified,
        kv_unified_per_slot=gd.kv_unified_per_slot,
        cache_prompt=gd.cache_prompt,
        cache_ram_mb=gd.cache_ram_mb,
        slot_prompt_similarity=gd.slot_prompt_similarity,
        threads=gd.threads,
        threads_batch=gd.threads_batch,
        repack=gd.repack,
        op_offload=gd.op_offload,
        spec_type=gd.spec_type,
        reasoning=gd.reasoning,
        reasoning_effort=gd.reasoning_effort,
        reasoning_format=gd.reasoning_format,
        reasoning_budget=gd.reasoning_budget,
        temp=gd.temp,
        top_p=gd.top_p,
        top_k=gd.top_k,
        min_p=gd.min_p,
        repeat_penalty=gd.repeat_penalty,
        repeat_last_n=gd.repeat_last_n,
        presence_penalty=gd.presence_penalty,
        frequency_penalty=gd.frequency_penalty,
    )

    spilled: Optional[bool] = None
    size_gb = size_bytes / (1024**3)

    # Smart defaults based on size for 16GB VRAM RTX 5070 Ti (only if global ngl is auto)
    if gd.ngl == "auto":
        if size_gb >= 11.0:
            cfg.parallel_slots = min(cfg.parallel_slots, 1)
            cfg.ngl = "auto"
            cfg.fit = "on"
        elif size_gb <= 5.0:
            cfg.ngl = "999"
            cfg.ubatch_size = max(cfg.ubatch_size, 2048)
        else:
            cfg.ngl = "999"

    if hermes_preset:
        if "ctx-size" in hermes_preset:
            try:
                cfg.ctx_size = int(hermes_preset["ctx-size"])
            except ValueError:
                pass
        if "batch-size" in hermes_preset:
            try:
                cfg.batch_size = int(hermes_preset["batch-size"])
            except ValueError:
                pass
        if "ubatch-size" in hermes_preset:
            try:
                cfg.ubatch_size = int(hermes_preset["ubatch-size"])
            except ValueError:
                pass
        if "cache-type-k" in hermes_preset:
            cfg.cache_type_k = hermes_preset["cache-type-k"]  # type: ignore[assignment]
        if "cache-type-v" in hermes_preset:
            cfg.cache_type_v = hermes_preset["cache-type-v"]  # type: ignore[assignment]
        if "flash-attn" in hermes_preset and hermes_preset["flash-attn"] in ("on", "off", "auto"):
            cfg.flash_attn = hermes_preset["flash-attn"]  # type: ignore[assignment]
        if "temp" in hermes_preset:
            try:
                cfg.temp = float(hermes_preset["temp"])
            except ValueError:
                pass
        if "top-p" in hermes_preset:
            try:
                cfg.top_p = float(hermes_preset["top-p"])
            except ValueError:
                pass
        if "top-k" in hermes_preset:
            try:
                cfg.top_k = int(hermes_preset["top-k"])
            except ValueError:
                pass
        decision = hermes_preset.get("_decision") or {}
        if isinstance(decision, dict) and "spilled" in decision:
            spilled = bool(decision["spilled"])
            if spilled:
                cfg.ngl = "auto"
                cfg.fit = "on"
                cfg.parallel_slots = 1

    # Cap context length to model's native max if known & smaller
    if meta.context_length and cfg.ctx_size > meta.context_length:
        cfg.ctx_size = meta.context_length

    return cfg, spilled


class ModelRegistry:
    """Scans local ./models, Hermes models, and ./models/loras with Basalt-style unified engine_config.json."""

    def __init__(self) -> None:
        self.models: dict[str, ModelEntry] = {}
        self.loras: dict[str, LoraEntry] = {}
        self.global_defaults: GlobalEngineDefaults = env_global_defaults()
        self._overrides: dict[str, dict[str, Any]] = {}
        self._store_content: bytes | None = None
        self._hermes_presets: dict[str, dict[str, Any]] = {}
        self._meta_cache: dict[tuple[str, float, int], GGUFMetadata] = {}
        self._load_store()
        self.scan()

    def _load_store(self) -> None:
        """Load unified engine_config.json (auto-migrating legacy models_config.json on first run)."""
        if ENGINE_CONFIG_PATH.is_file():
            try:
                content = ENGINE_CONFIG_PATH.read_bytes()
                raw = json.loads(content)
                if not isinstance(raw, dict) or raw.get("version", 2) != 2:
                    raise ValueError("Unsupported settings document")
                defaults = raw.get("engine", {})
                models = raw.get("models", {})
                if not isinstance(defaults, dict) or not isinstance(models, dict):
                    raise ValueError("The engine and models sections must be objects")
                self.global_defaults = GlobalEngineDefaults.model_validate({**self.global_defaults.model_dump(), **defaults})
                self._overrides = models
                self._store_content = content
            except (OSError, ValueError) as exc:
                logging.getLogger(__name__).warning("Could not load %s: %s", ENGINE_CONFIG_PATH, exc)
            # Never replace a damaged or unreadable file with stale legacy settings.
            return

        # Migrate legacy models_config.json transparently
        if LEGACY_CONFIG_STORE_PATH.is_file():
            try:
                raw = json.loads(LEGACY_CONFIG_STORE_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._save_store(self.global_defaults, raw)
            except (OSError, json.JSONDecodeError):
                self._overrides = {}

    def _save_store(self, defaults: GlobalEngineDefaults, overrides: dict[str, dict[str, Any]]) -> None:
        """Publish settings in memory only after replacing the complete file on disk."""
        directory = ENGINE_CONFIG_PATH.parent
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "engine": defaults.model_dump(),
            "models": overrides,
        }
        content = (json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        tmp = tempfile.NamedTemporaryFile(dir=directory, prefix=".engine_config-", delete=False)
        temp_path = Path(tmp.name)
        try:
            with tmp:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            current = ENGINE_CONFIG_PATH.read_bytes() if ENGINE_CONFIG_PATH.exists() else None
            if current != self._store_content:
                raise ConfigConflictError("engine_config.json 파일을 확인한 후 서버를 다시 시작하세요. 파일이 변경되었거나 읽을 수 없습니다.")
            temp_path.replace(ENGINE_CONFIG_PATH)
        finally:
            temp_path.unlink(missing_ok=True)
        self._store_content = content
        self.global_defaults = defaults
        self._overrides = overrides

    @property
    def startup_settings(self) -> GlobalEngineDefaults:
        """Explicit process options (including -NoAutoLoad) win over saved defaults."""
        keys = ("default_model", "auto_load_default_model", "check_llama_update_on_start", "auto_update_llama_cpp")
        return self.global_defaults.model_copy(update={
            key: getattr(settings, key) for key in keys if key.upper() in os.environ
        })

    def config_models(self) -> dict[str, dict[str, Any]]:
        """Show effective settings for installed models and preserve offline overrides."""
        models = {mid: m.config.model_dump() for mid, m in self.models.items()}
        for mid, cfg in self._overrides.items():
            models.setdefault(mid, cfg)
        return models

    def _get_meta(self, path: Path, stat_mtime: float, stat_size: int) -> GGUFMetadata:
        key = (str(path), stat_mtime, stat_size)
        if key not in self._meta_cache:
            self._meta_cache[key] = read_gguf_metadata(path)
        return self._meta_cache[key]

    def scan(self) -> tuple[list[ModelEntry], list[LoraEntry]]:
        self._hermes_presets = parse_hermes_presets(settings.resolved_hermes_presets_path)
        models: dict[str, ModelEntry] = {}
        loras: dict[str, LoraEntry] = {}

        scan_dirs: list[tuple[Literal["local", "hermes", "extra"], Path]] = [
            ("local", settings.resolved_models_dir),
        ]
        if settings.resolved_hermes_models_dir:
            scan_dirs.append(("hermes", settings.resolved_hermes_models_dir))
        for extra in settings.resolved_extra_model_dirs:
            scan_dirs.append(("extra", extra))

        loras_dir = settings.resolved_loras_dir.resolve()

        if loras_dir.is_dir():
            for f in sorted(loras_dir.rglob("*.gguf")):
                if not f.is_file():
                    continue
                st = f.stat()
                meta = self._get_meta(f, st.st_mtime, st.st_size)
                lid = f.stem
                loras[lid] = LoraEntry(
                    id=lid,
                    filename=f.name,
                    path=str(f.resolve()),
                    source="local",
                    size_bytes=st.st_size,
                    size_mb=round(st.st_size / (1024**2), 2),
                    architecture=meta.architecture,
                    lora_alpha=meta.lora_alpha,
                )

        for source, directory in scan_dirs:
            if not directory.is_dir():
                continue

            files: list[Path] = []
            for f in sorted(directory.rglob("*.gguf")):
                if not f.is_file():
                    continue
                resolved = f.resolve()
                if resolved.is_relative_to(loras_dir):
                    continue
                files.append(resolved)

            shard_totals: dict[str, tuple[int, int]] = {}
            for f in files:
                sp = parse_split_shard(f.name)
                if sp:
                    base, _idx, total = sp
                    prev_bytes, _ = shard_totals.get(base, (0, total))
                    shard_totals[base] = (prev_bytes + f.stat().st_size, total)

            for f in files:
                sp = parse_split_shard(f.name)
                shard_count = 1
                if sp:
                    base, idx, total = sp
                    if idx != 1:
                        continue
                    model_id = base
                    total_bytes, shard_count = shard_totals.get(base, (f.stat().st_size, total))
                else:
                    model_id = f.stem
                    total_bytes = f.stat().st_size

                st = f.stat()
                meta = self._get_meta(f, st.st_mtime, st.st_size)

                if meta.is_mmproj:
                    continue

                if meta.is_lora:
                    if model_id not in loras:
                        loras[model_id] = LoraEntry(
                            id=model_id,
                            filename=f.name,
                            path=str(f),
                            source=source,
                            size_bytes=st.st_size,
                            size_mb=round(st.st_size / (1024**2), 2),
                            architecture=meta.architecture,
                            lora_alpha=meta.lora_alpha,
                        )
                    continue

                if model_id in models:
                    continue

                preset = self._hermes_presets.get(model_id)
                cfg, spilled = build_default_config_for_model(
                    model_id, meta, total_bytes, preset, global_defaults=self.global_defaults
                )

                if model_id in self._overrides:
                    try:
                        merged = cfg.model_dump()
                        merged.update(self._overrides[model_id])
                        cfg = ModelLaunchConfig.model_validate(merged)
                    except Exception:
                        pass

                models[model_id] = ModelEntry(
                    id=model_id,
                    filename=f.name,
                    path=str(f),
                    source=source,
                    size_bytes=total_bytes,
                    size_gb=round(total_bytes / (1024**3), 2),
                    shard_count=shard_count,
                    quantization=meta.quantization,
                    architecture=meta.architecture,
                    general_name=meta.general_name,
                    native_context=meta.context_length,
                    block_count=meta.block_count,
                    expert_count=meta.expert_count,
                    expert_used_count=meta.expert_used_count,
                    is_drafter=meta.is_drafter,
                    hermes_spilled=spilled,
                    hermes_preset=preset is not None,
                    config=cfg,
                )

        self.models = models
        self.loras = loras
        return list(self.models.values()), list(self.loras.values())

    def list_models(self) -> list[ModelEntry]:
        return list(self.models.values())

    def list_loras(self) -> list[LoraEntry]:
        return list(self.loras.values())

    def get_model(self, model_id: str) -> Optional[ModelEntry]:
        if model_id in self.models:
            return self.models[model_id]
        needle = model_id.strip().lower()
        if needle.endswith(".gguf"):
            needle = needle[:-5]
        for mid, entry in self.models.items():
            alias = (entry.config.alias or "").strip().lower()
            if mid.lower() == needle or (alias and alias == needle) or entry.filename.lower() == needle:
                return entry
        return None

    def get_lora(self, lora_id: str) -> Optional[LoraEntry]:
        if lora_id in self.loras:
            return self.loras[lora_id]
        needle = lora_id.strip().lower()
        if needle.endswith(".gguf"):
            needle = needle[:-5]
        for lid, entry in self.loras.items():
            if lid.lower() == needle or entry.filename.lower() == needle:
                return entry
        return None

    def update_global_defaults(
        self,
        new_defaults: GlobalEngineDefaults,
        *,
        apply_to_all_models: bool = False,
    ) -> GlobalEngineDefaults:
        overrides = self._overrides.copy()
        if apply_to_all_models:
            # Propagate core engine knobs to existing model overrides while preserving per-model alias/loras
            shared_keys = (
                "ctx_size",
                "cache_type_k",
                "cache_type_v",
                "flash_attn",
                "gpu",
                "main_gpu",
                "tensor_split",
                "ngl",
                "fit",
                "fit_target_mb",
                "parallel_slots",
                "kv_unified",
                "kv_unified_per_slot",
                "cont_batching",
                "cache_prompt",
                "cache_ram_mb",
                "slot_prompt_similarity",
                "batch_size",
                "ubatch_size",
                "threads",
                "threads_batch",
                "repack",
                "op_offload",
                "spec_type",
                "reasoning",
                "reasoning_effort",
                "reasoning_format",
                "reasoning_budget",
            )
            gd_dict = new_defaults.model_dump()
            for mid, entry in self.models.items():
                cur = entry.config.model_dump()
                for k in shared_keys:
                    if k in gd_dict:
                        cur[k] = gd_dict[k]
                if entry.native_context and cur["ctx_size"] > entry.native_context:
                    cur["ctx_size"] = entry.native_context
                overrides[mid] = cur
        self._save_store(new_defaults, overrides)
        self.scan()
        return self.global_defaults

    def update_model_config(self, model_id: str, new_config: ModelLaunchConfig) -> ModelEntry:
        entry = self.get_model(model_id)
        if not entry:
            raise KeyError(f"Model not found: {model_id}")
        self._save_store(self.global_defaults, {**self._overrides, entry.id: new_config.model_dump()})
        entry.config = new_config
        return entry

    def reset_model_config(self, model_id: str) -> ModelEntry:
        entry = self.get_model(model_id)
        if not entry:
            raise KeyError(f"Model not found: {model_id}")
        overrides = self._overrides.copy()
        overrides.pop(entry.id, None)
        self._save_store(self.global_defaults, overrides)
        self.scan()
        return self.models[entry.id]

    def replace_all_from_document(
        self,
        new_defaults: GlobalEngineDefaults,
        new_model_overrides: dict[str, dict[str, Any]],
    ) -> None:
        # The editor displays inherited values too. A round trip must not pin
        # those values as overrides when only global settings have changed.
        overrides = {}
        for mid, cfg in new_model_overrides.items():
            if mid in self.models and cfg == self.models[mid].config.model_dump():
                if mid in self._overrides:
                    overrides[mid] = self._overrides[mid]
            else:
                overrides[mid] = cfg
        self._save_store(new_defaults, overrides)
        self.scan()

    def resolve_initial_model_id(self) -> Optional[str]:
        preferred = self.startup_settings.default_model.strip()
        if preferred:
            found = self.get_model(preferred)
            if found:
                return found.id
        for entry in self.models.values():
            if not entry.is_drafter:
                return entry.id
        return next(iter(self.models.keys()), None)

    def relative_or_abs_path(self, raw_path: str) -> str:
        """Return workspace-relative path when inside ROOT_DIR (avoids Windows ':' issues)."""
        try:
            p = Path(raw_path).resolve()
            if p.is_relative_to(ROOT_DIR):
                return ".\\" + str(p.relative_to(ROOT_DIR))
            return str(p)
        except Exception:
            return raw_path


registry = ModelRegistry()
