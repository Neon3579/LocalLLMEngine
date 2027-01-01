from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from .config import DATA_DIR, ROOT_DIR, settings
from .gguf_meta import GGUFMetadata, parse_split_shard, read_gguf_metadata

CONFIG_STORE_PATH = DATA_DIR / "models_config.json"


class AttachedLora(BaseModel):
    lora_id: str
    path: str
    scale: float = Field(default=1.0, ge=-4.0, le=4.0)
    enabled: bool = True


class ModelLaunchConfig(BaseModel):
    ctx_size: int = Field(default=65536, ge=512, le=2097152)
    ngl: str = "auto"  # "auto" | "all" | "999" | "0".."999"
    fit: Literal["on", "off"] = "on"
    fit_target_mb: int = Field(default=1024, ge=0, le=16384)
    flash_attn: Literal["on", "off", "auto"] = "on"
    cache_type_k: Literal["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl"] = "q8_0"
    cache_type_v: Literal["f32", "f16", "bf16", "f8_e4m3", "q8_0", "q4_0", "q4_1", "iq4_nl"] = "q8_0"
    batch_size: int = Field(default=2048, ge=64, le=16384)
    ubatch_size: int = Field(default=1024, ge=64, le=16384)
    parallel_slots: int = Field(default=2, ge=1, le=32)
    cont_batching: bool = True
    kv_unified: bool = True
    cache_prompt: bool = True
    cache_ram_mb: int = Field(default=8192, ge=-1, le=65536)
    slot_prompt_similarity: float = Field(default=0.10, ge=0.0, le=1.0)
    threads: int = Field(default=8, ge=1, le=128)
    repack: bool = True
    op_offload: bool = True
    mlock: bool = False
    no_mmap: bool = False
    cpu_moe: bool = False
    n_cpu_moe: int = Field(default=0, ge=0, le=256)
    spec_type: Literal[
        "none",
        "ngram-cache",
        "ngram-mod",
        "ngram-simple",
        "draft-dflash",
        "draft-dflash2",
        "draft-simple",
        "draft-eagle3",
        "draft-mtp",
    ] = "none"
    drafter_path: str = ""
    spec_draft_n_max: int = Field(default=4, ge=1, le=32)
    reasoning_effort: Literal["", "none", "low", "medium", "high"] = ""
    reasoning_format: Literal["auto", "deepseek", "deepseek-legacy", "none"] = "auto"
    temp: float = Field(default=1.0, ge=0.0, le=3.0)
    top_p: float = Field(default=0.95, ge=0.0, le=1.0)
    top_k: int = Field(default=64, ge=0, le=1000)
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


def build_default_config_for_model(
    model_id: str,
    meta: GGUFMetadata,
    size_bytes: int,
    hermes_preset: Optional[dict[str, Any]] = None,
) -> tuple[ModelLaunchConfig, Optional[bool]]:
    """Construct hardware-optimized launch settings from global defaults + Hermes preset."""
    cfg = ModelLaunchConfig(
        ctx_size=settings.default_ctx_size,
        fit=settings.default_fit if settings.default_fit in ("on", "off") else "on",
        fit_target_mb=settings.default_fit_target_mb,
        flash_attn=settings.default_flash_attn if settings.default_flash_attn in ("on", "off", "auto") else "on",
        cache_type_k=settings.default_cache_type_k,  # type: ignore[arg-type]
        cache_type_v=settings.default_cache_type_v,  # type: ignore[arg-type]
        batch_size=settings.default_batch_size,
        ubatch_size=settings.default_ubatch_size,
        parallel_slots=settings.default_parallel_slots,
        kv_unified=settings.default_kv_unified,
        cache_ram_mb=settings.default_cache_ram_mb,
        threads=settings.default_threads,
        spec_type=settings.default_spec_type,  # type: ignore[arg-type]
        reasoning_effort=settings.default_reasoning_effort,  # type: ignore[arg-type]
        temp=settings.default_temp,
        top_p=settings.default_top_p,
        top_k=settings.default_top_k,
    )

    spilled: Optional[bool] = None
    size_gb = size_bytes / (1024**3)

    # Smart defaults based on size for 16GB VRAM RTX 5070 Ti
    if size_gb >= 11.0:
        # Tight fit / partial offload -> single slot maximizes KV headroom & prevents OOM
        cfg.parallel_slots = 1
        cfg.ngl = "auto"
        cfg.fit = "on"
    elif size_gb <= 5.0:
        # Small model (e.g., 3B) -> full GPU offload, fast ubatch, 2-4 slots easy
        cfg.ngl = "999"
        cfg.ubatch_size = 2048
        cfg.parallel_slots = 2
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
    """Scans Hermes Agent models, local ./models, and ./models/loras with persistent overrides."""

    def __init__(self) -> None:
        self.models: dict[str, ModelEntry] = {}
        self.loras: dict[str, LoraEntry] = {}
        self._overrides: dict[str, dict[str, Any]] = {}
        self._hermes_presets: dict[str, dict[str, Any]] = {}
        self._meta_cache: dict[tuple[str, float, int], GGUFMetadata] = {}
        self._load_overrides()
        self.scan()

    def _load_overrides(self) -> None:
        if CONFIG_STORE_PATH.is_file():
            try:
                raw = json.loads(CONFIG_STORE_PATH.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._overrides = raw
            except (OSError, json.JSONDecodeError):
                self._overrides = {}

    def _save_overrides(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_STORE_PATH.write_text(
            json.dumps(self._overrides, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _get_meta(self, path: Path, stat_mtime: float, stat_size: int) -> GGUFMetadata:
        key = (str(path), stat_mtime, stat_size)
        if key not in self._meta_cache:
            self._meta_cache[key] = read_gguf_metadata(path)
        return self._meta_cache[key]

    def scan(self) -> tuple[list[ModelEntry], list[LoraEntry]]:
        self._hermes_presets = parse_hermes_presets(settings.resolved_hermes_presets_path)
        models: dict[str, ModelEntry] = {}
        loras: dict[str, LoraEntry] = {}

        # Scan order: local models first (highest priority on ID collision), then Hermes, then extra dirs
        scan_dirs: list[tuple[Literal["local", "hermes", "extra"], Path]] = [
            ("local", settings.resolved_models_dir),
        ]
        if settings.resolved_hermes_models_dir:
            scan_dirs.append(("hermes", settings.resolved_hermes_models_dir))
        for extra in settings.resolved_extra_model_dirs:
            scan_dirs.append(("extra", extra))

        loras_dir = settings.resolved_loras_dir.resolve()

        # First scan dedicated loras directory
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

        # Scan model directories
        for source, directory in scan_dirs:
            if not directory.is_dir():
                continue

            # Gather all .gguf files (excluding dedicated loras dir when scanning ./models)
            files: list[Path] = []
            for f in sorted(directory.rglob("*.gguf")):
                if not f.is_file():
                    continue
                resolved = f.resolve()
                if resolved.is_relative_to(loras_dir):
                    continue
                files.append(resolved)

            # Group split GGUF shards so we only register shard 00001 with combined size
            shard_totals: dict[str, tuple[int, int]] = {}  # base -> (total_bytes, count)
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
                        continue  # Skip non-first shards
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
                cfg, spilled = build_default_config_for_model(model_id, meta, total_bytes, preset)

                # Apply persisted user overrides if any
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
        # Flexible lookup: case-insensitive, filename, or without .gguf
        needle = model_id.strip().lower()
        if needle.endswith(".gguf"):
            needle = needle[:-5]
        for mid, entry in self.models.items():
            if mid.lower() == needle or entry.filename.lower() == needle:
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

    def update_model_config(self, model_id: str, new_config: ModelLaunchConfig) -> ModelEntry:
        entry = self.get_model(model_id)
        if not entry:
            raise KeyError(f"Model not found: {model_id}")
        entry.config = new_config
        self._overrides[entry.id] = new_config.model_dump()
        self._save_overrides()
        return entry

    def reset_model_config(self, model_id: str) -> ModelEntry:
        entry = self.get_model(model_id)
        if not entry:
            raise KeyError(f"Model not found: {model_id}")
        self._overrides.pop(entry.id, None)
        self._save_overrides()
        self.scan()
        return self.models[entry.id]

    def resolve_initial_model_id(self) -> Optional[str]:
        if settings.default_model:
            found = self.get_model(settings.default_model)
            if found:
                return found.id
        # Prefer non-drafter Hermes default or smallest ready model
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
