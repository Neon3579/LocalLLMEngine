from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from pydantic import ValidationError

from .registry import (
    ENGINE_CONFIG_PATH,
    GlobalEngineDefaults,
    ModelLaunchConfig,
    registry,
)

# Shorthand key aliases so users can type Basalt-style keys (ctx, kv, gpu_slot, max-context, etc.)
_ENGINE_KEY_ALIASES: dict[str, str] = {
    "ctx": "ctx_size",
    "max-context": "ctx_size",
    "max_context": "ctx_size",
    "gpu_slot": "parallel_slots",
    "gpu_slots": "parallel_slots",
    "gpu-slot": "parallel_slots",
    "gpu-slots": "parallel_slots",
    "slots": "parallel_slots",
    "max-running": "parallel_slots",
    "vram-reserve-mib": "fit_target_mb",
    "vram_reserve_mib": "fit_target_mb",
    "ram-cache-mib": "cache_ram_mb",
    "temperature": "temp",
    "top-p": "top_p",
    "top-k": "top_k",
    "min-p": "min_p",
    "repetition-penalty": "repeat_penalty",
    "repeat-penalty": "repeat_penalty",
    "presence-penalty": "presence_penalty",
    "frequency-penalty": "frequency_penalty",
}

_MODEL_KEY_ALIASES: dict[str, str] = {
    **_ENGINE_KEY_ALIASES,
    "kv-per-slot": "kv_unified_per_slot",
    "gpu_layers": "ngl",
    "n_gpu_layers": "ngl",
}


def strip_json_comments(text: str) -> str:
    """Strip // and /* */ comments while preserving string literals and line count."""
    out: list[str] = []
    i = 0
    n = len(text)
    in_str = False
    esc = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "/" and i + 1 < n and text[i + 1] == "/":
                while i < n and text[i] != "\n":
                    i += 1
            elif ch == "/" and i + 1 < n and text[i + 1] == "*":
                end = text.find("*/", i + 2)
                if end == -1:
                    raise json.JSONDecodeError("Unterminated block comment", text, i)
                out.append(" " + "\n" * text.count("\n", i, end))
                i = end + 2
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def _normalize_dict_aliases(obj: dict[str, Any], aliases: dict[str, str]) -> dict[str, Any]:
    kv_shorthand = {"fp8": "f8_e4m3", "fp16": "f16", "fp32": "f32"}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        if k == "kv" and isinstance(v, str):
            val = kv_shorthand.get(v.strip().lower(), v.strip().lower())
            out.setdefault("cache_type_k", val)
            out.setdefault("cache_type_v", val)
            continue
        target = aliases.get(k, k)
        if target in ("cache_type_k", "cache_type_v") and isinstance(v, str):
            v = kv_shorthand.get(v.strip().lower(), v.strip().lower())
        out[target] = v
    return out


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _key_lines(text: str, document: dict[str, Any]) -> dict[tuple, int]:
    # Walk the parsed tree in source order. Match whole strings to skip quoted
    # key-like text inside values, including escaped quotes in Windows paths.
    keys = (m for m in re.finditer(r'"(?:\\.|[^"\\])*"(\s*:)?', text) if m[1])
    lines = {}
    offset, line = 0, 1

    def visit(obj: Any, path: tuple) -> None:
        nonlocal offset, line
        if isinstance(obj, dict):
            for key, value in obj.items():
                start = next(keys).start()
                line += text.count("\n", offset, start)
                offset = start
                lines[(*path, key)] = line
                visit(value, (*path, key))
        elif isinstance(obj, list):
            for index, value in enumerate(obj):
                visit(value, (*path, index))

    visit(document, ())
    return lines


def build_config_document() -> dict[str, Any]:
    """Build the canonical Basalt-style unified config JSON document."""
    return {
        "version": 2,
        "engine": registry.global_defaults.model_dump(),
        "models": registry.config_models(),
    }


def serialize_config_document() -> tuple[str, str]:
    doc = build_config_document()
    text = json.dumps(doc, indent=2, ensure_ascii=False) + "\n"
    rev = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    return text, rev


def validate_config_text(text: str) -> dict[str, Any]:
    """Validate JSONC, retaining the source line for each model and shorthand."""
    problems: list[dict[str, Any]] = []
    try:
        cleaned = strip_json_comments(text)
        raw = json.loads(cleaned, object_pairs_hook=_unique_object)
        if not isinstance(raw, dict):
            raise ValueError("Root JSON value must be an object {...}")
        lines = _key_lines(cleaned, raw)
    except (ValueError, RecursionError) as exc:
        return {
            "ok": False,
            "problems": [{"line": getattr(exc, "lineno", 1), "field": "", "message": f"JSON syntax error: {exc}"}],
        }

    def problem(path: tuple, message: str) -> None:
        field = ".".join(map(str, path))
        while path and path not in lines:
            path = path[:-1]
        problems.append({"line": lines.get(path, 1), "field": field, "message": f"{field}: {message}"})

    def validate_section(path: tuple, values: dict, aliases: dict, base: GlobalEngineDefaults | ModelLaunchConfig):
        schema = type(base)
        normalized = _normalize_dict_aliases(values, aliases)
        sources = {aliases.get(k, k): k for k in values}
        if "kv" in values:
            for k in ("cache_type_k", "cache_type_v"):
                sources.setdefault(k, "kv")
        for key in normalized.keys() - schema.model_fields.keys():
            problem((*path, sources[key]), "Unknown setting")
        try:
            return schema.model_validate({**base.model_dump(), **normalized})
        except ValidationError as exc:
            for error in exc.errors():
                key, *rest = error["loc"]
                problem((*path, sources.get(key, key), *rest), error["msg"])
            return base

    for key in raw.keys() - {"version", "engine", "models"}:
        problem((key,), "Unknown section")
    if raw.get("version", 2) != 2:
        problem(("version",), "Expected version 2")

    engine = registry.global_defaults
    if not isinstance(raw.get("engine", {}), dict):
        problem(("engine",), "Expected an object")
    elif "engine" in raw:
        engine = validate_section(("engine",), raw["engine"], _ENGINE_KEY_ALIASES, engine)

    # Omitting the models section is an engine-only edit. An explicit models
    # object replaces that section, including intentionally removed overrides.
    models = {}
    if "models" not in raw:
        models = registry.config_models()
    elif not isinstance(raw["models"], dict):
        problem(("models",), "Expected an object keyed by model ID")
    else:
        for mid, values in raw["models"].items():
            path = ("models", mid)
            if not isinstance(values, dict):
                problem(path, "Expected an object")
                continue
            existing = registry.models.get(mid)
            base = existing.config if existing else ModelLaunchConfig()
            checked = validate_section(path, values, _MODEL_KEY_ALIASES, base)
            # Avoid pinning unknown defaults for models currently offline.
            fields = None if existing else set(_normalize_dict_aliases(values, _MODEL_KEY_ALIASES))
            models[mid] = checked.model_dump(include=fields)

    return {"ok": not problems, "problems": problems, "engine": engine, "models": models}


def read_config_response() -> dict[str, Any]:
    text, rev = serialize_config_document()
    return {
        "file": str(ENGINE_CONFIG_PATH),
        "filename": ENGINE_CONFIG_PATH.name,
        "text": text,
        "revision": rev,
        "keys": {
            "engine": sorted(list(GlobalEngineDefaults.model_fields.keys()) + ["ctx", "kv", "gpu_slot"]),
            "model": sorted(list(ModelLaunchConfig.model_fields.keys()) + ["ctx", "kv", "gpu_slot"]),
        },
    }
