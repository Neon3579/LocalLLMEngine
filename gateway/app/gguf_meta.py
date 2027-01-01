from __future__ import annotations

import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# GGUF value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMT: dict[int, tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

_QUANT_PATTERNS = [
    re.compile(r"(Ora-[\d.]+bpw)", re.IGNORECASE),
    re.compile(r"([\d.]+bpw)", re.IGNORECASE),
    re.compile(r"(IQ[1-4]_[A-Z0-9]+(?:_[A-Z0-9]+)?)", re.IGNORECASE),
    re.compile(r"(TQ[1-2]_[0-9]+)", re.IGNORECASE),
    re.compile(r"(Q[2-8]_[A-Z0-9_]+)", re.IGNORECASE),
    re.compile(r"(MXFP4(?:_MOE)?|NVFP4|BF16|F16|FP16|F32|FP32|INT4|INT8)", re.IGNORECASE),
]

_SPLIT_RE = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


@dataclass
class GGUFMetadata:
    gguf_version: int = 0
    tensor_count: int = 0
    architecture: str = ""
    general_name: str = ""
    general_type: str = "model"  # "model" | "adapter"
    adapter_type: str = ""       # "lora"
    lora_alpha: Optional[float] = None
    context_length: Optional[int] = None
    block_count: Optional[int] = None
    embedding_length: Optional[int] = None
    head_count: Optional[int] = None
    head_count_kv: Optional[int] = None
    expert_count: Optional[int] = None
    expert_used_count: Optional[int] = None
    quantization: str = ""
    is_lora: bool = False
    is_mmproj: bool = False
    is_drafter: bool = False


def infer_quantization_from_name(name: str) -> str:
    stem = Path(name).stem
    for pat in _QUANT_PATTERNS:
        m = pat.search(stem)
        if m:
            return m.group(1)
    if "lora" in stem.lower():
        return "LoRA"
    return "GGUF"


def parse_split_shard(filename: str) -> Optional[tuple[str, int, int]]:
    m = _SPLIT_RE.match(filename)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3))


def _read_exact(f, n: int) -> bytes:
    data = f.read(n)
    if len(data) < n:
        raise EOFError("Unexpected EOF while parsing GGUF header")
    return data


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8))
    if length > 4 * 1024 * 1024:
        raise ValueError(f"Unreasonably long GGUF string: {length}")
    raw = _read_exact(f, length)
    return raw.decode("utf-8", errors="replace")


def _skip_value(f, vtype: int) -> None:
    if vtype in _SCALAR_FMT:
        f.seek(_SCALAR_FMT[vtype][1], 1)
    elif vtype == GGUF_TYPE_STRING:
        (length,) = struct.unpack("<Q", _read_exact(f, 8))
        f.seek(length, 1)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if elem_type in _SCALAR_FMT:
            f.seek(_SCALAR_FMT[elem_type][1] * count, 1)
        elif elem_type == GGUF_TYPE_STRING:
            for _ in range(count):
                (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                f.seek(slen, 1)
        else:
            for _ in range(count):
                _skip_value(f, elem_type)
    else:
        raise ValueError(f"Unknown GGUF value type: {vtype}")


def _read_value(f, vtype: int, keep: bool) -> Any:
    if not keep:
        _skip_value(f, vtype)
        return None
    if vtype in _SCALAR_FMT:
        fmt, size = _SCALAR_FMT[vtype]
        return struct.unpack(fmt, _read_exact(f, size))[0]
    if vtype == GGUF_TYPE_STRING:
        return _read_string(f)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(f, 12))
        if count > 64:
            # Skip large arrays (e.g., vocabulary tokens)
            if elem_type in _SCALAR_FMT:
                f.seek(_SCALAR_FMT[elem_type][1] * count, 1)
            elif elem_type == GGUF_TYPE_STRING:
                for _ in range(count):
                    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
                    f.seek(slen, 1)
            else:
                for _ in range(count):
                    _skip_value(f, elem_type)
            return None
        return [_read_value(f, elem_type, True) for _ in range(count)]
    raise ValueError(f"Unknown GGUF value type: {vtype}")


_WANTED_SUFFIXES = (
    ".context_length",
    ".block_count",
    ".embedding_length",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".expert_count",
    ".expert_used_count",
)

_WANTED_EXACT = {
    "general.architecture",
    "general.name",
    "general.type",
    "adapter.type",
    "adapter.lora.alpha",
    "adapter.lora_alpha",
}


def read_gguf_metadata(path: Path) -> GGUFMetadata:
    """Read key architectural & adapter metadata from a GGUF file in <1 ms."""
    meta = GGUFMetadata(quantization=infer_quantization_from_name(path.name))
    lower_name = path.name.lower()
    if "mmproj" in lower_name:
        meta.is_mmproj = True
    if "lora" in lower_name:
        meta.is_lora = True
    if "dflash" in lower_name or "draft" in lower_name or "eagle" in lower_name:
        meta.is_drafter = True

    try:
        with path.open("rb") as f:
            magic = _read_exact(f, 4)
            if magic != b"GGUF":
                return meta
            version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(f, 20))
            meta.gguf_version = version
            meta.tensor_count = tensor_count

            kv: dict[str, Any] = {}
            max_kvs = min(kv_count, 512)
            for _ in range(max_kvs):
                key = _read_string(f)
                (vtype,) = struct.unpack("<I", _read_exact(f, 4))

                # Fast exit once we enter tokenizer section if we already have core metadata
                if key.startswith("tokenizer.") and "general.architecture" in kv:
                    break

                keep = key in _WANTED_EXACT or key.endswith(_WANTED_SUFFIXES)
                val = _read_value(f, vtype, keep=keep)
                if keep and val is not None:
                    kv[key] = val

            arch = str(kv.get("general.architecture", "") or "")
            meta.architecture = arch
            meta.general_name = str(kv.get("general.name", "") or "")
            meta.general_type = str(kv.get("general.type", "model") or "model")
            meta.adapter_type = str(kv.get("adapter.type", "") or "")
            if "adapter.lora.alpha" in kv:
                meta.lora_alpha = float(kv["adapter.lora.alpha"])
            elif "adapter.lora_alpha" in kv:
                meta.lora_alpha = float(kv["adapter.lora_alpha"])

            if meta.general_type == "adapter" or meta.adapter_type == "lora":
                meta.is_lora = True
                meta.quantization = "LoRA"

            if arch:
                def _get_int(suffix: str) -> Optional[int]:
                    v = kv.get(f"{arch}.{suffix}")
                    return int(v) if isinstance(v, (int, float)) else None

                meta.context_length = _get_int("context_length")
                meta.block_count = _get_int("block_count")
                meta.embedding_length = _get_int("embedding_length")
                meta.head_count = _get_int("attention.head_count")
                meta.head_count_kv = _get_int("attention.head_count_kv")
                meta.expert_count = _get_int("expert_count")
                meta.expert_used_count = _get_int("expert_used_count")
    except Exception:
        # Never fail discovery because of an exotic GGUF header
        pass

    return meta
