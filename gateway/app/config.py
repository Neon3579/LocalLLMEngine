from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
GATEWAY_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = GATEWAY_DIR / "data"
LOGS_DIR = ROOT_DIR / "logs"


def _resolve_path(raw: str, base: Path = ROOT_DIR) -> Optional[Path]:
    raw = (raw or "").strip()
    if not raw:
        return None
    p = Path(os.path.expandvars(os.path.expanduser(raw)))
    if not p.is_absolute():
        p = (base / p).resolve()
    return p


def detect_llama_server_binary(configured: str = "") -> Optional[Path]:
    """Locate llama-server binary: explicit env -> ./bin/llama-cpp -> Hermes CUDA build -> PATH."""
    if configured:
        p = _resolve_path(configured)
        if p and p.is_file():
            return p

    local_candidates = [
        ROOT_DIR / "bin" / "llama-cpp" / "llama-server.exe",
        ROOT_DIR / "bin" / "llama-cpp" / "llama-server",
        ROOT_DIR / "bin" / "llama-server.exe",
    ]
    for cand in local_candidates:
        if cand.is_file():
            return cand.resolve()

    # Check Hermes Agent CUDA llama.cpp installations (pick highest build number)
    local_app_data = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    hermes_tools = Path(local_app_data) / "hermes" / "tools"
    if hermes_tools.is_dir():
        matches: list[tuple[int, Path]] = []
        for entry in hermes_tools.iterdir():
            if entry.is_dir() and entry.name.lower().startswith("llamacpp"):
                exe = entry / "llama-server.exe"
                if exe.is_file():
                    m = re.search(r"(\d+)", entry.name)
                    build_num = int(m.group(1)) if m else 0
                    # Prefer CUDA builds over CPU-only builds
                    cuda_bonus = 1_000_000 if "cuda" in entry.name.lower() else 0
                    matches.append((cuda_bonus + build_num, exe.resolve()))
        if matches:
            matches.sort(key=lambda item: item[0], reverse=True)
            return matches[0][1]

    # Fallback: PATH
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        if not directory:
            continue
        for name in ("llama-server.exe", "llama-server"):
            cand = Path(directory) / name
            if cand.is_file():
                return cand.resolve()

    return None


def detect_hf_token(configured: str = "") -> str:
    if configured and configured.strip():
        return configured.strip()
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        try:
            return token_file.read_text(encoding="utf-8").strip()
        except OSError:
            pass
    return ""


def get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ROOT_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gateway_host: str = "0.0.0.0"
    gateway_port: int = 8000
    gateway_api_key: str = ""

    llama_bin: str = ""
    llama_host: str = "127.0.0.1"
    llama_port: int = 18080

    models_dir: str = ".\\models"
    loras_dir: str = ".\\models\\loras"
    hermes_models_dir: str = str(Path.home() / "AppData" / "Local" / "hermes" / "models")
    hermes_presets_path: str = str(
        Path.home() / "AppData" / "Local" / "hermes" / "runtimes" / "llamacpp" / "presets.ini"
    )
    extra_model_dirs: str = ""

    default_model: str = "Muse-Glimmer-1.5-30B-Ora-2.5bpw"
    auto_load_default_model: bool = True

    check_llama_update_on_start: bool = True
    auto_update_llama_cpp: bool = False
    llama_github_repo: str = "ggml-org/llama.cpp"
    github_token: str = ""

    default_ctx_size: int = 65536
    default_parallel_slots: int = 2
    default_batch_size: int = 2048
    default_ubatch_size: int = 1024
    default_flash_attn: str = "on"
    default_cache_type_k: str = "q8_0"
    default_cache_type_v: str = "q8_0"
    default_kv_unified: bool = True
    default_cache_ram_mb: int = 8192
    default_fit: str = "on"
    default_fit_target_mb: int = 1024
    default_threads: int = 8
    default_spec_type: str = "none"
    default_reasoning_effort: str = ""
    default_temp: float = 1.0
    default_top_p: float = 0.95
    default_top_k: int = 64

    hf_token: str = ""

    @property
    def resolved_llama_bin(self) -> Optional[Path]:
        return detect_llama_server_binary(self.llama_bin)

    @property
    def resolved_models_dir(self) -> Path:
        p = _resolve_path(self.models_dir) or (ROOT_DIR / "models")
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_loras_dir(self) -> Path:
        p = _resolve_path(self.loras_dir) or (ROOT_DIR / "models" / "loras")
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def resolved_hermes_models_dir(self) -> Optional[Path]:
        p = _resolve_path(self.hermes_models_dir)
        return p if p and p.is_dir() else None

    @property
    def resolved_hermes_presets_path(self) -> Optional[Path]:
        p = _resolve_path(self.hermes_presets_path)
        return p if p and p.is_file() else None

    @property
    def resolved_extra_model_dirs(self) -> list[Path]:
        out: list[Path] = []
        for chunk in (self.extra_model_dirs or "").split(","):
            p = _resolve_path(chunk)
            if p and p.is_dir():
                out.append(p)
        return out

    @property
    def llama_base_url(self) -> str:
        return f"http://{self.llama_host}:{self.llama_port}"

    @property
    def effective_api_key(self) -> str:
        key = (self.gateway_api_key or "").strip()
        if not key or key.lower() in {"change-me", "none", "disabled"}:
            return ""
        return key

    @property
    def effective_hf_token(self) -> str:
        return detect_hf_token(self.hf_token)


settings = Settings()
DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)
