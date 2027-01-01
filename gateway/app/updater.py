from __future__ import annotations

import asyncio
import os
import re
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import aiofiles
import httpx

from .config import ROOT_DIR, detect_llama_server_binary, settings
from .registry import registry
from .telemetry import telemetry

_RE_BUILD = re.compile(r"\bbuild\s+(\d+)\b", re.IGNORECASE)
_RE_TAG_BUILD = re.compile(r"^b(\d+)$", re.IGNORECASE)
_RE_COMMIT = re.compile(r"\bcommit\s+([0-9a-f]{6,40})\b", re.IGNORECASE)
_RE_CUDA_VER = re.compile(r"cuda-(\d+)\.(\d+)", re.IGNORECASE)


@dataclass
class ReleaseAsset:
    name: str
    size_bytes: int
    size_mb: float
    download_url: str
    cuda_version: str = ""


@dataclass
class UpdaterState:
    status: str = "idle"  # idle | checking | up_to_date | update_available | updating | updated | missing_binary | error
    repo: str = "ggml-org/llama.cpp"
    binary_path: str = ""
    local_version: str = ""
    local_build: Optional[int] = None
    local_commit: str = ""
    local_cuda_major: Optional[int] = None
    latest_tag: str = ""
    latest_build: Optional[int] = None
    latest_stable_tag: str = ""
    published_at: str = ""
    release_url: str = ""
    release_notes: str = ""
    update_available: bool = False
    checked_at: Optional[str] = None
    main_asset: Optional[dict[str, Any]] = None
    cudart_asset: Optional[dict[str, Any]] = None
    needs_cudart: bool = False
    install_stage: str = ""
    install_progress_pct: float = 0.0
    install_speed_mbps: float = 0.0
    error: str = ""


def _parse_version_text(text: str, binary_path: Optional[Path] = None) -> tuple[str, Optional[int], str]:
    version_line = ""
    build_num: Optional[int] = None
    commit = ""

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.lower().startswith("version:"):
            version_line = s
            m_b = _RE_BUILD.search(s)
            if m_b:
                build_num = int(m_b.group(1))
            m_c = _RE_COMMIT.search(s)
            if m_c:
                commit = m_c.group(1)
            break

    if build_num is None:
        m_b = _RE_BUILD.search(text)
        if m_b:
            build_num = int(m_b.group(1))

    if build_num is None and binary_path is not None:
        # Check parent folder name e.g. llamacpp-cuda-12969-win32-x64 or llama-b13876
        m_dir = re.search(r"(?:cuda-|llama-b|b)(\d{4,6})", binary_path.parent.name, re.IGNORECASE)
        if m_dir:
            build_num = int(m_dir.group(1))

    return version_line, build_num, commit


def _detect_local_cuda_major(binary_path: Optional[Path]) -> Optional[int]:
    """Detect whether host/binary uses CUDA 13 or CUDA 12."""
    if binary_path and binary_path.parent.is_dir():
        for dll in binary_path.parent.glob("cublas64_*.dll"):
            m = re.search(r"cublas64_(\d+)", dll.name, re.IGNORECASE)
            if m:
                return int(m.group(1))
        for dll in binary_path.parent.glob("cudart64_*.dll"):
            m = re.search(r"cudart64_(\d+)", dll.name, re.IGNORECASE)
            if m:
                return int(m.group(1))
    # Check CUDA_PATH environment variable
    cuda_path = os.environ.get("CUDA_PATH", "")
    m_env = re.search(r"v(\d+)\.", cuda_path)
    if m_env:
        return int(m_env.group(1))
    return 13


def select_best_windows_assets(
    assets: list[dict[str, Any]],
    preferred_cuda_major: Optional[int] = 13,
) -> tuple[Optional[ReleaseAsset], Optional[ReleaseAsset]]:
    """Pick the optimal Windows x64 CUDA binary ZIP and matching cudart ZIP from a GitHub release."""
    cuda_mains: list[tuple[tuple[int, int, int], ReleaseAsset]] = []
    fallback_mains: list[tuple[int, ReleaseAsset]] = []
    cudarts: dict[str, ReleaseAsset] = {}

    for a in assets:
        name = str(a.get("name") or "")
        low = name.lower()
        url = str(a.get("browser_download_url") or "")
        size = int(a.get("size") or 0)
        if not low.endswith(".zip") or "win" not in low or "x64" not in low:
            continue

        if low.startswith("cudart-llama") and "cuda-" in low:
            m = _RE_CUDA_VER.search(low)
            if m:
                ver = f"{m.group(1)}.{m.group(2)}"
                cudarts[ver] = ReleaseAsset(
                    name=name,
                    size_bytes=size,
                    size_mb=round(size / (1024 * 1024), 1),
                    download_url=url,
                    cuda_version=ver,
                )
            continue

        if not low.startswith("llama-"):
            continue

        if "cuda-" in low:
            m = _RE_CUDA_VER.search(low)
            if m:
                maj, minor = int(m.group(1)), int(m.group(2))
                ver = f"{maj}.{minor}"
                # Prefer exact matching CUDA major (e.g., CUDA 13.x on RTX 5070 Ti), then highest version
                pref_score = 1 if (preferred_cuda_major is not None and maj == preferred_cuda_major) else 0
                cuda_mains.append(
                    (
                        (pref_score, maj, minor),
                        ReleaseAsset(
                            name=name,
                            size_bytes=size,
                            size_mb=round(size / (1024 * 1024), 1),
                            download_url=url,
                            cuda_version=ver,
                        ),
                    )
                )
        elif "vulkan" in low:
            fallback_mains.append(
                (2, ReleaseAsset(name=name, size_bytes=size, size_mb=round(size / (1024 * 1024), 1), download_url=url))
            )
        elif "cpu" in low:
            fallback_mains.append(
                (1, ReleaseAsset(name=name, size_bytes=size, size_mb=round(size / (1024 * 1024), 1), download_url=url))
            )

    if cuda_mains:
        cuda_mains.sort(key=lambda x: x[0], reverse=True)
        chosen_main = cuda_mains[0][1]
        chosen_cudart = cudarts.get(chosen_main.cuda_version)
        return chosen_main, chosen_cudart

    if fallback_mains:
        fallback_mains.sort(key=lambda x: x[0], reverse=True)
        return fallback_mains[0][1], None

    return None, None


def _needs_cudart_install(install_dir: Path, cuda_version: str) -> bool:
    if not cuda_version:
        return False
    marker = install_dir / ".cudart_version"
    major = cuda_version.split(".")[0]
    has_cublas = any(install_dir.glob(f"cublas64_{major}*.dll")) if install_dir.is_dir() else False
    if marker.is_file():
        try:
            if marker.read_text(encoding="utf-8").strip() == cuda_version and has_cublas:
                return False
        except OSError:
            pass
    return not has_cublas


class LlamaCppUpdater:
    """Automatic startup version checker and safe 1-click installer for ggml-org/llama.cpp."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self.state = UpdaterState(repo=settings.llama_github_repo)

    def get_state(self) -> dict[str, Any]:
        startup = registry.startup_settings
        return {
            **asdict(self.state),
            "auto_check_on_start": startup.check_llama_update_on_start,
            "auto_install_on_start": startup.check_llama_update_on_start and startup.auto_update_llama_cpp,
        }

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": "LocalLLMEngine/1.0",
            "Accept": "application/vnd.github+json",
        }
        tok = (settings.github_token or os.environ.get("GITHUB_TOKEN") or "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    async def _broadcast(self) -> None:
        await telemetry.broadcast({"type": "update_status", "updater": self.get_state()})

    async def detect_local_version(self) -> None:
        binary = detect_llama_server_binary(settings.llama_bin)
        self.state.binary_path = str(binary) if binary else ""
        self.state.local_cuda_major = _detect_local_cuda_major(binary)

        if not binary or not binary.is_file():
            self.state.local_version = ""
            self.state.local_build = None
            self.state.local_commit = ""
            return

        try:
            env = os.environ.copy()
            env["PATH"] = str(binary.parent) + os.pathsep + env.get("PATH", "")
            proc = await asyncio.create_subprocess_exec(
                str(binary),
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=8.0)
            combined = (stdout or b"").decode("utf-8", errors="replace") + "\n" + (stderr or b"").decode("utf-8", errors="replace")
            ver_line, build_num, commit = _parse_version_text(combined, binary)
            self.state.local_version = ver_line or f"b{build_num}" if build_num else "unknown"
            self.state.local_build = build_num
            self.state.local_commit = commit
        except Exception as exc:
            telemetry.add_log("updater", f"Failed to probe local llama-server --version: {exc}", level="warn")

    async def check_for_update(self, *, trigger: str = "manual") -> dict[str, Any]:
        async with self._lock:
            self.state.status = "checking"
            self.state.error = ""
            self.state.repo = settings.llama_github_repo
            await self._broadcast()

            await self.detect_local_version()
            telemetry.add_log(
                "updater",
                f"Checking {self.state.repo} for llama.cpp updates (trigger={trigger}, local={f'b{self.state.local_build}' if self.state.local_build else 'none'}, cuda={self.state.local_cuda_major})...",
                level="info",
            )

            try:
                url = f"https://api.github.com/repos/{self.state.repo}/releases"
                async with httpx.AsyncClient(headers=self._headers(), timeout=httpx.Timeout(15.0)) as client:
                    resp = await client.get(url, params={"per_page": 12})
                    if resp.status_code != 200:
                        raise RuntimeError(f"GitHub API HTTP {resp.status_code}: {resp.text[:220]}")
                    releases = resp.json()

                if not isinstance(releases, list) or not releases:
                    raise RuntimeError("No releases returned by GitHub API")

                chosen_release: Optional[dict[str, Any]] = None
                chosen_main: Optional[ReleaseAsset] = None
                chosen_cudart: Optional[ReleaseAsset] = None
                latest_stable = ""

                for rel in releases:
                    tag = str(rel.get("tag_name") or "")
                    if not rel.get("prerelease") and not latest_stable and tag:
                        latest_stable = tag
                    assets = rel.get("assets") or []
                    main_a, cudart_a = select_best_windows_assets(assets, self.state.local_cuda_major)
                    if main_a is not None:
                        chosen_release = rel
                        chosen_main = main_a
                        chosen_cudart = cudart_a
                        break

                if not chosen_release or not chosen_main:
                    raise RuntimeError("No matching Windows x64 binary release found in latest GitHub releases")

                tag_name = str(chosen_release.get("tag_name") or "")
                m_tag = _RE_TAG_BUILD.match(tag_name)
                if m_tag:
                    latest_build = int(m_tag.group(1))
                else:
                    m_asset_b = re.search(r"llama-b(\d+)-", chosen_main.name, re.IGNORECASE)
                    latest_build = int(m_asset_b.group(1)) if m_asset_b else None

                install_dir = ROOT_DIR / "bin" / "llama-cpp"
                needs_cudart = bool(chosen_cudart) and _needs_cudart_install(install_dir, chosen_main.cuda_version)

                self.state.latest_tag = tag_name
                self.state.latest_build = latest_build
                self.state.latest_stable_tag = latest_stable
                self.state.published_at = str(chosen_release.get("published_at") or "")
                self.state.release_url = str(chosen_release.get("html_url") or "")
                raw_body = str(chosen_release.get("body") or "").strip()
                self.state.release_notes = raw_body[:1500]
                self.state.main_asset = asdict(chosen_main)
                self.state.cudart_asset = asdict(chosen_cudart) if chosen_cudart else None
                self.state.needs_cudart = needs_cudart
                self.state.checked_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")

                if not self.state.binary_path:
                    self.state.update_available = True
                    self.state.status = "missing_binary"
                    telemetry.add_log(
                        "updater",
                        f"Local llama-server binary missing. Ready to install {tag_name} ({chosen_main.name}).",
                        level="warn",
                    )
                elif latest_build is not None and self.state.local_build is not None:
                    if latest_build > self.state.local_build:
                        self.state.update_available = True
                        self.state.status = "update_available"
                        delta = latest_build - self.state.local_build
                        telemetry.add_log(
                            "updater",
                            f"llama.cpp update available: local b{self.state.local_build} -> latest {tag_name} (+{delta} builds) | asset: {chosen_main.name} ({chosen_main.size_mb} MB)",
                            level="warn",
                        )
                    else:
                        self.state.update_available = False
                        self.state.status = "up_to_date"
                        telemetry.add_log(
                            "updater",
                            f"llama.cpp is up to date (local b{self.state.local_build}, latest {tag_name}).",
                            level="info",
                        )
                else:
                    self.state.update_available = False
                    self.state.status = "up_to_date"
                    telemetry.add_log("updater", f"llama.cpp latest binary release: {tag_name} ({chosen_main.name})", level="info")

            except Exception as exc:
                self.state.status = "error"
                self.state.error = str(exc)
                self.state.checked_at = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
                telemetry.add_log("updater", f"llama.cpp update check failed: {exc}", level="warn")

            await self._broadcast()
            return self.get_state()

    async def _download_asset(self, client: httpx.AsyncClient, url: str, dest: Path, stage: str) -> None:
        self.state.install_stage = stage
        self.state.install_progress_pct = 0.0
        self.state.install_speed_mbps = 0.0
        await self._broadcast()

        last_emit = 0.0
        win_t = time.perf_counter()
        win_bytes = 0
        done = 0

        async with client.stream("GET", url) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Download failed ({resp.status_code}) for {url}")
            total = int(resp.headers.get("content-length") or 0)
            async with aiofiles.open(dest, "wb") as out:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    await out.write(chunk)
                    n = len(chunk)
                    done += n
                    win_bytes += n
                    now = time.perf_counter()
                    dt = now - win_t
                    if dt >= 0.35:
                        self.state.install_speed_mbps = round((win_bytes / dt) / (1024 * 1024), 2)
                        win_t = now
                        win_bytes = 0
                    if total > 0:
                        self.state.install_progress_pct = round(min(100.0, (done / total) * 100.0), 1)
                    if (now - last_emit) >= 0.35:
                        last_emit = now
                        await self._broadcast()

        self.state.install_progress_pct = 100.0
        self.state.install_speed_mbps = 0.0
        await self._broadcast()

    async def install_update(self, engine_ref: Any) -> dict[str, Any]:
        """Download latest llama.cpp Windows CUDA binary into ./bin/llama-cpp and reload active model."""
        if not self.state.main_asset:
            await self.check_for_update(trigger="pre-install")
        if not self.state.main_asset:
            raise RuntimeError("No downloadable Windows llama.cpp release asset available.")

        async with self._lock:
            main_a = self.state.main_asset
            cudart_a = self.state.cudart_asset
            install_dir = ROOT_DIR / "bin" / "llama-cpp"
            staging_dir = ROOT_DIR / "bin" / "_update_staging"
            unpacked_dir = staging_dir / "unpacked"

            self.state.status = "updating"
            self.state.error = ""
            self.state.install_stage = "preparing"
            self.state.install_progress_pct = 0.0
            await self._broadcast()

            prev_model_id = engine_ref.current_model_id if engine_ref.status == "ready" else None
            try:
                if staging_dir.exists():
                    shutil.rmtree(staging_dir, ignore_errors=True)
                unpacked_dir.mkdir(parents=True, exist_ok=True)

                main_zip = staging_dir / main_a["name"]
                need_cudart = bool(cudart_a) and _needs_cudart_install(install_dir, main_a.get("cuda_version", ""))

                telemetry.add_log(
                    "updater",
                    f"Downloading llama.cpp {self.state.latest_tag}: {main_a['name']} ({main_a['size_mb']} MB)"
                    + (f" + {cudart_a['name']} ({cudart_a['size_mb']} MB)" if need_cudart and cudart_a else ""),
                    level="info",
                )

                async with httpx.AsyncClient(
                    headers={"User-Agent": "LocalLLMEngine/1.0"},
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=20.0, read=120.0, write=30.0, pool=20.0),
                ) as client:
                    await self._download_asset(client, main_a["download_url"], main_zip, "downloading_main")
                    cudart_zip: Optional[Path] = None
                    if need_cudart and cudart_a:
                        cudart_zip = staging_dir / cudart_a["name"]
                        await self._download_asset(client, cudart_a["download_url"], cudart_zip, "downloading_cudart")

                self.state.install_stage = "extracting"
                await self._broadcast()

                def _extract() -> None:
                    with zipfile.ZipFile(main_zip, "r") as zf:
                        zf.extractall(unpacked_dir)
                    if cudart_zip and cudart_zip.is_file():
                        with zipfile.ZipFile(cudart_zip, "r") as zf:
                            zf.extractall(unpacked_dir)
                    # If zip extracted into a single nested folder, flatten it
                    entries = list(unpacked_dir.iterdir())
                    if len(entries) == 1 and entries[0].is_dir() and (entries[0] / "llama-server.exe").is_file():
                        nested = entries[0]
                        for item in list(nested.iterdir()):
                            shutil.move(str(item), str(unpacked_dir / item.name))
                        nested.rmdir()

                await asyncio.to_thread(_extract)

                new_exe = unpacked_dir / "llama-server.exe"
                if not new_exe.is_file():
                    # Search recursively as safety net
                    found = list(unpacked_dir.rglob("llama-server.exe"))
                    if not found:
                        raise RuntimeError("Extracted archive does not contain llama-server.exe")
                    exe_dir = found[0].parent
                    if exe_dir != unpacked_dir:
                        for item in list(exe_dir.iterdir()):
                            target_p = unpacked_dir / item.name
                            if not target_p.exists():
                                shutil.move(str(item), str(target_p))

                # Preserve existing CUDA runtime DLLs if we skipped redownloading cudart
                if not need_cudart and install_dir.is_dir():
                    for dll in install_dir.glob("*.dll"):
                        if dll.name.lower().startswith(("cublas", "cudart")) and not (unpacked_dir / dll.name).exists():
                            shutil.copy2(dll, unpacked_dir / dll.name)

                if main_a.get("cuda_version"):
                    (unpacked_dir / ".cudart_version").write_text(main_a["cuda_version"], encoding="utf-8")

                # Stop running llama-server cleanly before swapping ./bin/llama-cpp
                self.state.install_stage = "swapping"
                await self._broadcast()
                await engine_ref.unload_model()
                await asyncio.sleep(0.5)

                backup_dir = ROOT_DIR / "bin" / "llama-cpp.bak"
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)
                if install_dir.exists():
                    install_dir.rename(backup_dir)

                unpacked_dir.rename(install_dir)
                shutil.rmtree(staging_dir, ignore_errors=True)
                if backup_dir.exists():
                    shutil.rmtree(backup_dir, ignore_errors=True)

                engine_ref.binary_path = (install_dir / "llama-server.exe").resolve()
                await self.detect_local_version()

                self.state.update_available = False
                self.state.needs_cudart = False
                self.state.status = "updated"
                self.state.install_stage = "completed"
                telemetry.add_log(
                    "updater",
                    f"llama.cpp updated successfully to {self.state.latest_tag} at {install_dir / 'llama-server.exe'}!",
                    level="info",
                )
                await self._broadcast()

            except Exception as exc:
                self.state.status = "error"
                self.state.error = str(exc)
                self.state.install_stage = "failed"
                telemetry.add_log("updater", f"llama.cpp update install failed: {exc}", level="error")
                shutil.rmtree(staging_dir, ignore_errors=True)
                await self._broadcast()
                raise

        # Reload previously active model outside updater lock
        if prev_model_id:
            self.state.install_stage = "reloading_model"
            await self._broadcast()
            await engine_ref.load_model(prev_model_id, force_reload=True)
            self.state.install_stage = "completed"
            await self._broadcast()

        return self.get_state()


updater = LlamaCppUpdater()
