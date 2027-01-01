from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional
from urllib.parse import quote

import aiofiles
import httpx

from .config import settings
from .gguf_meta import infer_quantization_from_name, parse_split_shard
from .registry import registry
from .telemetry import telemetry

HF_API_BASE = "https://huggingface.co/api"
HF_WEB_BASE = "https://huggingface.co"


@dataclass
class DownloadJob:
    id: str
    repo_id: str
    filename: str
    files: list[str]
    target: Literal["model", "lora"]
    revision: str
    dest_dir: str
    status: Literal["queued", "downloading", "completed", "cancelled", "error"] = "queued"
    downloaded_bytes: int = 0
    total_bytes: int = 0
    progress_pct: float = 0.0
    speed_mbps: float = 0.0
    eta_seconds: Optional[float] = None
    current_file: str = ""
    current_file_index: int = 0
    error: str = ""
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None


class HuggingFaceHubService:
    """Async Hugging Face Hub GGUF/LoRA repository search and resumable high-speed downloader."""

    def __init__(self) -> None:
        self._runtime_token: str = ""
        self.jobs: dict[str, DownloadJob] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._sem = asyncio.Semaphore(2)

    def set_token(self, token: str) -> None:
        self._runtime_token = token.strip()

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "LocalLLMEngine/1.0"}
        tok = self._runtime_token or settings.effective_hf_token
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    def has_token(self) -> bool:
        return bool(self._runtime_token or settings.effective_hf_token)

    async def search_repos(
        self,
        query: str = "",
        filter_mode: str = "gguf",
        sort: str = "downloads",
        limit: int = 24,
    ) -> dict[str, Any]:
        q = (query or "").strip()
        params: dict[str, Any] = {
            "limit": min(max(limit, 1), 60),
            "direction": -1,
            "full": "false",
        }
        if sort in ("downloads", "likes", "lastModified", "trendingScore"):
            params["sort"] = sort
        else:
            params["sort"] = "downloads"

        if filter_mode == "gguf":
            params["filter"] = "gguf"
        elif filter_mode == "lora":
            # Combine query hint for GGUF LoRAs
            params["search"] = f"{q} lora gguf".strip() if q else "lora gguf"
        if q and filter_mode != "lora":
            params["search"] = q

        results: list[dict[str, Any]] = []
        seen: set[str] = set()

        async with httpx.AsyncClient(headers=self._headers(), timeout=httpx.Timeout(15.0)) as client:
            # If user typed an exact owner/repo slug, fetch it directly first
            if "/" in q and " " not in q:
                try:
                    direct = await client.get(f"{HF_API_BASE}/models/{quote(q, safe='/')}")
                    if direct.status_code == 200:
                        item = direct.json()
                        rid = item.get("id") or item.get("modelId")
                        if rid:
                            seen.add(rid)
                            results.append(self._format_repo(item))
                except Exception:
                    pass

            resp = await client.get(f"{HF_API_BASE}/models", params=params)
            if resp.status_code != 200:
                raise RuntimeError(f"Hugging Face API error {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            if isinstance(data, list):
                for item in data:
                    rid = item.get("id") or item.get("modelId")
                    if not rid or rid in seen:
                        continue
                    seen.add(rid)
                    results.append(self._format_repo(item))

        return {"query": q, "filter": filter_mode, "sort": sort, "count": len(results), "repos": results}

    def _format_repo(self, item: dict[str, Any]) -> dict[str, Any]:
        tags = item.get("tags") or []
        return {
            "id": item.get("id") or item.get("modelId") or "",
            "author": item.get("author") or (item.get("id", "").split("/")[0] if "/" in item.get("id", "") else ""),
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "last_modified": item.get("lastModified") or "",
            "gated": bool(item.get("gated", False)),
            "private": bool(item.get("private", False)),
            "pipeline_tag": item.get("pipeline_tag") or "",
            "tags": tags[:12],
            "has_gguf_tag": "gguf" in [t.lower() for t in tags],
        }

    async def get_repo_files(self, repo_id: str, revision: str = "main") -> dict[str, Any]:
        repo_id = repo_id.strip().strip("/")
        vram_total_gb = (telemetry.gpu.vram_total_mb / 1024.0) if telemetry.gpu.vram_total_mb > 0 else 16.0

        async with httpx.AsyncClient(headers=self._headers(), timeout=httpx.Timeout(20.0)) as client:
            r_meta, r_tree = await asyncio.gather(
                client.get(f"{HF_API_BASE}/models/{quote(repo_id, safe='/')}"),
                client.get(
                    f"{HF_API_BASE}/models/{quote(repo_id, safe='/')}/tree/{quote(revision, safe='')}",
                    params={"recursive": "true"},
                ),
            )

        if r_tree.status_code != 200:
            raise RuntimeError(f"Failed to list files for {repo_id} ({r_tree.status_code}): {r_tree.text[:250]}")

        meta_json = r_meta.json() if r_meta.status_code == 200 else {}
        tree = r_tree.json()
        if not isinstance(tree, list):
            tree = []

        # Collect .gguf files & group split shards
        raw_ggufs: list[tuple[str, int]] = []
        for entry in tree:
            if entry.get("type") != "file":
                continue
            fpath = str(entry.get("path") or "")
            if not fpath.lower().endswith(".gguf"):
                continue
            lfs = entry.get("lfs") or {}
            size = int(lfs.get("size") or entry.get("size") or 0)
            raw_ggufs.append((fpath, size))

        # Group shards by (parent_dir, base_name)
        shard_groups: dict[str, list[tuple[int, str, int]]] = {}
        singles: list[tuple[str, int]] = []
        for fpath, size in raw_ggufs:
            fname = Path(fpath).name
            sp = parse_split_shard(fname)
            if sp:
                base, idx, _total = sp
                parent = str(Path(fpath).parent).replace("\\", "/")
                key = f"{parent}/{base}" if parent != "." else base
                shard_groups.setdefault(key, []).append((idx, fpath, size))
            else:
                singles.append((fpath, size))

        existing_names = {m.filename.lower() for m in registry.list_models()} | {
            l.filename.lower() for l in registry.list_loras()
        }

        files_out: list[dict[str, Any]] = []

        def _fit_badge(size_gb: float, is_lora: bool) -> str:
            if is_lora:
                return "lora"
            if size_gb <= vram_total_gb * 0.72:
                return "fits_vram"
            if size_gb <= vram_total_gb * 0.96:
                return "tight_fit"
            return "cpu_spill"

        for fpath, size in singles:
            fname = Path(fpath).name
            lower = fname.lower()
            is_lora = "lora" in lower or "adapter" in lower
            is_mmproj = "mmproj" in lower
            size_gb = round(size / (1024**3), 2)
            files_out.append(
                {
                    "filename": fpath,
                    "display_name": fname,
                    "files": [fpath],
                    "shard_count": 1,
                    "size_bytes": size,
                    "size_gb": size_gb,
                    "size_mb": round(size / (1024**2), 1),
                    "quantization": infer_quantization_from_name(fname),
                    "is_lora": is_lora,
                    "is_mmproj": is_mmproj,
                    "recommended_target": "lora" if is_lora else "model",
                    "vram_fit": _fit_badge(size_gb, is_lora),
                    "already_local": fname.lower() in existing_names,
                }
            )

        for key, shards in shard_groups.items():
            shards.sort(key=lambda x: x[0])
            total_size = sum(s[2] for s in shards)
            first_path = shards[0][1]
            first_name = Path(first_path).name
            size_gb = round(total_size / (1024**3), 2)
            files_out.append(
                {
                    "filename": first_path,
                    "display_name": f"{Path(key).name}.gguf ({len(shards)} shards)",
                    "files": [s[1] for s in shards],
                    "shard_count": len(shards),
                    "size_bytes": total_size,
                    "size_gb": size_gb,
                    "size_mb": round(total_size / (1024**2), 1),
                    "quantization": infer_quantization_from_name(first_name),
                    "is_lora": False,
                    "is_mmproj": False,
                    "recommended_target": "model",
                    "vram_fit": _fit_badge(size_gb, False),
                    "already_local": first_name.lower() in existing_names,
                }
            )

        files_out.sort(key=lambda x: (x["is_mmproj"], x["is_lora"], x["size_bytes"]))

        return {
            "repo": self._format_repo(meta_json) if meta_json else {"id": repo_id},
            "revision": revision,
            "vram_total_gb": round(vram_total_gb, 1),
            "files": files_out,
        }

    def list_downloads(self) -> list[dict[str, Any]]:
        items = sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [asdict(j) for j in items]

    async def start_download(
        self,
        *,
        repo_id: str,
        filename: str,
        files: Optional[list[str]] = None,
        target: Literal["model", "lora"] = "model",
        revision: str = "main",
    ) -> dict[str, Any]:
        file_list = files if files else [filename]
        dest_dir = settings.resolved_loras_dir if target == "lora" else settings.resolved_models_dir
        dest_dir.mkdir(parents=True, exist_ok=True)

        job_id = uuid.uuid4().hex[:10]
        job = DownloadJob(
            id=job_id,
            repo_id=repo_id.strip(),
            filename=Path(filename).name,
            files=file_list,
            target=target,
            revision=revision or "main",
            dest_dir=str(dest_dir),
            current_file=Path(file_list[0]).name,
        )
        self.jobs[job_id] = job
        task = asyncio.create_task(self._run_download(job), name=f"hf-dl-{job_id}")
        self._tasks[job_id] = task
        telemetry.add_log("hf", f"Queued download: {repo_id}/{filename} -> {dest_dir}", level="info")
        await self._broadcast_downloads()
        return asdict(job)

    async def cancel_download(self, job_id: str, delete_partial: bool = False) -> dict[str, Any]:
        job = self.jobs.get(job_id)
        if not job:
            raise KeyError(f"Download job not found: {job_id}")
        task = self._tasks.get(job_id)
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        job.status = "cancelled"
        job.speed_mbps = 0.0
        job.eta_seconds = None
        job.finished_at = time.time()
        if delete_partial:
            for rel in job.files:
                part = Path(job.dest_dir) / (Path(rel).name + ".part")
                if part.is_file():
                    try:
                        part.unlink()
                    except OSError:
                        pass
        telemetry.add_log("hf", f"Cancelled download: {job.repo_id}/{job.filename}", level="warn")
        await self._broadcast_downloads()
        return asdict(job)

    def remove_download_record(self, job_id: str) -> None:
        job = self.jobs.get(job_id)
        if job and job.status in ("completed", "cancelled", "error"):
            self.jobs.pop(job_id, None)

    async def shutdown(self) -> None:
        for task in list(self._tasks.values()):
            if not task.done():
                task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks.values(), return_exceptions=True)

    async def _broadcast_downloads(self) -> None:
        await telemetry.broadcast({"type": "hf_downloads", "downloads": self.list_downloads()})

    async def _run_download(self, job: DownloadJob) -> None:
        async with self._sem:
            job.status = "downloading"
            await self._broadcast_downloads()

            try:
                async with httpx.AsyncClient(
                    headers=self._headers(),
                    follow_redirects=True,
                    timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
                ) as client:
                    # Probe total size of all files via HEAD
                    file_sizes: list[int] = []
                    for rel in job.files:
                        url = f"{HF_WEB_BASE}/{quote(job.repo_id, safe='/')}/resolve/{quote(job.revision, safe='')}/{quote(rel, safe='/')}"
                        head = await client.head(url)
                        sz = int(head.headers.get("content-length") or 0)
                        file_sizes.append(sz)
                    job.total_bytes = sum(file_sizes)

                    completed_prior_bytes = 0
                    last_emit = 0.0
                    speed_window_t = time.perf_counter()
                    speed_window_bytes = 0

                    for idx, rel in enumerate(job.files):
                        job.current_file_index = idx + 1
                        local_name = Path(rel).name
                        job.current_file = local_name
                        final_path = Path(job.dest_dir) / local_name
                        part_path = Path(job.dest_dir) / (local_name + ".part")

                        # Skip if exact complete file already exists
                        if final_path.is_file() and file_sizes[idx] > 0 and final_path.stat().st_size == file_sizes[idx]:
                            completed_prior_bytes += file_sizes[idx]
                            job.downloaded_bytes = completed_prior_bytes
                            continue

                        existing = part_path.stat().st_size if part_path.is_file() else 0
                        req_headers = {}
                        mode = "wb"
                        if existing > 0:
                            req_headers["Range"] = f"bytes={existing}-"
                            mode = "ab"

                        url = f"{HF_WEB_BASE}/{quote(job.repo_id, safe='/')}/resolve/{quote(job.revision, safe='')}/{quote(rel, safe='/')}"
                        async with client.stream("GET", url, headers=req_headers) as resp:
                            if resp.status_code == 416:
                                # Already completely downloaded in .part
                                existing = part_path.stat().st_size
                            elif resp.status_code not in (200, 206):
                                body = (await resp.aread()).decode("utf-8", errors="replace")[:240]
                                raise RuntimeError(f"HTTP {resp.status_code} downloading {rel}: {body}")
                            else:
                                if resp.status_code == 200:
                                    # Server ignored Range; restart clean
                                    existing = 0
                                    mode = "wb"
                                    cl = int(resp.headers.get("content-length") or 0)
                                    if cl > 0 and file_sizes[idx] == 0:
                                        file_sizes[idx] = cl
                                        job.total_bytes = sum(file_sizes)

                                cur_file_bytes = existing
                                job.downloaded_bytes = completed_prior_bytes + cur_file_bytes
                                async with aiofiles.open(part_path, mode) as out:
                                    async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                                        if not chunk:
                                            continue
                                        await out.write(chunk)
                                        n = len(chunk)
                                        cur_file_bytes += n
                                        speed_window_bytes += n
                                        job.downloaded_bytes = completed_prior_bytes + cur_file_bytes

                                        now = time.perf_counter()
                                        dt = now - speed_window_t
                                        if dt >= 0.4:
                                            bps = speed_window_bytes / dt
                                            job.speed_mbps = round(bps / (1024 * 1024), 2)
                                            if job.total_bytes > 0 and bps > 0:
                                                rem = max(0, job.total_bytes - job.downloaded_bytes)
                                                job.eta_seconds = round(rem / bps, 1)
                                            speed_window_t = now
                                            speed_window_bytes = 0

                                        if job.total_bytes > 0:
                                            job.progress_pct = round(
                                                min(100.0, (job.downloaded_bytes / job.total_bytes) * 100.0), 2
                                            )
                                        if (now - last_emit) >= 0.35:
                                            last_emit = now
                                            await self._broadcast_downloads()

                        os.replace(part_path, final_path)
                        completed_prior_bytes += final_path.stat().st_size
                        job.downloaded_bytes = completed_prior_bytes

                job.status = "completed"
                job.progress_pct = 100.0
                job.speed_mbps = 0.0
                job.eta_seconds = 0.0
                job.finished_at = time.time()

                # Automatically refresh local model & LoRA registry!
                registry.scan()
                telemetry.add_log(
                    "hf",
                    f"Download completed: {job.repo_id}/{job.filename} -> {job.target} registry refreshed",
                    level="info",
                )
                await self._broadcast_downloads()
                await telemetry.broadcast({"type": "registry_updated"})
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.speed_mbps = 0.0
                job.eta_seconds = None
                job.finished_at = time.time()
                await self._broadcast_downloads()
                raise
            except Exception as exc:
                job.status = "error"
                job.error = str(exc)
                job.speed_mbps = 0.0
                job.eta_seconds = None
                job.finished_at = time.time()
                telemetry.add_log("hf", f"Download failed ({job.repo_id}/{job.filename}): {exc}", level="error")
                await self._broadcast_downloads()


hf_hub = HuggingFaceHubService()
