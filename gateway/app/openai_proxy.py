from __future__ import annotations

import json
import time
from typing import Any, AsyncIterator, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .config import settings
from .engine import engine
from .registry import registry
from .telemetry import telemetry

router = APIRouter(tags=["OpenAI Compatible API"])

_http_client: Optional[httpx.AsyncClient] = None


def get_proxy_client() -> httpx.AsyncClient:
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            base_url=settings.llama_base_url,
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=60.0, pool=10.0),
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=60.0),
        )
    return _http_client


async def close_proxy_client() -> None:
    global _http_client
    if _http_client is not None and not _http_client.is_closed:
        await _http_client.aclose()
    _http_client = None


async def verify_api_key(authorization: Optional[str] = Header(default=None)) -> None:
    expected = settings.effective_api_key
    if not expected:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization Bearer token")
    provided = authorization[7:].strip()
    if provided != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _extract_timings(data: dict[str, Any]) -> dict[str, float]:
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    prompt_tokens = int(
        timings.get("prompt_n")
        or usage.get("prompt_tokens")
        or 0
    )
    cached_tokens = int(
        timings.get("cache_n")
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or 0
    )
    gen_tokens = int(
        timings.get("predicted_n")
        or usage.get("completion_tokens")
        or 0
    )
    prompt_ms = float(timings.get("prompt_ms") or 0.0)
    decode_ms = float(timings.get("predicted_ms") or 0.0)
    prefill_tps = float(timings.get("prompt_per_second") or 0.0)
    decode_tps = float(timings.get("predicted_per_second") or 0.0)

    if prefill_tps <= 0 and prompt_ms > 0 and prompt_tokens > 0:
        prefill_tps = prompt_tokens / (prompt_ms / 1000.0)
    if decode_tps <= 0 and decode_ms > 0 and gen_tokens > 0:
        decode_tps = gen_tokens / (decode_ms / 1000.0)
    # Guard against llama.cpp 1-token probe reporting 0ms / 1e6 tok/s
    if decode_tps > 50000 or (gen_tokens <= 1 and decode_ms < 0.5):
        decode_tps = 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "generated_tokens": gen_tokens,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "prefill_tps": prefill_tps,
        "decode_tps": decode_tps,
    }


def _resolve_request_loras(body: dict[str, Any], inline_lora: str | None = None) -> list[dict[str, Any]]:
    """Normalize per-request adapters and return the corresponding telemetry snapshot."""
    by_id = {x["id"]: x for x in engine.loaded_loras}
    by_name = {x["lora_id"].casefold(): x for x in engine.loaded_loras}
    raw = body.get("lora", body.get("loras"))
    if raw is None and inline_lora:
        selected = by_name[inline_lora.casefold()]
        raw = [{"id": selected["id"], "scale": selected["scale"] or 1.0}]
    if raw is None:
        return [
            {"lora_id": x["lora_id"], "scale": x["scale"]}
            for x in engine.loaded_loras if x["enabled"] and x["scale"] != 0
        ]
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail="lora must be an array")

    resolved = []
    snapshot = []
    for item in raw:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each LoRA adapter must be an object")
        if isinstance(item.get("id"), int):
            adapter = by_id.get(item["id"])
        else:
            adapter = by_name.get(str(item.get("lora_id", "")).casefold())
        if not adapter:
            raise HTTPException(status_code=400, detail="Requested LoRA adapter is not loaded")
        try:
            scale = float(item.get("scale", 1.0))
        except (TypeError, ValueError, OverflowError) as exc:
            raise HTTPException(status_code=400, detail="Invalid LoRA scale") from exc
        if not -4 <= scale <= 4:
            raise HTTPException(status_code=400, detail="LoRA scale must be between -4 and 4")
        resolved.append({"id": adapter["id"], "scale": scale})
        if scale:
            snapshot.append({"lora_id": adapter["lora_id"], "scale": scale})
    body["lora"] = resolved
    body.pop("loras", None)
    return snapshot


@router.get("/v1/models", dependencies=[Depends(verify_api_key)])
async def list_openai_models() -> dict[str, Any]:
    now = int(time.time())
    items = []
    for m in registry.list_models():
        if m.is_drafter:
            continue
        items.append(
            {
                "id": m.config.alias.strip() if m.config.alias.strip() else m.id,
                "object": "model",
                "created": now,
                "owned_by": f"local-llm-engine ({m.source})",
                "meta": {
                    "model_id": m.id,
                    "alias": m.config.alias.strip(),
                    "loaded": engine.status == "ready" and engine.current_model_id == m.id,
                    "source": m.source,
                    "size_gb": m.size_gb,
                    "quantization": m.quantization,
                    "architecture": m.architecture,
                    "ctx_size": m.config.ctx_size,
                    "kv": f"{m.config.cache_type_k}/{m.config.cache_type_v}",
                    "gpu": m.config.gpu,
                    "parallel_slots": m.config.parallel_slots,
                    "active_loras": engine.loaded_loras if engine.current_model_id == m.id else [],
                },
            }
        )
    return {"object": "list", "data": items}


@router.get("/v1/models/{model_id:path}", dependencies=[Depends(verify_api_key)])
async def get_openai_model(model_id: str) -> dict[str, Any]:
    m = registry.get_model(model_id)
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found")
    return {
        "id": m.id,
        "object": "model",
        "created": int(time.time()),
        "owned_by": f"local-llm-engine ({m.source})",
        "meta": {
            "loaded": engine.status == "ready" and engine.current_model_id == m.id,
            "size_gb": m.size_gb,
            "quantization": m.quantization,
            "architecture": m.architecture,
            "ctx_size": m.config.ctx_size,
        },
    }


async def _prepare_request(request: Request) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object")

    requested_model = body.get("model")
    if requested_model is not None and not isinstance(requested_model, str):
        raise HTTPException(status_code=400, detail="model must be a string")
    try:
        resolved_model, inline_lora = await engine.ensure_model_ready(requested_model)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    body["model"] = resolved_model
    return body, _resolve_request_loras(body, inline_lora)


async def _proxy_generation(request: Request, upstream_path: str) -> Any:
    body, active_loras_snap = await _prepare_request(request)
    resolved_model = body["model"]
    is_stream = bool(body.get("stream", False))

    client = get_proxy_client()
    req_start = time.perf_counter()
    telemetry.active_requests += 1

    if not is_stream:
        try:
            resp = await client.post(upstream_path, json=body)
        except httpx.HTTPError as exc:
            raise HTTPException(status_code=502, detail=f"llama-server upstream error: {exc}") from exc
        finally:
            telemetry.active_requests = max(0, telemetry.active_requests - 1)

        total_ms = (time.perf_counter() - req_start) * 1000.0

        try:
            data = resp.json()
        except Exception:
            return JSONResponse(status_code=resp.status_code, content={"error": resp.text})

        if resp.status_code == 200 and isinstance(data, dict):
            # Ensure model field echoes the exact resolved model ID
            data["model"] = resolved_model
            tinfo = _extract_timings(data)
            ttft_ms = tinfo["prompt_ms"] if tinfo["prompt_ms"] > 0 else total_ms
            await telemetry.record_request(
                model=resolved_model,
                endpoint=upstream_path,
                stream=False,
                prompt_tokens=int(tinfo["prompt_tokens"]),
                cached_tokens=int(tinfo["cached_tokens"]),
                generated_tokens=int(tinfo["generated_tokens"]),
                prefill_tps=tinfo["prefill_tps"],
                decode_tps=tinfo["decode_tps"],
                prompt_ms=tinfo["prompt_ms"],
                decode_ms=tinfo["decode_ms"],
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                loras=active_loras_snap,
            )
        return JSONResponse(status_code=resp.status_code, content=data)

    # Streaming SSE proxy with zero-buffer forwarding & live token speed tracking
    upstream_resp = None
    try:
        upstream_req = client.build_request("POST", upstream_path, json=body)
        upstream_resp = await client.send(upstream_req, stream=True)
        if upstream_resp.status_code != 200:
            err_bytes = await upstream_resp.aread()
            try:
                err_json = json.loads(err_bytes)
            except ValueError:
                err_json = {"error": err_bytes.decode("utf-8", errors="replace")}
            return JSONResponse(status_code=upstream_resp.status_code, content=err_json)
    except httpx.HTTPError as exc:
        raise HTTPException(status_code=502, detail=f"llama-server stream error: {exc}") from exc
    finally:
        # Only a 200 response hands ownership of the stream to event_stream().
        if upstream_resp is None or upstream_resp.status_code != 200:
            telemetry.active_requests = max(0, telemetry.active_requests - 1)
            if upstream_resp is not None:
                await upstream_resp.aclose()

    async def event_stream() -> AsyncIterator[bytes]:
        first_token_time: Optional[float] = None
        last_live_emit = 0.0
        chunk_tokens = 0
        final_timings: dict[str, float] = {}
        line_buf = b""

        try:
            async for raw_chunk in upstream_resp.aiter_bytes():
                if not raw_chunk:
                    continue
                # Immediately forward raw bytes to client for minimal latency
                yield raw_chunk

                # Parse SSE lines incrementally for live TTFT & tok/s telemetry
                now = time.perf_counter()
                line_buf += raw_chunk
                while b"\n" in line_buf:
                    raw_line, line_buf = line_buf.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str or payload_str == "[DONE]":
                        continue
                    try:
                        obj = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(obj, dict):
                        choices = obj.get("choices") or []
                        if choices and isinstance(choices[0], dict):
                            delta = choices[0].get("delta") or {}
                            text_piece = (
                                delta.get("content")
                                or delta.get("reasoning_content")
                                or choices[0].get("text")
                                or ""
                            )
                            has_tool = bool(delta.get("tool_calls"))
                            if text_piece or has_tool:
                                if first_token_time is None:
                                    first_token_time = now
                                chunk_tokens += 1
                                elapsed_dec = now - first_token_time
                                if elapsed_dec > 0.05 and (now - last_live_emit) >= 0.15:
                                    last_live_emit = now
                                    telemetry.update_live_decode(
                                        tps=chunk_tokens / elapsed_dec,
                                        tokens=chunk_tokens,
                                        active=True,
                                    )
                        if "timings" in obj or "usage" in obj:
                            parsed = _extract_timings(obj)
                            for k, v in parsed.items():
                                if v > 0:
                                    final_timings[k] = v
        finally:
            telemetry.active_requests = max(0, telemetry.active_requests - 1)
            if not telemetry.active_requests:
                telemetry.live_decode_active = False
                telemetry.live_prefill_active = False
            await upstream_resp.aclose()

            end_t = time.perf_counter()
            total_ms = (end_t - req_start) * 1000.0
            ttft_ms = ((first_token_time - req_start) * 1000.0) if first_token_time else total_ms

            gen_tokens = int(final_timings.get("generated_tokens") or chunk_tokens)
            decode_ms = float(final_timings.get("decode_ms") or 0.0)
            if decode_ms <= 0 and first_token_time and end_t > first_token_time:
                decode_ms = (end_t - first_token_time) * 1000.0

            decode_tps = float(final_timings.get("decode_tps") or 0.0)
            if decode_tps <= 0 and gen_tokens > 0 and decode_ms > 0:
                decode_tps = gen_tokens / (decode_ms / 1000.0)

            prompt_tokens = int(final_timings.get("prompt_tokens") or 0)
            cached_tokens = int(final_timings.get("cached_tokens") or 0)
            prompt_ms = float(final_timings.get("prompt_ms") or 0.0)
            prefill_tps = float(final_timings.get("prefill_tps") or 0.0)

            if gen_tokens > 0 or prompt_tokens > 0 or prefill_tps > 0:
                await telemetry.record_request(
                    model=resolved_model,
                    endpoint=upstream_path,
                    stream=True,
                    prompt_tokens=prompt_tokens,
                    cached_tokens=cached_tokens,
                    generated_tokens=gen_tokens,
                    prefill_tps=prefill_tps,
                    decode_tps=decode_tps,
                    prompt_ms=prompt_ms,
                    decode_ms=decode_ms,
                    ttft_ms=ttft_ms,
                    total_ms=total_ms,
                    loras=active_loras_snap,
                )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/v1/chat/completions", dependencies=[Depends(verify_api_key)])
async def chat_completions(request: Request) -> Any:
    return await _proxy_generation(request, "/v1/chat/completions")


@router.post("/v1/completions", dependencies=[Depends(verify_api_key)])
async def completions(request: Request) -> Any:
    return await _proxy_generation(request, "/v1/completions")


@router.post("/v1/responses", dependencies=[Depends(verify_api_key)])
async def responses_api(request: Request) -> Any:
    return await _proxy_generation(request, "/v1/responses")


@router.post("/v1/embeddings", dependencies=[Depends(verify_api_key)])
async def embeddings(request: Request) -> Any:
    body, _ = await _prepare_request(request)
    client = get_proxy_client()
    try:
        resp = await client.post("/v1/embeddings", json=body)
        return JSONResponse(status_code=resp.status_code, content=resp.json())
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"llama-server embeddings error: {exc}") from exc
