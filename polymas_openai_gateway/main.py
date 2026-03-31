import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional, Union

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from polymas_openai_gateway.storage import GatewayDB


POLYMAS_BASE_URL = os.getenv("POLYMAS_BASE_URL", "https://openapi.polymas.com")
POLYMAS_APP_ID = os.getenv("POLYMAS_APP_ID", "")
POLYMAS_APP_KEY = os.getenv("POLYMAS_APP_KEY", "")
POLYMAS_AUTH_PREFIX = os.getenv("POLYMAS_AUTH_PREFIX", "")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "120"))
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "")
GATEWAY_DB_PATH = os.getenv("GATEWAY_DB_PATH", "./gateway.db")
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODELS = [
    "Doubao-1.5-lite-32k",
    "Doubao-1.5-pro-256k",
    "Doubao-1.5-pro-32k",
    "Doubao-1.5-vision-pro-32k",
    "Doubao-lite-128k",
    "Doubao-lite-32k",
    "Doubao-pro-128k",
    "Doubao-pro-32k",
    "ERNIE-4.0-Turbo-8K",
    "GLM-4-Flash",
    "completions_pro",
    "deepseek-r1-distill-qwen-32b",
    "deepseek-r1",
    "deepseek-v3.1",
    "deepseek-v3",
    "eb-instant",
    "gemini-2.5-pro",
    "gemini-3.0",
    "gpt-3.5-turbo",
    "gpt-4o-mini",
    "qwen-math-turbo",
    "qwen-max-latest",
    "qwen-max-longcontext",
    "qwen-max",
    "qwen-plus-latest",
    "qwen-plus",
    "qwen-turbo",
    "qwen-vl-max",
    "qwen2.5-32b-instruct",
    "qwen2.5-72b-instruct",
    "qwen2.5-math-72b-instruct",
    "qwen3-235b-a22b",
    "qwen3-max",
    "qwen3-vl-plus",
    "yi-34b-chat-0205",
    "yi-34b-chat-200k",
    "yi-large",
]
OPENROUTER_FREE_PRICING = {
    "prompt": "0",
    "completion": "0",
    "image": "0",
    "request": "0",
}


def _to_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except Exception:
        return None


def _normalize_usage_dict(usage: Any) -> Optional[Dict[str, int]]:
    if not isinstance(usage, dict):
        return None
    prompt_tokens = _to_int(usage.get("prompt_tokens"))
    completion_tokens = _to_int(usage.get("completion_tokens"))
    total_tokens = _to_int(usage.get("total_tokens"))
    if prompt_tokens is None and completion_tokens is None and total_tokens is None:
        return None
    if total_tokens is None:
        total_tokens = (prompt_tokens or 0) + (completion_tokens or 0)
    return {
        "prompt_tokens": prompt_tokens or 0,
        "completion_tokens": completion_tokens or 0,
        "total_tokens": total_tokens,
    }


def _flatten_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: List[str] = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return str(value)


def _estimate_text_tokens(text: str) -> int:
    text = text or ""
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii_chars = len(text) - ascii_chars
    approx = (ascii_chars / 4.0) + (non_ascii_chars / 1.5)
    return max(1, int(round(approx))) if text.strip() else 0


def _estimate_chat_prompt_tokens(messages: List[Any]) -> int:
    total = 0
    for message in messages:
        total += 4
        total += _estimate_text_tokens(message.role)
        total += _estimate_text_tokens(_flatten_text(message.content))
    return total + 2


def _estimate_embedding_tokens(texts: List[str]) -> int:
    return sum(_estimate_text_tokens(text) for text in texts)


def _infer_context_length(model_id: str) -> int:
    match = re.search(r"(?i)(\\d+)k", model_id)
    if match:
        return int(match.group(1)) * 1000
    return 8192


def _build_openrouter_model(model_id: str) -> Dict[str, Any]:
    context_length = _infer_context_length(model_id)
    return {
        "id": model_id,
        "name": model_id,
        "created": int(time.time()),
        "description": f"{model_id} via Polymas OpenAPI Gateway",
        "context_length": context_length,
        "architecture": {
            "modality": "text->text",
            "tokenizer": "unknown",
            "instruct_type": "chat",
        },
        "pricing": OPENROUTER_FREE_PRICING,
        "top_provider": {
            "context_length": context_length,
            "max_completion_tokens": None,
            "is_moderated": False,
        },
        "per_request_limits": None,
    }


def _log_usage_best_effort(
    *,
    request_id: str,
    api_key_id: Optional[str],
    endpoint: str,
    model: Optional[str],
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    total_tokens: Optional[int],
    estimated_prompt_tokens: Optional[int],
    estimated_completion_tokens: Optional[int],
    request_count: int,
    success: bool,
    upstream_status: Optional[int],
) -> None:
    resolved_prompt = prompt_tokens if prompt_tokens is not None else estimated_prompt_tokens
    resolved_completion = completion_tokens if completion_tokens is not None else estimated_completion_tokens
    resolved_total = total_tokens
    if resolved_total is None and (resolved_prompt is not None or resolved_completion is not None):
        resolved_total = (resolved_prompt or 0) + (resolved_completion or 0)

    if prompt_tokens is not None or completion_tokens is not None or total_tokens is not None:
        usage_source = "upstream"
        if (
            (prompt_tokens is None and estimated_prompt_tokens is not None)
            or (completion_tokens is None and estimated_completion_tokens is not None)
            or (total_tokens is None and resolved_total is not None)
        ):
            usage_source = "partial_estimated"
    elif (
        estimated_prompt_tokens is not None
        or estimated_completion_tokens is not None
        or resolved_total is not None
    ):
        usage_source = "estimated"
    else:
        usage_source = "none"

    db.log_usage(
        request_id=request_id,
        api_key_id=api_key_id,
        endpoint=endpoint,
        model=model,
        prompt_tokens=resolved_prompt,
        completion_tokens=resolved_completion,
        total_tokens=resolved_total,
        usage_source=usage_source,
        request_count=request_count,
        success=success,
        upstream_status=upstream_status,
    )


def _make_request_id() -> str:
    return f"req_{uuid.uuid4().hex}"


def _sanitize_headers(headers: Any) -> Dict[str, str]:
    masked = {}
    for key, value in headers.items():
        if key.lower() in {"authorization", "x-api-key", "x-admin-key"}:
            masked[key] = "***"
        else:
            masked[key] = value
    return masked


def _client_ip(request: Request) -> Optional[str]:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return None


def _attach_request_id(response: Any, request_id: str) -> Any:
    response.headers["X-Request-Id"] = request_id
    return response


def _extract_gateway_key(request: Request) -> Optional[str]:
    x_api_key = request.headers.get("x-api-key")
    if x_api_key:
        return x_api_key.strip()

    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    if auth.strip():
        return auth.strip()
    return None


class Message(BaseModel):
    role: str
    content: Union[str, List[Any], None] = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Message]
    stream: bool = False
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    n: Optional[int] = 1
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    max_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    user: Optional[str] = None
    response_format: Optional[Dict[str, Any]] = None


class EmbeddingRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    encoding_format: Optional[str] = "float"
    user: Optional[str] = None
    version: Optional[str] = None


class CreateApiKeyRequest(BaseModel):
    name: str


class TokenManager:
    def __init__(self) -> None:
        self._access_token: Optional[str] = None
        self._expires_at: float = 0
        self._lock = asyncio.Lock()

    async def get_token(self, client: httpx.AsyncClient) -> str:
        now = time.time()
        if self._access_token and now < self._expires_at - 60:
            return self._access_token

        async with self._lock:
            now = time.time()
            if self._access_token and now < self._expires_at - 60:
                return self._access_token

            if not POLYMAS_APP_ID or not POLYMAS_APP_KEY:
                raise RuntimeError("POLYMAS_APP_ID/POLYMAS_APP_KEY not configured")

            ts = str(int(time.time() * 1000))
            sign_raw = f"{POLYMAS_APP_ID}{POLYMAS_APP_KEY}{ts}"
            sign = hashlib.md5(sign_raw.encode("utf-8")).hexdigest()

            url = f"{POLYMAS_BASE_URL}/api/token"
            resp = await client.get(url, params={"appId": POLYMAS_APP_ID, "sign": sign, "timestamp": ts})
            data = resp.json()

            if resp.status_code != 200:
                raise RuntimeError(f"token request failed: {data}")
            if data.get("code") != 200:
                raise RuntimeError(f"token response error: {data}")

            token_data = data.get("data") or {}
            token = token_data.get("access_token")
            expires_in = int(token_data.get("expires_in", 7200))

            if not token:
                raise RuntimeError(f"missing access_token: {data}")

            self._access_token = token
            self._expires_at = time.time() + expires_in
            return token


app = FastAPI(title="Polymas OpenAI Gateway", version="0.3.0")
token_manager = TokenManager()
db = GatewayDB(GATEWAY_DB_PATH)
app.mount("/assets", StaticFiles(directory=str(STATIC_DIR)), name="assets")


@app.middleware("http")
async def auth_middleware(request: Request, call_next):
    path = request.url.path
    request.state.api_key_id = None
    request.state.request_id = request.headers.get("x-request-id") or _make_request_id()

    if path == "/health":
        return await call_next(request)

    if path in {"/admin/ui", "/favicon.ico"} or path.startswith("/assets/"):
        response = await call_next(request)
        return _attach_request_id(response, request.state.request_id)

    if path.startswith("/admin"):
        if not ADMIN_API_KEY:
            return _attach_request_id(
                _openai_error(500, "ADMIN_API_KEY is not configured", "api_error", request_id=request.state.request_id),
                request.state.request_id,
            )
        admin_header = request.headers.get("x-admin-key", "")
        if admin_header != ADMIN_API_KEY:
            return _attach_request_id(
                _openai_error(401, "Invalid admin key", "authentication_error", request_id=request.state.request_id),
                request.state.request_id,
            )
        response = await call_next(request)
        return _attach_request_id(response, request.state.request_id)

    if path.startswith("/v1/"):
        gateway_key = _extract_gateway_key(request)
        if not gateway_key:
            db.start_request_trace(
                request_id=request.state.request_id,
                api_key_id=None,
                method=request.method,
                path=path,
                model=None,
                client_ip=_client_ip(request),
                request_headers=_sanitize_headers(request.headers),
                request_body=None,
                upstream_request_body=None,
            )
            err = _openai_error(401, "Missing API key", "authentication_error", request_id=request.state.request_id)
            db.finish_request_trace(
                request_id=request.state.request_id,
                response_status=401,
                upstream_status=None,
                success=False,
                error_message="Missing API key",
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=None,
            )
            return _attach_request_id(err, request.state.request_id)

        key_id = db.get_active_key_id(gateway_key)
        if not key_id:
            db.start_request_trace(
                request_id=request.state.request_id,
                api_key_id=None,
                method=request.method,
                path=path,
                model=None,
                client_ip=_client_ip(request),
                request_headers=_sanitize_headers(request.headers),
                request_body=None,
                upstream_request_body=None,
            )
            err = _openai_error(401, "Invalid API key", "authentication_error", request_id=request.state.request_id)
            db.finish_request_trace(
                request_id=request.state.request_id,
                response_status=401,
                upstream_status=None,
                success=False,
                error_message="Invalid API key",
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=None,
            )
            return _attach_request_id(err, request.state.request_id)

        request.state.api_key_id = key_id
        response = await call_next(request)
        return _attach_request_id(response, request.state.request_id)

    response = await call_next(request)
    return _attach_request_id(response, request.state.request_id)


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/admin/ui")
async def admin_ui() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "admin.html"))


@app.post("/admin/api-keys")
async def create_api_key(req: CreateApiKeyRequest) -> JSONResponse:
    item = db.create_api_key(req.name)
    return JSONResponse(status_code=201, content=item)


@app.get("/admin/api-keys")
async def list_api_keys() -> JSONResponse:
    return JSONResponse(status_code=200, content={"data": db.list_api_keys()})


@app.delete("/admin/api-keys/{key_id}")
async def revoke_api_key(key_id: str) -> JSONResponse:
    ok = db.revoke_api_key(key_id)
    if not ok:
        return _openai_error(404, "API key not found or already revoked", "invalid_request_error")
    return JSONResponse(status_code=200, content={"id": key_id, "revoked": True})


@app.get("/admin/usage/summary")
async def usage_summary(api_key_id: Optional[str] = None, from_ts: Optional[int] = None, to_ts: Optional[int] = None) -> JSONResponse:
    summary = db.usage_summary(api_key_id=api_key_id, from_ts=from_ts, to_ts=to_ts)
    return JSONResponse(status_code=200, content=summary)


@app.get("/admin/usage/timeseries")
async def usage_timeseries(
    interval: str = "day",
    api_key_id: Optional[str] = None,
    from_ts: Optional[int] = None,
    to_ts: Optional[int] = None,
) -> JSONResponse:
    try:
        data = db.usage_timeseries(
            interval=interval,
            api_key_id=api_key_id,
            from_ts=from_ts,
            to_ts=to_ts,
        )
    except ValueError as exc:
        return _openai_error(400, str(exc), "invalid_request_error")
    return JSONResponse(status_code=200, content=data)


@app.get("/admin/request-traces")
async def list_request_traces(
    api_key_id: Optional[str] = None,
    request_id: Optional[str] = None,
    limit: int = 50,
) -> JSONResponse:
    limit = max(1, min(limit, 200))
    traces = db.list_request_traces(api_key_id=api_key_id, request_id=request_id, limit=limit)
    return JSONResponse(status_code=200, content={"data": traces})


@app.get("/admin/request-traces/{request_id}")
async def get_request_trace(request_id: str) -> JSONResponse:
    trace = db.get_request_trace(request_id)
    if not trace:
        return _openai_error(404, "Request trace not found", "invalid_request_error", request_id=request_id)
    return JSONResponse(status_code=200, content=trace)


@app.get("/api/v1/models")
async def list_openrouter_models() -> JSONResponse:
    data = [_build_openrouter_model(model_id) for model_id in MODELS]
    return JSONResponse(status_code=200, content={"data": data})


@app.get("/api/v1/models/{model_id}")
async def get_openrouter_model(model_id: str) -> JSONResponse:
    if model_id not in MODELS:
        return JSONResponse(
            status_code=404,
            content={
                "error": {
                    "code": 404,
                    "message": "Model not found",
                    "metadata": {"model_id": model_id},
                }
            },
        )
    return JSONResponse(status_code=200, content={"data": _build_openrouter_model(model_id)})


@app.get("/v1/models")
async def list_models() -> JSONResponse:
    created = int(time.time())
    data = []
    for model in MODELS:
        data.append(
            {
                "id": model,
                "object": "model",
                "created": created,
                "owned_by": "polymas",
            }
        )
    return JSONResponse(status_code=200, content={"object": "list", "data": data})


@app.get("/v1/models/{model_id}")
async def get_model(model_id: str) -> JSONResponse:
    if model_id not in MODELS:
        return _openai_error(404, f"The model `{model_id}` does not exist", "invalid_request_error")
    return JSONResponse(
        status_code=200,
        content={
            "id": model_id,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "polymas",
        },
    )


def _openai_error(
    status_code: int,
    message: str,
    error_type: str = "invalid_request_error",
    request_id: Optional[str] = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": None,
                "request_id": request_id,
            }
        },
    )


def _normalize_input_to_list(inp: Union[str, List[str]]) -> List[str]:
    if isinstance(inp, str):
        return [inp]
    if isinstance(inp, list) and all(isinstance(x, str) for x in inp):
        return inp
    raise ValueError("`input` must be string or list[string]")


def _make_chat_completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex}"


def _apply_response_format_compat(
    messages: List[Dict[str, Any]],
    response_format: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not response_format:
        return messages

    fmt_type = response_format.get("type")
    if fmt_type in {None, "text"}:
        return messages

    compat_instruction = None
    if fmt_type == "json_object":
        compat_instruction = (
            "You must return a valid JSON object only. "
            "Do not include markdown fences, explanations, or any text outside the JSON object."
        )
    elif fmt_type == "json_schema":
        json_schema = response_format.get("json_schema") or {}
        schema_name = json_schema.get("name", "response")
        schema_body = json_schema.get("schema") or {}
        compat_instruction = (
            "You must return a valid JSON object only. "
            "Do not include markdown fences, explanations, or any text outside the JSON object. "
            f"The JSON must follow this schema `{schema_name}`: "
            f"{json.dumps(schema_body, ensure_ascii=False)}"
        )
    else:
        raise ValueError(f"Unsupported response_format.type: {fmt_type}")

    compat_message = {"role": "system", "content": compat_instruction}
    return [compat_message, *messages]


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingRequest, request: Request) -> JSONResponse:
    request_id = request.state.request_id
    try:
        texts = _normalize_input_to_list(req.input)
    except ValueError as exc:
        err = _openai_error(400, str(exc), "invalid_request_error", request_id=request_id)
        return _attach_request_id(err, request_id)

    payload: Dict[str, Any] = {
        "textList": texts,
        "model": req.model,
    }
    if req.version:
        payload["version"] = req.version

    api_key_id = request.state.api_key_id
    estimated_prompt_tokens = _estimate_embedding_tokens(texts)
    db.start_request_trace(
        request_id=request_id,
        api_key_id=api_key_id,
        method=request.method,
        path=request.url.path,
        model=req.model,
        client_ip=_client_ip(request),
        request_headers=_sanitize_headers(request.headers),
        request_body=req.model_dump(),
        upstream_request_body=payload,
    )
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        try:
            token = await token_manager.get_token(client)
        except Exception as exc:
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=0,
                request_count=len(texts),
                success=False,
                upstream_status=500,
            )
            err = _openai_error(500, str(exc), "api_error", request_id=request_id)
            db.finish_request_trace(
                request_id=request_id,
                response_status=500,
                upstream_status=500,
                success=False,
                error_message=str(exc),
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=None,
            )
            return _attach_request_id(err, request_id)

        headers = {"Authorization": f"{POLYMAS_AUTH_PREFIX}{token}".strip(), "Content-Type": "application/json"}

        upstream = await client.post(f"{POLYMAS_BASE_URL}/ml/ops/v1/embedding", json=payload, headers=headers)
        try:
            data = upstream.json()
        except Exception:
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=0,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            err = _openai_error(502, "Upstream embedding response is not JSON", "api_error", request_id=request_id)
            db.finish_request_trace(
                request_id=request_id,
                response_status=502,
                upstream_status=upstream.status_code,
                success=False,
                error_message="Upstream embedding response is not JSON",
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=upstream.text,
            )
            return _attach_request_id(err, request_id)

        if upstream.status_code != 200:
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=0,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            err = _openai_error(502, f"Upstream HTTP {upstream.status_code}: {data}", "api_error", request_id=request_id)
            db.finish_request_trace(
                request_id=request_id,
                response_status=502,
                upstream_status=upstream.status_code,
                success=False,
                error_message=f"Upstream HTTP {upstream.status_code}",
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=data,
            )
            return _attach_request_id(err, request_id)
        if data.get("code") != 200:
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=0,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            err = _openai_error(
                502,
                f"Upstream code {data.get('code')}: {data.get('message')}",
                "api_error",
                request_id=request_id,
            )
            db.finish_request_trace(
                request_id=request_id,
                response_status=502,
                upstream_status=upstream.status_code,
                success=False,
                error_message=f"Upstream code {data.get('code')}: {data.get('message')}",
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=data,
            )
            return _attach_request_id(err, request_id)

        vectors = (data.get("data") or {}).get("vectors", [])
        out_data = []
        for i, item in enumerate(vectors):
            out_data.append(
                {
                    "object": "embedding",
                    "index": i,
                    "embedding": item.get("vector", []),
                }
            )

        _log_usage_best_effort(
            request_id=request_id,
            api_key_id=api_key_id,
            endpoint="/v1/embeddings",
            model=req.model,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            estimated_prompt_tokens=estimated_prompt_tokens,
            estimated_completion_tokens=0,
            request_count=len(texts),
            success=True,
            upstream_status=upstream.status_code,
        )

        result = {
            "object": "list",
            "data": out_data,
            "model": req.model,
        }
        db.finish_request_trace(
            request_id=request_id,
            response_status=200,
            upstream_status=upstream.status_code,
            success=True,
            error_message=None,
            response_body=result,
            upstream_response_body=data,
        )
        return _attach_request_id(JSONResponse(status_code=200, content=result), request_id)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    request_id = request.state.request_id
    try:
        upstream_messages = _apply_response_format_compat(
            [m.model_dump() for m in req.messages],
            req.response_format,
        )
    except ValueError as exc:
        err = _openai_error(400, str(exc), "invalid_request_error", request_id=request_id)
        return _attach_request_id(err, request_id)

    upstream_payload: Dict[str, Any] = {
        "messages": upstream_messages,
        "model": req.model,
        "stream": req.stream,
        "n": req.n,
    }

    for k in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "max_tokens", "stop", "user"]:
        v = getattr(req, k)
        if v is not None:
            upstream_payload[k] = v

    api_key_id = request.state.api_key_id
    estimated_prompt_tokens = sum(
        4 + _estimate_text_tokens(message.get("role")) + _estimate_text_tokens(_flatten_text(message.get("content")))
        for message in upstream_messages
    ) + 2
    db.start_request_trace(
        request_id=request_id,
        api_key_id=api_key_id,
        method=request.method,
        path=request.url.path,
        model=req.model,
        client_ip=_client_ip(request),
        request_headers=_sanitize_headers(request.headers),
        request_body=req.model_dump(),
        upstream_request_body=upstream_payload,
    )

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        try:
            token = await token_manager.get_token(client)
        except Exception as exc:
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/chat/completions",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=0,
                request_count=1,
                success=False,
                upstream_status=500,
            )
            err = _openai_error(500, str(exc), "api_error", request_id=request_id)
            db.finish_request_trace(
                request_id=request_id,
                response_status=500,
                upstream_status=500,
                success=False,
                error_message=str(exc),
                response_body=err.body.decode("utf-8", errors="ignore"),
                upstream_response_body=None,
            )
            return _attach_request_id(err, request_id)

        headers = {"Authorization": f"{POLYMAS_AUTH_PREFIX}{token}".strip(), "Content-Type": "application/json"}

        if not req.stream:
            upstream = await client.post(f"{POLYMAS_BASE_URL}/ml/ops/v1/chat/completions", json=upstream_payload, headers=headers)
            try:
                data = upstream.json()
            except Exception:
                _log_usage_best_effort(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    estimated_completion_tokens=0,
                    request_count=1,
                    success=False,
                    upstream_status=upstream.status_code,
                )
                err = _openai_error(502, "Upstream chat response is not JSON", "api_error", request_id=request_id)
                db.finish_request_trace(
                    request_id=request_id,
                    response_status=502,
                    upstream_status=upstream.status_code,
                    success=False,
                    error_message="Upstream chat response is not JSON",
                    response_body=err.body.decode("utf-8", errors="ignore"),
                    upstream_response_body=upstream.text,
                )
                return _attach_request_id(err, request_id)

            if upstream.status_code != 200:
                _log_usage_best_effort(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    estimated_completion_tokens=0,
                    request_count=1,
                    success=False,
                    upstream_status=upstream.status_code,
                )
                err = _openai_error(502, f"Upstream HTTP {upstream.status_code}: {data}", "api_error", request_id=request_id)
                db.finish_request_trace(
                    request_id=request_id,
                    response_status=502,
                    upstream_status=upstream.status_code,
                    success=False,
                    error_message=f"Upstream HTTP {upstream.status_code}",
                    response_body=err.body.decode("utf-8", errors="ignore"),
                    upstream_response_body=data,
                )
                return _attach_request_id(err, request_id)

            usage = data.get("usage") or {}
            normalized_usage = _normalize_usage_dict(usage)
            message_content = _flatten_text(((data.get("choices") or [{}])[0].get("message") or {}).get("content"))
            estimated_completion_tokens = _estimate_text_tokens(message_content)
            _log_usage_best_effort(
                request_id=request_id,
                api_key_id=api_key_id,
                endpoint="/v1/chat/completions",
                model=req.model,
                prompt_tokens=_to_int((normalized_usage or {}).get("prompt_tokens")),
                completion_tokens=_to_int((normalized_usage or {}).get("completion_tokens")),
                total_tokens=_to_int((normalized_usage or {}).get("total_tokens")),
                estimated_prompt_tokens=estimated_prompt_tokens,
                estimated_completion_tokens=estimated_completion_tokens,
                request_count=1,
                success=True,
                upstream_status=upstream.status_code,
            )

            completion_id = _make_chat_completion_id()
            created = int(time.time())
            result = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": data.get("choices", []),
                "usage": normalized_usage,
            }
            db.finish_request_trace(
                request_id=request_id,
                response_status=200,
                upstream_status=upstream.status_code,
                success=True,
                error_message=None,
                response_body=result,
                upstream_response_body=data,
            )
            return _attach_request_id(JSONResponse(status_code=200, content=result), request_id)

    async def event_stream() -> AsyncGenerator[bytes, None]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as stream_client:
            try:
                stream_token = await token_manager.get_token(stream_client)
            except Exception as exc:
                _log_usage_best_effort(
                    request_id=request_id,
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    estimated_prompt_tokens=estimated_prompt_tokens,
                    estimated_completion_tokens=0,
                    request_count=1,
                    success=False,
                    upstream_status=500,
                )
                err_payload = {
                    "error": {"message": str(exc), "type": "api_error", "param": None, "code": None}
                }
                db.finish_request_trace(
                    request_id=request_id,
                    response_status=500,
                    upstream_status=500,
                    success=False,
                    error_message=str(exc),
                    response_body=err_payload,
                    upstream_response_body=None,
                )
                yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                yield b"data: [DONE]\n\n"
                return

            stream_headers = {
                "Authorization": f"{POLYMAS_AUTH_PREFIX}{stream_token}".strip(),
                "Content-Type": "application/json",
            }
            completion_id = _make_chat_completion_id()
            created = int(time.time())
            usage_recorded = False
            response_parts: List[str] = []
            async with stream_client.stream(
                "POST",
                f"{POLYMAS_BASE_URL}/ml/ops/v1/chat/completions",
                json=upstream_payload,
                headers=stream_headers,
            ) as upstream_stream:
                if upstream_stream.status_code != 200:
                    body = await upstream_stream.aread()
                    _log_usage_best_effort(
                        request_id=request_id,
                        api_key_id=api_key_id,
                        endpoint="/v1/chat/completions",
                        model=req.model,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        estimated_prompt_tokens=estimated_prompt_tokens,
                        estimated_completion_tokens=0,
                        request_count=1,
                        success=False,
                        upstream_status=upstream_stream.status_code,
                    )
                    err_payload = {
                        "error": {
                            "message": f"Upstream HTTP {upstream_stream.status_code}: {body.decode('utf-8', errors='ignore')}",
                            "type": "api_error",
                            "param": None,
                            "code": None,
                        }
                    }
                    db.finish_request_trace(
                        request_id=request_id,
                        response_status=502,
                        upstream_status=upstream_stream.status_code,
                        success=False,
                        error_message=f"Upstream HTTP {upstream_stream.status_code}",
                        response_body=err_payload,
                        upstream_response_body=body.decode("utf-8", errors="ignore"),
                    )
                    yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    yield b"data: [DONE]\n\n"
                    return

                async for line in upstream_stream.aiter_lines():
                    if await request.is_disconnected():
                        break

                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue

                    raw = line[len("data:") :].strip()
                    if not raw:
                        continue

                    try:
                        parsed = json.loads(raw)
                    except Exception:
                        continue

                    choices = parsed.get("choices", [])
                    usage = parsed.get("usage")
                    normalized_usage = _normalize_usage_dict(usage)
                    if normalized_usage is not None and not usage_recorded:
                        estimated_completion_tokens = _estimate_text_tokens("".join(response_parts))
                        _log_usage_best_effort(
                            request_id=request_id,
                            api_key_id=api_key_id,
                            endpoint="/v1/chat/completions",
                            model=req.model,
                            prompt_tokens=_to_int(normalized_usage.get("prompt_tokens")),
                            completion_tokens=_to_int(normalized_usage.get("completion_tokens")),
                            total_tokens=_to_int(normalized_usage.get("total_tokens")),
                            estimated_prompt_tokens=estimated_prompt_tokens,
                            estimated_completion_tokens=estimated_completion_tokens,
                            request_count=1,
                            success=True,
                            upstream_status=upstream_stream.status_code,
                        )
                        usage_recorded = True

                    openai_choices = []
                    for ch in choices:
                        msg = ch.get("message") or {}
                        role = msg.get("role")
                        content = msg.get("content")
                        finish_reason = ch.get("finish_reason")

                        delta: Dict[str, Any] = {}
                        if role is not None:
                            delta["role"] = role
                        if content is not None:
                            delta["content"] = content
                            response_parts.append(content)

                        openai_choices.append(
                            {
                                "index": ch.get("index", 0),
                                "delta": delta,
                                "finish_reason": finish_reason,
                            }
                        )

                    event = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": req.model,
                        "choices": openai_choices,
                    }
                    if normalized_usage is not None:
                        event["usage"] = normalized_usage

                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")

                if not usage_recorded:
                    _log_usage_best_effort(
                        request_id=request_id,
                        api_key_id=api_key_id,
                        endpoint="/v1/chat/completions",
                        model=req.model,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        estimated_prompt_tokens=estimated_prompt_tokens,
                        estimated_completion_tokens=_estimate_text_tokens("".join(response_parts)),
                        request_count=1,
                        success=True,
                        upstream_status=upstream_stream.status_code,
                    )

                db.finish_request_trace(
                    request_id=request_id,
                    response_status=200,
                    upstream_status=upstream_stream.status_code,
                    success=True,
                    error_message=None,
                    response_body={"stream": True, "content_preview": "".join(response_parts)},
                    upstream_response_body={"stream": True, "content_preview": "".join(response_parts)},
                )

                yield b"data: [DONE]\n\n"

    return _attach_request_id(StreamingResponse(event_stream(), media_type="text/event-stream"), request_id)
