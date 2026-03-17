import asyncio
import hashlib
import json
import os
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


def _to_int(val: Any) -> Optional[int]:
    if val is None:
        return None
    try:
        return int(val)
    except Exception:
        return None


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

    if path == "/health":
        return await call_next(request)

    if path in {"/admin/ui", "/favicon.ico"} or path.startswith("/assets/"):
        return await call_next(request)

    if path.startswith("/admin"):
        if not ADMIN_API_KEY:
            return _openai_error(500, "ADMIN_API_KEY is not configured", "api_error")
        admin_header = request.headers.get("x-admin-key", "")
        if admin_header != ADMIN_API_KEY:
            return _openai_error(401, "Invalid admin key", "authentication_error")
        return await call_next(request)

    if path.startswith("/v1/"):
        gateway_key = _extract_gateway_key(request)
        if not gateway_key:
            return _openai_error(401, "Missing API key", "authentication_error")

        key_id = db.get_active_key_id(gateway_key)
        if not key_id:
            return _openai_error(401, "Invalid API key", "authentication_error")

        request.state.api_key_id = key_id
        return await call_next(request)

    return await call_next(request)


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


def _openai_error(status_code: int, message: str, error_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": error_type,
                "param": None,
                "code": None,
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


@app.post("/v1/embeddings")
async def embeddings(req: EmbeddingRequest, request: Request) -> JSONResponse:
    try:
        texts = _normalize_input_to_list(req.input)
    except ValueError as exc:
        return _openai_error(400, str(exc), "invalid_request_error")

    payload: Dict[str, Any] = {
        "textList": texts,
        "model": req.model,
    }
    if req.version:
        payload["version"] = req.version

    api_key_id = request.state.api_key_id
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        try:
            token = await token_manager.get_token(client)
        except Exception as exc:
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                request_count=len(texts),
                success=False,
                upstream_status=500,
            )
            return _openai_error(500, str(exc), "api_error")

        headers = {"Authorization": f"{POLYMAS_AUTH_PREFIX}{token}".strip(), "Content-Type": "application/json"}

        upstream = await client.post(f"{POLYMAS_BASE_URL}/ml/ops/v1/embedding", json=payload, headers=headers)
        try:
            data = upstream.json()
        except Exception:
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            return _openai_error(502, "Upstream embedding response is not JSON", "api_error")

        if upstream.status_code != 200:
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            return _openai_error(502, f"Upstream HTTP {upstream.status_code}: {data}", "api_error")
        if data.get("code") != 200:
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/embeddings",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                request_count=len(texts),
                success=False,
                upstream_status=upstream.status_code,
            )
            return _openai_error(502, f"Upstream code {data.get('code')}: {data.get('message')}", "api_error")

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

        db.log_usage(
            api_key_id=api_key_id,
            endpoint="/v1/embeddings",
            model=req.model,
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            request_count=len(texts),
            success=True,
            upstream_status=upstream.status_code,
        )

        result = {
            "object": "list",
            "data": out_data,
            "model": req.model,
        }
        return JSONResponse(status_code=200, content=result)


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest, request: Request):
    upstream_payload: Dict[str, Any] = {
        "messages": [m.model_dump() for m in req.messages],
        "model": req.model,
        "stream": req.stream,
        "n": req.n,
    }

    for k in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "max_tokens", "stop", "user"]:
        v = getattr(req, k)
        if v is not None:
            upstream_payload[k] = v

    api_key_id = request.state.api_key_id

    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
        try:
            token = await token_manager.get_token(client)
        except Exception as exc:
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/chat/completions",
                model=req.model,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                request_count=1,
                success=False,
                upstream_status=500,
            )
            return _openai_error(500, str(exc), "api_error")

        headers = {"Authorization": f"{POLYMAS_AUTH_PREFIX}{token}".strip(), "Content-Type": "application/json"}

        if not req.stream:
            upstream = await client.post(f"{POLYMAS_BASE_URL}/ml/ops/v1/chat/completions", json=upstream_payload, headers=headers)
            try:
                data = upstream.json()
            except Exception:
                db.log_usage(
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    request_count=1,
                    success=False,
                    upstream_status=upstream.status_code,
                )
                return _openai_error(502, "Upstream chat response is not JSON", "api_error")

            if upstream.status_code != 200:
                db.log_usage(
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    request_count=1,
                    success=False,
                    upstream_status=upstream.status_code,
                )
                return _openai_error(502, f"Upstream HTTP {upstream.status_code}: {data}", "api_error")

            usage = data.get("usage") or {}
            db.log_usage(
                api_key_id=api_key_id,
                endpoint="/v1/chat/completions",
                model=req.model,
                prompt_tokens=_to_int(usage.get("prompt_tokens")),
                completion_tokens=_to_int(usage.get("completion_tokens")),
                total_tokens=_to_int(usage.get("total_tokens")),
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
                "usage": data.get("usage"),
            }
            return JSONResponse(status_code=200, content=result)

    async def event_stream() -> AsyncGenerator[bytes, None]:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as stream_client:
            try:
                stream_token = await token_manager.get_token(stream_client)
            except Exception as exc:
                db.log_usage(
                    api_key_id=api_key_id,
                    endpoint="/v1/chat/completions",
                    model=req.model,
                    prompt_tokens=None,
                    completion_tokens=None,
                    total_tokens=None,
                    request_count=1,
                    success=False,
                    upstream_status=500,
                )
                err_payload = {
                    "error": {"message": str(exc), "type": "api_error", "param": None, "code": None}
                }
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
            async with stream_client.stream(
                "POST",
                f"{POLYMAS_BASE_URL}/ml/ops/v1/chat/completions",
                json=upstream_payload,
                headers=stream_headers,
            ) as upstream_stream:
                if upstream_stream.status_code != 200:
                    body = await upstream_stream.aread()
                    db.log_usage(
                        api_key_id=api_key_id,
                        endpoint="/v1/chat/completions",
                        model=req.model,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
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
                    if usage is not None and not usage_recorded:
                        db.log_usage(
                            api_key_id=api_key_id,
                            endpoint="/v1/chat/completions",
                            model=req.model,
                            prompt_tokens=_to_int(usage.get("prompt_tokens")),
                            completion_tokens=_to_int(usage.get("completion_tokens")),
                            total_tokens=_to_int(usage.get("total_tokens")),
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
                    if usage is not None:
                        event["usage"] = usage

                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode("utf-8")

                if not usage_recorded:
                    db.log_usage(
                        api_key_id=api_key_id,
                        endpoint="/v1/chat/completions",
                        model=req.model,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        request_count=1,
                        success=True,
                        upstream_status=upstream_stream.status_code,
                    )

                yield b"data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
