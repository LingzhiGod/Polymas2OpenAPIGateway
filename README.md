# Polymas -> OpenAI Compatible Gateway

将 Polymas MLOps 接口转译为 OpenAI 兼容接口。

## 功能

- `POST /v1/chat/completions`
  - 支持非流式
  - 支持流式（SSE）
  - 支持 `response_format` 兼容层：`text` / `json_object` / `json_schema`
- `POST /v1/embeddings`
- `GET /v1/models`
- `GET /api/v1/models`（OpenRouter 兼容模型定价接口）
- 自动获取并缓存 Polymas `access_token`
- 网关 API Key 管理（创建/吊销/列表）
- 按 API Key 统计 token 用量
- 请求追踪与原始请求排障

Token 统计策略：
- 优先使用 Polymas 上游返回的 `usage`
- 上游未返回时，网关会对 chat/embeddings 做本地估算，尽量补齐 `prompt_tokens`、`completion_tokens`、`total_tokens`
- 估算值用于运维统计和排障，不等同于 Polymas 官方计费值

## 环境变量

复制 `.env.example` 并配置：

- `POLYMAS_BASE_URL` 默认 `https://openapi.polymas.com`
- `POLYMAS_APP_ID` Polymas 分配的 appId
- `POLYMAS_APP_KEY` Polymas 分配的 appKey
- `POLYMAS_AUTH_PREFIX` 默认空字符串（即 `Authorization: <token>`）
- `REQUEST_TIMEOUT` 请求超时（秒）
- `SERVER_PORT` 服务端口（默认 `8080`）
- `ADMIN_API_KEY` 管理接口密钥（必填）
- `GATEWAY_DB_PATH` sqlite 文件路径（Docker 推荐 `/app/data/gateway.db`）

## 启动

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn polymas_openai_gateway.main:app --host 0.0.0.0 --port ${SERVER_PORT:-8080}
```

## 示例

### Chat Completions

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-4o",
    "stream": false,
    "messages": [
      {"role": "user", "content": "你好"}
    ]
  }'
```

### Embeddings

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "m3e",
    "input": ["待embedding文本"],
    "version": "base"
  }'
```

### Models

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/v1/models
```

### OpenRouter Models Pricing

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/api/v1/models
```

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/api/v1/models/gpt-4o-mini
```

说明：
- 返回结构兼容 OpenRouter `models` 风格
- 当前默认所有模型价格均为免费：`prompt/completion/image/request = "0"`

注意：`/v1/*` 需要网关 API Key 鉴权，支持如下任一方式：

- `Authorization: Bearer <gateway_api_key>`
- `x-api-key: <gateway_api_key>`

## 管理接口

管理接口都需要请求头：`x-admin-key: <ADMIN_API_KEY>`

### 创建 API Key

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/admin/api-keys \
  -H "x-admin-key: your_admin_key" \
  -H "Content-Type: application/json" \
  -d '{"name":"team-a"}'
```

### 列出 API Key

```bash
curl -s http://127.0.0.1:${SERVER_PORT:-8080}/admin/api-keys \
  -H "x-admin-key: your_admin_key"
```

### 吊销 API Key

```bash
curl -s -X DELETE http://127.0.0.1:${SERVER_PORT:-8080}/admin/api-keys/<key_id> \
  -H "x-admin-key: your_admin_key"
```

### 用量统计

```bash
curl -s "http://127.0.0.1:${SERVER_PORT:-8080}/admin/usage/summary" \
  -H "x-admin-key: your_admin_key"
```

可选查询参数：
- `api_key_id`
- `from_ts`（Unix 秒）
- `to_ts`（Unix 秒）

### 时间序列统计

```bash
curl -s "http://127.0.0.1:${SERVER_PORT:-8080}/admin/usage/timeseries?interval=day" \
  -H "x-admin-key: your_admin_key"
```

`interval` 支持：`day` / `hour`

### 请求追踪

```bash
curl -s "http://127.0.0.1:${SERVER_PORT:-8080}/admin/request-traces?limit=20" \
  -H "x-admin-key: your_admin_key"
```

查看单条追踪：

```bash
curl -s "http://127.0.0.1:${SERVER_PORT:-8080}/admin/request-traces/<request_id>" \
  -H "x-admin-key: your_admin_key"
```

## 前端可视化管理台

打开：

```text
http://127.0.0.1:${SERVER_PORT:-8080}/admin/ui
```

页面功能：
- API Key 可视化管理（创建/列表/吊销）
- 用量卡片与分时趋势图（请求数与 token）
- 对话测试（直接调用 `/v1/chat/completions`）
- 请求追踪列表与详情（查看原始请求、上游请求、原始错误）

## 排障建议

所有 `/v1/*` 响应都会返回请求头 `X-Request-Id`。  
外部项目调用失败时，先记录这个值，再到管理台或 `/admin/request-traces/<request_id>` 查询原始请求和上游返回。

## Docker 启动

```bash
cp .env.example .env
# 编辑 .env，填入 POLYMAS_APP_ID / POLYMAS_APP_KEY
docker compose up -d --build
```

`docker-compose.yml` 已默认挂载 `./data:/app/data` 用于持久化 API Key 和统计数据。

## 映射说明

- OpenAI `input` -> Polymas `textList`
- OpenAI `stream=true` -> Polymas `stream=true`
- Polymas 流式 `message.role/content` -> OpenAI `choices[].delta`
- OpenAI `response_format` 不直接透传给 Polymas，而是转成系统提示词注入 `messages`

`response_format` 说明：
- `text`：不做特殊处理
- `json_object`：强制模型只输出合法 JSON object
- `json_schema`：强制模型按给定 schema 输出 JSON object

注意：
- 这是兼容层，不是 Polymas 原生结构化输出能力
- 结果依赖模型遵循提示词，属于 best-effort 兼容
