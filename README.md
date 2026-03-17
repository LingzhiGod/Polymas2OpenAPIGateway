# Polymas -> OpenAI Compatible Gateway

将 Polymas MLOps 接口转译为 OpenAI 兼容接口。

## 功能

- `POST /v1/chat/completions`
  - 支持非流式
  - 支持流式（SSE）
- `POST /v1/embeddings`
- `GET /v1/models`
- 自动获取并缓存 Polymas `access_token`
- 网关 API Key 管理（创建/吊销/列表）
- 按 API Key 统计 token 用量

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

## 前端可视化管理台

打开：

```text
http://127.0.0.1:${SERVER_PORT:-8080}/admin/ui
```

页面功能：
- API Key 可视化管理（创建/列表/吊销）
- 用量卡片与分时趋势图（请求数与 token）
- 对话测试（直接调用 `/v1/chat/completions`）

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
