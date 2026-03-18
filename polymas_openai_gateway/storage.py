import hashlib
import json
import secrets
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional


class GatewayDB:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_hash TEXT UNIQUE NOT NULL,
                    created_at INTEGER NOT NULL,
                    revoked_at INTEGER
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS usage_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT,
                    api_key_id TEXT,
                    endpoint TEXT NOT NULL,
                    model TEXT,
                    prompt_tokens INTEGER,
                    completion_tokens INTEGER,
                    total_tokens INTEGER,
                    usage_source TEXT,
                    request_count INTEGER NOT NULL DEFAULT 1,
                    success INTEGER NOT NULL DEFAULT 1,
                    upstream_status INTEGER,
                    created_at INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_traces (
                    request_id TEXT PRIMARY KEY,
                    api_key_id TEXT,
                    method TEXT NOT NULL,
                    path TEXT NOT NULL,
                    model TEXT,
                    client_ip TEXT,
                    request_headers TEXT,
                    request_body TEXT,
                    upstream_request_body TEXT,
                    response_status INTEGER,
                    upstream_status INTEGER,
                    success INTEGER,
                    error_message TEXT,
                    response_body TEXT,
                    upstream_response_body TEXT,
                    created_at INTEGER NOT NULL,
                    completed_at INTEGER
                )
                """
            )
            self._ensure_column(conn, "usage_logs", "request_id", "TEXT")
            self._ensure_column(conn, "usage_logs", "usage_source", "TEXT")
            conn.commit()

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column: str, column_sql: str) -> None:
        cols = conn.execute(f"PRAGMA table_info({table})").fetchall()
        existing = {row["name"] for row in cols}
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_sql}")

    @staticmethod
    def _hash_key(raw_key: str) -> str:
        return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    def create_api_key(self, name: str) -> Dict[str, Any]:
        key_id = f"key_{uuid.uuid4().hex}"
        raw_key = f"sk-gw-{secrets.token_urlsafe(32)}"
        key_hash = self._hash_key(raw_key)
        created_at = int(time.time())
        with self._lock, self._conn() as conn:
            conn.execute(
                "INSERT INTO api_keys (id, name, key_hash, created_at, revoked_at) VALUES (?, ?, ?, ?, NULL)",
                (key_id, name, key_hash, created_at),
            )
            conn.commit()
        return {
            "id": key_id,
            "name": name,
            "key": raw_key,
            "created_at": created_at,
        }

    def list_api_keys(self) -> List[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            rows = conn.execute(
                "SELECT id, name, created_at, revoked_at FROM api_keys ORDER BY created_at DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def revoke_api_key(self, key_id: str) -> bool:
        revoked_at = int(time.time())
        with self._lock, self._conn() as conn:
            cur = conn.execute(
                "UPDATE api_keys SET revoked_at = ? WHERE id = ? AND revoked_at IS NULL",
                (revoked_at, key_id),
            )
            conn.commit()
        return cur.rowcount > 0

    def get_active_key_id(self, raw_key: str) -> Optional[str]:
        key_hash = self._hash_key(raw_key)
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT id FROM api_keys WHERE key_hash = ? AND revoked_at IS NULL",
                (key_hash,),
            ).fetchone()
        if not row:
            return None
        return row["id"]

    def log_usage(
        self,
        *,
        request_id: Optional[str],
        api_key_id: Optional[str],
        endpoint: str,
        model: Optional[str],
        prompt_tokens: Optional[int],
        completion_tokens: Optional[int],
        total_tokens: Optional[int],
        usage_source: Optional[str],
        request_count: int,
        success: bool,
        upstream_status: Optional[int],
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT INTO usage_logs
                (request_id, api_key_id, endpoint, model, prompt_tokens, completion_tokens, total_tokens, usage_source, request_count, success, upstream_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    api_key_id,
                    endpoint,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    usage_source,
                    request_count,
                    1 if success else 0,
                    upstream_status,
                    int(time.time()),
                ),
            )
            conn.commit()

    def start_request_trace(
        self,
        *,
        request_id: str,
        api_key_id: Optional[str],
        method: str,
        path: str,
        model: Optional[str],
        client_ip: Optional[str],
        request_headers: Optional[Dict[str, Any]],
        request_body: Optional[Dict[str, Any]],
        upstream_request_body: Optional[Dict[str, Any]],
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO request_traces
                (request_id, api_key_id, method, path, model, client_ip, request_headers, request_body, upstream_request_body, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    api_key_id,
                    method,
                    path,
                    model,
                    client_ip,
                    json.dumps(request_headers, ensure_ascii=False) if request_headers is not None else None,
                    json.dumps(request_body, ensure_ascii=False) if request_body is not None else None,
                    json.dumps(upstream_request_body, ensure_ascii=False) if upstream_request_body is not None else None,
                    int(time.time()),
                ),
            )
            conn.commit()

    def finish_request_trace(
        self,
        *,
        request_id: str,
        response_status: int,
        upstream_status: Optional[int],
        success: bool,
        error_message: Optional[str],
        response_body: Optional[Dict[str, Any]],
        upstream_response_body: Optional[Any],
    ) -> None:
        with self._lock, self._conn() as conn:
            conn.execute(
                """
                UPDATE request_traces
                SET response_status = ?,
                    upstream_status = ?,
                    success = ?,
                    error_message = ?,
                    response_body = ?,
                    upstream_response_body = ?,
                    completed_at = ?
                WHERE request_id = ?
                """,
                (
                    response_status,
                    upstream_status,
                    1 if success else 0,
                    error_message,
                    json.dumps(response_body, ensure_ascii=False) if response_body is not None else None,
                    json.dumps(upstream_response_body, ensure_ascii=False)
                    if upstream_response_body is not None
                    else None,
                    int(time.time()),
                    request_id,
                ),
            )
            conn.commit()

    def list_request_traces(
        self,
        *,
        api_key_id: Optional[str],
        request_id: Optional[str],
        limit: int,
    ) -> List[Dict[str, Any]]:
        where = ["1=1"]
        params: List[Any] = []
        if api_key_id:
            where.append("api_key_id = ?")
            params.append(api_key_id)
        if request_id:
            where.append("request_id = ?")
            params.append(request_id)
        params.append(limit)
        where_sql = " AND ".join(where)

        with self._lock, self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT request_id, api_key_id, method, path, model, client_ip, response_status, upstream_status,
                       success, error_message, created_at, completed_at
                FROM request_traces
                WHERE {where_sql}
                ORDER BY created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def get_request_trace(self, request_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._conn() as conn:
            row = conn.execute(
                """
                SELECT request_id, api_key_id, method, path, model, client_ip, request_headers,
                       request_body, upstream_request_body, response_status, upstream_status,
                       success, error_message, response_body, upstream_response_body, created_at, completed_at
                FROM request_traces
                WHERE request_id = ?
                """,
                (request_id,),
            ).fetchone()
        if not row:
            return None
        result = dict(row)
        for key in ["request_headers", "request_body", "upstream_request_body", "response_body", "upstream_response_body"]:
            if result.get(key):
                try:
                    result[key] = json.loads(result[key])
                except Exception:
                    pass
        return result

    def usage_summary(
        self,
        *,
        api_key_id: Optional[str],
        from_ts: Optional[int],
        to_ts: Optional[int],
    ) -> Dict[str, Any]:
        where = ["1=1"]
        params: List[Any] = []
        if api_key_id:
            where.append("api_key_id = ?")
            params.append(api_key_id)
        if from_ts:
            where.append("created_at >= ?")
            params.append(from_ts)
        if to_ts:
            where.append("created_at <= ?")
            params.append(to_ts)
        where_sql = " AND ".join(where)

        with self._lock, self._conn() as conn:
            total_row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS requests,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failed_requests,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM usage_logs
                WHERE {where_sql}
                """,
                params,
            ).fetchone()

            by_key_rows = conn.execute(
                f"""
                SELECT
                    api_key_id,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM usage_logs
                WHERE {where_sql}
                GROUP BY api_key_id
                ORDER BY total_tokens DESC
                """,
                params,
            ).fetchall()

            by_model_rows = conn.execute(
                f"""
                SELECT
                    model,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM usage_logs
                WHERE {where_sql}
                GROUP BY model
                ORDER BY total_tokens DESC
                """,
                params,
            ).fetchall()

        return {
            "total": dict(total_row) if total_row else {},
            "by_api_key": [dict(r) for r in by_key_rows],
            "by_model": [dict(r) for r in by_model_rows],
        }

    def usage_timeseries(
        self,
        *,
        interval: str,
        api_key_id: Optional[str],
        from_ts: Optional[int],
        to_ts: Optional[int],
    ) -> Dict[str, Any]:
        if interval not in {"hour", "day"}:
            raise ValueError("interval must be `hour` or `day`")

        if interval == "hour":
            bucket_expr = "strftime('%Y-%m-%d %H:00:00', created_at, 'unixepoch')"
        else:
            bucket_expr = "strftime('%Y-%m-%d', created_at, 'unixepoch')"

        where = ["1=1"]
        params: List[Any] = []
        if api_key_id:
            where.append("api_key_id = ?")
            params.append(api_key_id)
        if from_ts:
            where.append("created_at >= ?")
            params.append(from_ts)
        if to_ts:
            where.append("created_at <= ?")
            params.append(to_ts)
        where_sql = " AND ".join(where)

        with self._lock, self._conn() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    {bucket_expr} AS bucket,
                    COUNT(*) AS requests,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                    COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                    SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) AS successful_requests,
                    SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) AS failed_requests
                FROM usage_logs
                WHERE {where_sql}
                GROUP BY bucket
                ORDER BY bucket ASC
                """,
                params,
            ).fetchall()

        return {"interval": interval, "points": [dict(r) for r in rows]}
