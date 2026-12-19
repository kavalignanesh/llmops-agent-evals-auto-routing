"""SQLite request metadata storage. Prompts and completions are never persisted."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .schemas import UsageSummary


class SQLiteUsageStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS request_logs (
                    request_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('success', 'error')),
                    error_type TEXT,
                    created_at TEXT NOT NULL,
                    route TEXT NOT NULL DEFAULT 'direct',
                    route_reason TEXT NOT NULL DEFAULT 'single-provider request',
                    fallback_used INTEGER NOT NULL DEFAULT 0,
                    retry_count INTEGER NOT NULL DEFAULT 0,
                    cache_hit INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            columns = {row[1] for row in connection.execute("PRAGMA table_info(request_logs)")}
            migrations = {
                "route": "TEXT NOT NULL DEFAULT 'direct'",
                "route_reason": "TEXT NOT NULL DEFAULT 'single-provider request'",
                "fallback_used": "INTEGER NOT NULL DEFAULT 0",
                "retry_count": "INTEGER NOT NULL DEFAULT 0",
                "cache_hit": "INTEGER NOT NULL DEFAULT 0",
            }
            for column, definition in migrations.items():
                if column not in columns:
                    connection.execute(f"ALTER TABLE request_logs ADD COLUMN {column} {definition}")

    def record(
        self,
        *,
        request_id: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        estimated_cost_usd: float,
        latency_ms: float,
        status: str,
        error_type: str | None,
        created_at: str,
        route: str = "direct",
        route_reason: str = "single-provider request",
        fallback_used: bool = False,
        retry_count: int = 0,
        cache_hit: bool = False,
    ) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO request_logs (
                    request_id, model, input_tokens, output_tokens,
                    estimated_cost_usd, latency_ms, status, error_type, created_at,
                    route, route_reason, fallback_used, retry_count, cache_hit
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request_id,
                    model,
                    input_tokens,
                    output_tokens,
                    estimated_cost_usd,
                    latency_ms,
                    status,
                    error_type,
                    created_at,
                    route,
                    route_reason,
                    int(fallback_used),
                    retry_count,
                    int(cache_hit),
                ),
            )

    def summary(self) -> UsageSummary:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT
                    COUNT(*) AS request_count,
                    COALESCE(SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END), 0) AS success_count,
                    COALESCE(SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END), 0) AS error_count,
                    COALESCE(SUM(input_tokens + output_tokens), 0) AS total_tokens,
                    COALESCE(SUM(estimated_cost_usd), 0.0) AS estimated_cost_usd,
                    COALESCE(AVG(latency_ms), 0.0) AS average_latency_ms,
                    COALESCE(SUM(fallback_used), 0) AS fallback_count,
                    COALESCE(SUM(retry_count), 0) AS retry_count,
                    COALESCE(SUM(cache_hit), 0) AS cache_count
                FROM request_logs
                """
            ).fetchone()
        return UsageSummary(
            request_count=row[0],
            success_count=row[1],
            error_count=row[2],
            total_tokens=row[3],
            estimated_cost_usd=round(row[4], 10),
            average_latency_ms=round(row[5], 3),
            fallback_count=row[6],
            retry_count=row[7],
            cache_count=row[8],
        )
