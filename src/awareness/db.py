"""Postgres access. The awareness database is the only one this code touches."""

from __future__ import annotations

from pathlib import Path

import psycopg
from psycopg import Connection

from awareness.config import Settings


def connect(settings: Settings | None = None) -> Connection:
    settings = settings or Settings()
    return psycopg.connect(f"dbname={settings.database}", autocommit=False)


def schema_ready(conn: Connection) -> bool:
    row = conn.execute("SELECT to_regclass('public.chunks')").fetchone()
    return row is not None and row[0] is not None


def _statements(sql: str) -> list[str]:
    statements: list[str] = []
    for piece in sql.split(";"):
        lines = [line for line in piece.splitlines() if not line.strip().startswith("--")]
        text = "\n".join(lines).strip()
        if text:
            statements.append(text)
    return statements


def apply_schema(conn: Connection, schema_path: Path) -> None:
    for statement in _statements(schema_path.read_text()):
        conn.execute(statement)
    conn.commit()


def ensure_schema(conn: Connection, settings: Settings) -> None:
    if schema_ready(conn):
        return
    apply_schema(conn, settings.schema_path)


def reset_database(conn: Connection, settings: Settings) -> None:
    conn.execute("DROP SCHEMA IF EXISTS public CASCADE")
    conn.execute("CREATE SCHEMA public")
    for statement in _statements(settings.schema_path.read_text()):
        conn.execute(statement)
    conn.commit()


def count_documents(conn: Connection) -> int:
    row = conn.execute("SELECT count(*) FROM documents").fetchone()
    return int(row[0]) if row else 0


def count_chunks(conn: Connection) -> int:
    row = conn.execute("SELECT count(*) FROM chunks").fetchone()
    return int(row[0]) if row else 0


def get_meta_int(conn: Connection, key: str) -> int | None:
    row = conn.execute("SELECT value FROM corpus_meta WHERE key = %s", (key,)).fetchone()
    return None if row is None else int(row[0])


def set_meta(conn: Connection, key: str, value: str) -> None:
    conn.execute(
        """
        INSERT INTO corpus_meta (key, value)
        VALUES (%s, %s)
        ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value
        """,
        (key, value),
    )


def get_meta(conn: Connection, key: str) -> str | None:
    row = conn.execute("SELECT value FROM corpus_meta WHERE key = %s", (key,)).fetchone()
    return None if row is None else str(row[0])
