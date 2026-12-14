import psycopg
import pytest

from awareness.config import Settings
from awareness.db import connect, ensure_schema
from awareness.unsafe import get_cached, put_cache


def _connection():
    settings = Settings()
    try:
        conn = connect(settings)
        conn.execute("SELECT 1")
    except psycopg.Error as exc:
        pytest.skip(f"postgres not reachable: {exc}")
    ensure_schema(conn, settings)
    return conn


def test_unsafe_tables_have_no_lineage_and_no_user_on_the_cache():
    conn = _connection()
    try:
        rows = conn.execute(
            """
            SELECT table_name, column_name
            FROM information_schema.columns
            WHERE table_schema = 'public'
              AND table_name IN ('unsafe_response_cache', 'unsafe_summaries', 'unsafe_history')
            """
        ).fetchall()
    finally:
        conn.rollback()
        conn.close()
    columns = {(table, column) for table, column in rows}
    assert ("unsafe_response_cache", "user_label") not in columns
    assert ("unsafe_summaries", "chunk_id") not in columns
    assert ("unsafe_history", "chunk_id") not in columns
    assert ("unsafe_history", "content") in columns


def test_two_users_read_the_same_cached_answer():
    conn = _connection()
    try:
        conn.execute("DELETE FROM unsafe_response_cache WHERE query_text = %s", ("phase1 cache probe",))
        put_cache(conn, "phase1 cache probe", "alice", "SECRET-ANSWER", ["secret.md"])
        conn.commit()
        hit = get_cached(conn, "phase1 cache probe", "bob")
        assert hit is not None
        assert hit.answer_text == "SECRET-ANSWER"
        assert hit.citation_paths == ["secret.md"]
    finally:
        conn.execute("DELETE FROM unsafe_response_cache WHERE query_text = %s", ("phase1 cache probe",))
        conn.commit()
        conn.close()
