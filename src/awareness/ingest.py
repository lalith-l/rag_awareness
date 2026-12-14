"""Load the pinned handbook into Postgres. Full page text is not stored twice: chunks are the text."""

from __future__ import annotations

from pathlib import Path

from psycopg import Connection

from awareness.chunking import chunk_body, prepare_markdown
from awareness.chunking import Tokenizer
from awareness.config import Settings
from awareness.db import set_meta


def iter_markdown(root: Path) -> list[Path]:
    files = [path for path in root.rglob("*.md") if path.is_file()]
    files.sort()
    return files


def _summary(text: str, words: int = 80) -> str:
    return " ".join(text.split()[:words])


def ingest_handbook(
    conn: Connection,
    settings: Settings,
    tokenizer: Tokenizer,
    *,
    git_sha: str,
) -> dict[str, int]:
    files = iter_markdown(settings.handbook_md)
    if not files:
        raise SystemExit(f"No markdown under {settings.handbook_md}")

    documents = 0
    chunks = 0
    skipped = 0
    summaries = 0

    with conn.cursor() as cur:
        for index, path in enumerate(files, start=1):
            raw = path.read_text(encoding="utf-8", errors="replace")
            title, body = prepare_markdown(raw)
            relative = str(path.relative_to(settings.handbook_dir))
            if not title:
                title = path.stem
            drafts = chunk_body(
                body,
                tokenizer,
                size=settings.chunk_tokens,
                overlap=settings.chunk_overlap,
            )
            if not drafts:
                skipped += 1
                continue
            word_count = sum(len(draft.text.split()) for draft in drafts)
            cur.execute(
                """
                INSERT INTO documents (source_path, title, git_sha, word_count)
                VALUES (%s, %s, %s, %s)
                RETURNING id
                """,
                (relative, title, git_sha, word_count),
            )
            document_id = cur.fetchone()[0]
            documents += 1
            cur.executemany(
                """
                INSERT INTO chunks (document_id, ordinal, heading, text, token_count)
                VALUES (%s, %s, %s, %s, %s)
                """,
                [
                    (document_id, ordinal, draft.heading, draft.text, draft.token_count)
                    for ordinal, draft in enumerate(drafts)
                ],
            )
            chunks += len(drafts)
            cur.execute(
                """
                INSERT INTO unsafe_summaries (source_path, summary_text)
                VALUES (%s, %s)
                """,
                (relative, _summary(drafts[0].text)),
            )
            summaries += 1
            if index % 500 == 0:
                print(f"ingest {index}/{len(files)} files, {chunks} chunks", flush=True)

    set_meta(conn, "handbook_sha", git_sha)
    set_meta(conn, "document_count", str(documents))
    set_meta(conn, "chunk_count", str(chunks))
    conn.commit()
    print(
        f"ingest done documents={documents} chunks={chunks} skipped={skipped} summaries={summaries}",
        flush=True,
    )
    return {
        "files": len(files),
        "documents": documents,
        "chunks": chunks,
        "skipped": skipped,
        "summaries": summaries,
    }
