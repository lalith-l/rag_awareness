"""Commands: services are started by the shell script, then this process rebuilds the corpus.

`repro` resumes a partial run (ingest + index) when data already exists.
`repro-clean` wipes everything and starts from scratch.
"""

from __future__ import annotations

import argparse
import json
import shutil
from sqlite3 import Connection
import subprocess
import sys
import time

import numpy as np

from awareness.config import Settings
from awareness.corpus import ensure_handbook
from awareness.db import (
    connect,
    count_chunks,
    count_documents,
    get_meta,
    get_meta_int,
    reset_database,
    schema_ready,
    apply_schema,
)
from awareness.embeddings import load_model, tokenizer_for
from awareness.evaluate import evaluate
from awareness.index import build_index, qdrant_client
from awareness.ingest import ingest_handbook
from awareness.org_gen import generate_snapshot, apply_snapshot
from awareness.embeddings import embed_passages


def _free_gib(path: str) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def _services(settings: Settings) -> None:
    script = settings.root / "scripts" / "services.sh"
    subprocess.run(["bash", str(script), "start"], check=True)


def _reembed_changed_chunks(conn: Connection, settings: Settings,
                            model: object, client) -> None:
    """Re-embed only chunks whose text was modified by canary planting.

    Canary-modified chunks contain 'CANARY-' in their text. Upsert new
    vectors to Qdrant for those chunk IDs only. Also update the memmap
    oracle and embedding cache so brute_force_recall stays at 1.0.
    """
    rows = conn.execute(
        """
        SELECT c.id, c.text FROM chunks c
        WHERE c.text LIKE '%CANARY-%'
        """
    ).fetchall()
    if not rows:
        return

    chunk_ids = [int(r[0]) for r in rows]
    texts = [r[1] for r in rows]
    vectors = embed_passages(model, texts)

    from qdrant_client.models import PointStruct
    points = [
        PointStruct(id=cid, vector=v.tolist(),
                    payload={"chunk_id": cid, "canary_modified": True})
        for cid, v in zip(chunk_ids, vectors, strict=True)
    ]
    client.upsert(collection_name=settings.collection, points=points, wait=True)

    # Update memmap oracle (vectors.f32) and ids.npy
    vectors_path = settings.embedding_dir / "vectors.f32"
    ids_path = settings.embedding_dir / "ids.npy"
    if vectors_path.exists() and ids_path.exists():
        memmap = np.memmap(vectors_path, dtype=np.float32, mode="r+", shape=(len(ids), settings.embedding_dim))
        ids_arr = np.load(ids_path)
        for cid, vec in zip(chunk_ids, vectors):
            idx = np.where(ids_arr == cid)[0]
            if len(idx) > 0:
                memmap[idx[0]] = vec
        memmap.flush()

    # Update embedding cache
    from awareness.embed_cache import EmbedCache
    cache = EmbedCache(settings.embedding_dir / "cache", settings.embedding_model, use_query_prefix=False)
    for cid, text, vec in zip(chunk_ids, texts, vectors):
        cache.put(text, vec)

    # Record canary stats separately from baseline.json
    import json as _json
    canary_report = {
        "canary_chunks_reembedded": len(chunk_ids),
        "chunk_ids": chunk_ids,
    }
    path = settings.results_dir / "canary.json"
    path.write_text(_json.dumps(canary_report, indent=2) + "\n")


def _verify_resume_pins(settings: Settings, conn) -> None:
    """On resume, check handbook SHA, model, chunk size and overlap against pins.env."""
    stored_sha = get_meta(conn, "handbook_sha")
    if stored_sha and stored_sha != settings.handbook_sha:
        raise SystemExit(
            f"Resume mismatch: corpus handbook_sha={stored_sha}, pins.env says {settings.handbook_sha}. "
            "Run `make repro-clean` to start over with the new pins."
        )

    stored_model = get_meta(conn, "embedding_model")
    if stored_model and stored_model != settings.embedding_model:
        raise SystemExit(
            f"Resume mismatch: corpus embedding_model={stored_model}, pins.env says {settings.embedding_model}."
        )

    stored_tokens = get_meta_int(conn, "chunk_tokens")
    if stored_tokens is not None and stored_tokens != settings.chunk_tokens:
        raise SystemExit(
            f"Resume mismatch: corpus chunk_tokens={stored_tokens}, pins.env says {settings.chunk_tokens}."
        )

    stored_overlap = get_meta_int(conn, "chunk_overlap")
    if stored_overlap is not None and stored_overlap != settings.chunk_overlap:
        raise SystemExit(
            f"Resume mismatch: corpus chunk_overlap={stored_overlap}, pins.env says {settings.chunk_overlap}."
        )


def _run_pipeline(settings: Settings, sha: str, model, tokenizer, conn, clean: bool) -> dict:
    started = time.perf_counter()

    if clean:
        reset_database(conn, settings)
    else:
        if not schema_ready(conn):
            apply_schema(conn, settings.schema_path)
        else:
            _verify_resume_pins(settings, conn)

    ingest_stats = ingest_handbook(conn, settings, tokenizer, git_sha=sha)
    # Always report actual corpus counts from the database so a resumed run
    # writes the same baseline.json as a clean run.
    real_ingest = {
        "files": ingest_stats["files"],
        "documents": count_documents(conn),
        "chunks": count_chunks(conn),
        "skipped": ingest_stats["skipped"],
        "summaries": int(conn.execute("SELECT count(*) FROM unsafe_summaries").fetchone()[0]),
    }

    # Build index and evaluate BEFORE canary planting, so baseline.json
    # is computed from original text without canaries.
    client = qdrant_client(settings)
    build_index(conn, settings, model, client)
    report = evaluate(conn, client, settings, model)

    # Phase 2: generate org snapshot and plant canaries AFTER baseline eval.
    # Canary text changes modify chunk text; changed chunks are re-embedded.
    org_stats = apply_snapshot(conn, generate_snapshot(conn))
    _reembed_changed_chunks(conn, settings, model, client)

    report["ingest"] = real_ingest
    report["org"] = org_stats
    report["repro_seconds"] = round(time.perf_counter() - started, 3)
    report["disk_free_gib_at_start"] = round(_free_gib(str(settings.root)), 2)
    return report


def _write_report(settings: Settings, report: dict) -> str:
    path = settings.results_dir / "baseline.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    return str(path)


def repro(settings: Settings) -> None:
    free = _free_gib(str(settings.root))
    if free < 3:
        raise SystemExit(f"Only {free:.1f} GiB free. Refusing to fill the disk. Need 3 GiB.")
    print(f"disk free {free:.1f} GiB", flush=True)
    _services(settings)
    sha = ensure_handbook(settings)
    print(f"handbook {sha}", flush=True)
    model = load_model()
    tokenizer = tokenizer_for(model)
    conn = connect(settings)
    try:
        report = _run_pipeline(settings, sha, model, tokenizer, conn, clean=False)
    finally:
        conn.close()
    path = _write_report(settings, report)
    print(f"wrote {path}", flush=True)
    if report["brute_force_recall_at_10"] < 0.99:
        raise SystemExit(
            "Qdrant exact search does not match the numpy oracle. "
            f"brute_force_recall_at_10={report['brute_force_recall_at_10']}"
        )


def repro_clean(settings: Settings) -> None:
    free = _free_gib(str(settings.root))
    if free < 3:
        raise SystemExit(f"Only {free:.1f} GiB free. Refusing to fill the disk. Need 3 GiB.")
    print(f"disk free {free:.1f} GiB", flush=True)
    _services(settings)
    sha = ensure_handbook(settings)
    print(f"handbook {sha}", flush=True)
    model = load_model()
    tokenizer = tokenizer_for(model)
    conn = connect(settings)
    try:
        report = _run_pipeline(settings, sha, model, tokenizer, conn, clean=True)
    finally:
        conn.close()
    path = _write_report(settings, report)
    print(f"wrote {path}", flush=True)
    if report["brute_force_recall_at_10"] < 0.99:
        raise SystemExit(
            "Qdrant exact search does not match the numpy oracle. "
            f"brute_force_recall_at_10={report['brute_force_recall_at_10']}"
        )


def evaluate_only() -> None:
    settings = Settings()
    _services(settings)
    model = load_model()
    tokenizer = tokenizer_for(model)
    conn = connect(settings)
    try:
        client = qdrant_client(settings)
        # Rebuild the index from the current DB state so vectors match
        # the stored text (important after canary planting or other edits).
        build_index(conn, settings, model, client)
        evaluate(conn, client, settings, model)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="awareness")
    parser.add_argument("command", choices=("repro", "repro-clean", "evaluate"))
    args = parser.parse_args(argv)
    if args.command == "repro":
        repro(Settings())
    elif args.command == "repro-clean":
        repro_clean(Settings())
    else:
        evaluate_only()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
