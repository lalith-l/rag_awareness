"""Commands: services are started by the shell script, then this process rebuilds the corpus."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time

from awareness.config import Settings
from awareness.corpus import ensure_handbook
from awareness.db import connect, reset_database
from awareness.embeddings import load_model, tokenizer_for
from awareness.evaluate import evaluate
from awareness.index import build_index, qdrant_client
from awareness.ingest import ingest_handbook


def _free_gib(path: str) -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def _services(settings: Settings) -> None:
    script = settings.root / "scripts" / "services.sh"
    subprocess.run(["bash", str(script), "start"], check=True)


def repro() -> None:
    settings = Settings()
    free = _free_gib(str(settings.root))
    if free < 3:
        raise SystemExit(f"Only {free:.1f} GiB free. Refusing to fill the disk. Need 3 GiB.")
    print(f"disk free {free:.1f} GiB", flush=True)
    _services(settings)
    started = time.perf_counter()
    sha = ensure_handbook(settings)
    print(f"handbook {sha}", flush=True)
    model = load_model()
    tokenizer = tokenizer_for(model)
    conn = connect(settings)
    try:
        reset_database(conn, settings)
        ingest_stats = ingest_handbook(conn, settings, tokenizer, git_sha=sha)
        client = qdrant_client(settings)
        build_index(conn, settings, model, client)
        report = evaluate(conn, client, settings, model)
    finally:
        conn.close()
    report["ingest"] = ingest_stats
    report["repro_seconds"] = round(time.perf_counter() - started, 3)
    report["disk_free_gib_at_start"] = round(free, 2)
    path = settings.results_dir / "baseline.json"
    import json

    path.write_text(json.dumps(report, indent=2) + "\n")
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
    conn = connect(settings)
    try:
        client = qdrant_client(settings)
        evaluate(conn, client, settings, model)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="awareness")
    parser.add_argument("command", choices=("repro", "evaluate"))
    args = parser.parse_args(argv)
    if args.command == "repro":
        repro()
    else:
        evaluate_only()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
