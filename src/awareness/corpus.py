"""The handbook checkout is pinned. A later main commit is a different experiment."""

from __future__ import annotations

import subprocess
from pathlib import Path

from awareness.config import Settings


def handbook_sha(directory: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def ensure_handbook(settings: Settings) -> str:
    directory = settings.handbook_dir
    pinned = settings.handbook_sha
    markdown = settings.handbook_md
    if directory.joinpath(".git").exists() and markdown.exists():
        current = handbook_sha(directory)
        if current != pinned:
            raise SystemExit(
                f"Handbook checkout is {current}, pinned SHA is {pinned}. "
                "Delete data/handbook and run again. Do not silently move the corpus."
            )
        return current

    directory.parent.mkdir(parents=True, exist_ok=True)
    remote = settings.pins["HANDBOOK_REMOTE"]
    subprocess.run(
        [
            "git",
            "clone",
            "--depth",
            "1",
            "--filter=blob:none",
            "--sparse",
            remote,
            str(directory),
        ],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(directory), "sparse-checkout", "set", "content/handbook"],
        check=True,
    )
    current = handbook_sha(directory)
    if current != pinned:
        fetch = subprocess.run(
            ["git", "-C", str(directory), "fetch", "--depth", "1", "origin", pinned],
            capture_output=True,
            text=True,
        )
        if fetch.returncode != 0:
            raise SystemExit(
                f"Cloned handbook {current}, need pinned {pinned}, and fetch failed:\n{fetch.stderr}"
            )
        subprocess.run(["git", "-C", str(directory), "checkout", pinned], check=True)
        current = handbook_sha(directory)
    if current != pinned:
        raise SystemExit(f"Handbook SHA is {current}, expected {pinned}")
    return current
