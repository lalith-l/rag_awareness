# ADR 0001: Native services, no Docker

Status: accepted
Date: 2026-12-15

## Context

The Mac is an M1 with 8 GB of RAM and about 10 GB free. A Compose stack of Postgres, Qdrant, SpiceDB, Valkey, and a model server would spend that disk on images before the corpus exists.

Postgres 16.15 is already installed from Homebrew and listening on `127.0.0.1:5432`. The only extra database this project creates is `awareness`. Other local databases are left alone.

## Decision

Run Postgres via Homebrew and Qdrant 1.20.3 from the official `aarch64-apple-darwin` tarball, checksum pinned in `config/pins.env`. Store Qdrant data in `var/qdrant`. Do not install Docker. Do not install Ollama or a multi-gigabyte weight file in Phase 1.

Embeddings use `fastembed` (ONNX Runtime) and `BAAI/bge-small-en-v1.5`. PyTorch is not a dependency.

## Consequences

`scripts/services.sh start` is the service entrypoint. Versions are not “whatever Homebrew last upgraded” for Qdrant; the binary checksum is checked. Postgres stays on the Homebrew formula the machine already has (16.15).

SpiceDB and Valkey are not installed in Phase 1. They are still the choices for later phases, also as native binaries, not containers.

If free space drops below 3 GiB, the rebuild stops.
