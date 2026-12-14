#!/bin/bash
# Native Postgres and Qdrant. No Docker.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "$ROOT/config/pins.env"

PG_DATA="/opt/homebrew/var/postgresql@16"
PG_CTL="/opt/homebrew/opt/postgresql@16/bin/pg_ctl"
QDRANT_BIN="$ROOT/var/bin/qdrant"
QDRANT_LOG="$ROOT/var/qdrant.log"
QDRANT_PID="$ROOT/var/qdrant.pid"
STORAGE="$ROOT/var/qdrant/storage"

free_gib() {
  df -g "$ROOT" | awk 'NR==2 {print $4}'
}

start_postgres() {
  if pg_isready -q; then
    echo "postgres already listening"
    return
  fi
  if [[ ! -x "$PG_CTL" ]]; then
    echo "PostgreSQL 16 is not installed. Install it with: brew install postgresql@16" >&2
    exit 1
  fi
  mkdir -p "$ROOT/var"
  "$PG_CTL" -D "$PG_DATA" -l "$ROOT/var/postgres.log" start
  for _ in $(seq 1 50); do
    if pg_isready -q; then
      echo "postgres started"
      return
    fi
    sleep 0.2
  done
  echo "postgres did not become ready. See var/postgres.log" >&2
  exit 1
}

ensure_database() {
  if psql -d postgres -tAc "SELECT 1 FROM pg_database WHERE datname='${POSTGRES_DB}'" | grep -q 1; then
    echo "database ${POSTGRES_DB} exists"
    return
  fi
  createdb "$POSTGRES_DB"
  echo "created database ${POSTGRES_DB}"
}

install_qdrant() {
  if [[ -x "$QDRANT_BIN" && -f "$QDRANT_BIN.sha256" ]]; then
    if [[ "$(cat "$QDRANT_BIN.sha256")" == "$QDRANT_SHA256_ARM64" ]]; then
      echo "qdrant ${QDRANT_VERSION} already installed"
      return
    fi
  fi
  local free
  free="$(free_gib)"
  if [[ "$free" -lt 3 ]]; then
    echo "Only ${free} GiB free. Refusing to download Qdrant." >&2
    exit 1
  fi
  mkdir -p "$ROOT/var/bin"
  local tmp
  tmp="$(mktemp)"
  echo "downloading qdrant ${QDRANT_VERSION}"
  curl -fsSL -o "$tmp" "$QDRANT_URL"
  echo "${QDRANT_SHA256_ARM64}  ${tmp}" | shasum -a 256 -c -
  tar -xzf "$tmp" -C "$ROOT/var/bin"
  rm -f "$tmp"
  if [[ ! -x "$QDRANT_BIN" ]]; then
    local found
    found="$(find "$ROOT/var/bin" -type f -name qdrant | head -1)"
    if [[ -z "$found" ]]; then
      echo "Qdrant archive did not contain a qdrant binary" >&2
      exit 1
    fi
    mv "$found" "$QDRANT_BIN"
    chmod +x "$QDRANT_BIN"
  fi
  echo "$QDRANT_SHA256_ARM64" > "$QDRANT_BIN.sha256"
  echo "installed qdrant ${QDRANT_VERSION}"
}

qdrant_ready() {
  curl -sf "http://127.0.0.1:${QDRANT_HTTP_PORT}/readyz" >/dev/null 2>&1
}

start_qdrant() {
  install_qdrant
  if qdrant_ready; then
    echo "qdrant already listening on ${QDRANT_HTTP_PORT}"
    return
  fi
  mkdir -p "$STORAGE"
  # setsid so Qdrant survives after this script exits. Two workers: this Mac has 8 GB.
  perl -MPOSIX -e 'POSIX::setsid(); exec @ARGV or die $!' \
    env \
    QDRANT__SERVICE__HTTP_PORT="$QDRANT_HTTP_PORT" \
    QDRANT__SERVICE__GRPC_PORT="$QDRANT_GRPC_PORT" \
    QDRANT__SERVICE__MAX_WORKERS=2 \
    QDRANT__STORAGE__STORAGE_PATH="$STORAGE" \
    QDRANT__TELEMETRY_DISABLED=true \
    "$QDRANT_BIN" >>"$QDRANT_LOG" 2>&1 &
  echo $! >"$QDRANT_PID"
  for _ in $(seq 1 60); do
    if qdrant_ready; then
      echo "qdrant started pid $(cat "$QDRANT_PID")"
      return
    fi
    sleep 1
  done
  echo "qdrant did not become ready. Last log lines:" >&2
  tail -n 40 "$QDRANT_LOG" >&2 || true
  exit 1
}

case "${1:-start}" in
  start)
    start_postgres
    ensure_database
    start_qdrant
    ;;
  *)
    echo "usage: scripts/services.sh start" >&2
    exit 1
    ;;
esac
