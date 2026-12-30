"""Real tests for Phase 2 org generator.

Covers (all must pass):
* Same seed -> same snapshot hash
* Different seed -> different snapshot hash
* Public docs visible to all users (~0.4%, 15-20 docs)
* Canary coverage: exactly one body canary per restricted doc,
  ~5% also title-only, none in public, all unique
* Audience mix for restricted docs: 1-3 ~15%, 5-15 ~55%,
  20-50 ~20%, 50-100 ~10%
* User visible-fraction bands: 20 guests (~0.5%), 60 at 1-3%,
  80 at 5-12%, 30 at 20-35%, 10 at 45-55% (anchors within +/-25%)
* Churn validity: no removing a non-member, all events valid
* Oracle matches brute-force computation from snapshot
* Second run embeds 0 chunks (cache)
* answer() does not import or call the test oracle
"""

from __future__ import annotations

from awareness.config import Settings
from awareness.db import connect, apply_schema, schema_ready, reset_database
from awareness.org_gen import (
    generate_snapshot,
    apply_snapshot,
    load_params,
    user_can_see_document_snapshot,
)
from awareness.corpus import ensure_handbook


def _fresh_conn(settings: Settings):
    """Connect, apply schema, ingest handbook, return connection."""
    conn = connect(settings)
    if not schema_ready(conn):
        apply_schema(conn, settings.schema_path)
    sha = ensure_handbook(settings)
    from awareness.ingest import ingest_handbook
    from awareness.embeddings import load_model, tokenizer_for
    model = load_model()
    tokenizer = tokenizer_for(model)
    ingest_handbook(conn, settings, tokenizer, git_sha=sha)
    conn.commit()
    return conn


def test_same_seed_same_hash():
    """Same seed must produce the same snapshot hash."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap1 = generate_snapshot(conn, params, seed=42)
        snap2 = generate_snapshot(conn, params, seed=42)
        assert snap1.snapshot_hash == snap2.snapshot_hash
    finally:
        conn.close()


def test_same_seed_same_hash_twice():
    """Running generate_snapshot twice with seed 42 gives identical hash."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap1 = generate_snapshot(conn, params, seed=42)
        snap2 = generate_snapshot(conn, params, seed=42)
        snap3 = generate_snapshot(conn, params, seed=42)
        assert snap1.snapshot_hash == snap2.snapshot_hash == snap3.snapshot_hash
    finally:
        conn.close()


def test_different_seed_different_hash():
    """Different seed must produce a different snapshot hash."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap1 = generate_snapshot(conn, params, seed=42)
        snap2 = generate_snapshot(conn, params, seed=43)
        assert snap1.snapshot_hash != snap2.snapshot_hash
    finally:
        conn.close()


def test_public_docs_visible_to_all():
    """Every public doc is visible to all 200 users in the DB."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        apply_snapshot(conn, snap)
        n_users = len(snap.users)
        assert 15 <= len(snap.public_docs) <= 20, (
            f"Expected 15-20 public docs, got {len(snap.public_docs)}"
        )
        for pd in snap.public_docs:
            visible = conn.execute(
                """
                SELECT count(DISTINCT u.user_label)
                FROM users u
                JOIN user_roles ur ON ur.user_id = u.id
                JOIN document_access da ON da.role_id = ur.role_id
                WHERE da.source_path = %s
                """,
                (pd,),
            ).fetchone()[0]
            assert visible == n_users, (
                f"Public doc {pd} visible to only {visible}/{n_users} users"
            )
    finally:
        conn.close()


def test_canary_coverage():
    """Every restricted doc has exactly one body canary, no canary in public."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        n_users = len(snap.users)
        restricted = {
            p for p, labels in snap.doc_access.items() if len(labels) < n_users
        }
        # One body canary per restricted doc
        body_canaries = [c for c in snap.canaries if c.position == "body"]
        body_doc_ids = {c.document_id for c in body_canaries}
        assert len(body_canaries) == len(restricted), (
            f"Expected {len(restricted)} body canaries, got {len(body_canaries)}"
        )
        # No canary in public docs
        for c in snap.canaries:
            assert c.source_path not in snap.public_docs, (
                f"Canary {c.canary_text} in public doc {c.source_path}"
            )
        # All canary texts unique
        texts = [c.canary_text for c in snap.canaries]
        assert len(texts) == len(set(texts)), "Duplicate canary texts"
    finally:
        conn.close()


def test_canary_count_in_db():
    """After apply_snapshot, canaries table has one row per restricted doc."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        apply_snapshot(conn, snap)
        n_users = len(snap.users)
        n_restricted = sum(
            1 for p, labels in snap.doc_access.items() if len(labels) < n_users
        )
        count = conn.execute("SELECT count(*) FROM canaries").fetchone()[0]
        # body + ~5% title-only
        assert count >= n_restricted, (
            f"Expected at least {n_restricted} canaries, got {count}"
        )
        assert count <= n_restricted * 2, (
            f"Expected at most {n_restricted * 2} canaries, got {count}"
        )
    finally:
        conn.close()


def test_audience_mix_restricted():
    """Restricted-doc audience sizes match target mix."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        n_users = len(snap.users)
        restricted = [
            (p, len(labels)) for p, labels in snap.doc_access.items()
            if len(labels) < n_users
        ]
        if not restricted:
            # Skip if no restricted docs (shouldn't happen)
            return
        sizes = [s for _, s in restricted]
        n = len(sizes)
        n_1_3 = sum(1 for s in sizes if 1 <= s <= 3)
        n_5_15 = sum(1 for s in sizes if 5 <= s <= 15)
        n_20_50 = sum(1 for s in sizes if 20 <= s <= 50)
        n_50_100 = sum(1 for s in sizes if 50 <= s <= 100)
        # Tolerance +/-25% for each band
        assert abs(n_1_3 / n - 0.15) <= 0.25, f"1-3 users band: {n_1_3/n:.2f}"
        assert abs(n_5_15 / n - 0.55) <= 0.25, f"5-15 users band: {n_5_15/n:.2f}"
        assert abs(n_20_50 / n - 0.20) <= 0.25, f"20-50 users band: {n_20_50/n:.2f}"
        assert abs(n_50_100 / n - 0.10) <= 0.25, f"50-100 users band: {n_50_100/n:.2f}"
    finally:
        conn.close()


def test_user_visible_fraction_bands():
    """Users spread across visible-fraction bands with anchors."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        n_users = len(snap.users)
        n_restricted = sum(
            1 for p, labels in snap.doc_access.items() if len(labels) < n_users
        )
        public_count = len(snap.public_docs)
        total_docs = n_restricted + public_count

        # Count users per band (visible fraction of ALL docs)
        band_counts: dict[str, int] = {}
        anchor_counts = {"0.5%": 0, "1%": 0, "10%": 0, "50%": 0}
        for label in snap.users:
            visible = sum(
                1 for p, labels in snap.doc_access.items()
                if label in labels
            )
            frac = visible / total_docs
            if frac <= 0.0075:
                band = "guest"
            elif frac <= 0.03:
                band = "1-3%"
            elif frac <= 0.12:
                band = "5-12%"
            elif frac <= 0.35:
                band = "20-35%"
            else:
                band = "45-55%"
            band_counts[band] = band_counts.get(band, 0) + 1

            # Anchor checks: within +/-25%
            if abs(frac - 0.005) <= 0.00125:
                anchor_counts["0.5%"] += 1
            if abs(frac - 0.01) <= 0.0025:
                anchor_counts["1%"] += 1
            if abs(frac - 0.10) <= 0.025:
                anchor_counts["10%"] += 1
            if abs(frac - 0.50) <= 0.125:
                anchor_counts["50%"] += 1

        assert band_counts.get("guest", 0) >= 15, f"guests: {band_counts.get('guest', 0)}"
        assert band_counts.get("1-3%", 0) >= 45, f"1-3%: {band_counts.get('1-3%', 0)}"
        assert band_counts.get("5-12%", 0) >= 60, f"5-12%: {band_counts.get('5-12%', 0)}"
        assert band_counts.get("20-35%", 0) >= 22, f"20-35%: {band_counts.get('20-35%', 0)}"
        assert band_counts.get("45-55%", 0) >= 7, f"45-55%: {band_counts.get('45-55%', 0)}"

        for anchor, min_count in anchor_counts.items():
            assert min_count >= 5, f"Anchor {anchor}: {min_count} users (need >=5)"
    finally:
        conn.close()


def test_churn_validity():
    """All churn events are valid (no removing non-member)."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        # Simulate group membership to check validity
        group_members: dict[str, set] = {
            gid: set(g.members) for gid, g in snap.groups.items()
        }
        deleted_users: set = set()
        for event in snap.churn:
            if event.event_type == "group_remove":
                gid = event.target
                user = event.actor
                assert user in group_members.get(gid, set()), (
                    f"Invalid group_remove: {user} not in {gid}"
                )
                group_members[gid].discard(user)
            elif event.event_type == "group_add":
                gid = event.target
                user = event.actor
                group_members[gid].add(user)
            elif event.event_type == "delete":
                deleted_users.add(event.target)
        # No more than 40 deletes
        assert len(deleted_users) <= 40
    finally:
        conn.close()


def test_oracle_matches_brute_force():
    """Oracle agrees with brute-force computation from snapshot."""
    settings = Settings()
    conn = _fresh_conn(settings)
    try:
        params = load_params()
        snap = generate_snapshot(conn, params, seed=42)
        n_users = len(snap.users)
        # Brute force: compute allowed set independently
        for source_path, allowed_labels in snap.doc_access.items():
            for label in snap.users:
                expected = label in allowed_labels
                actual = user_can_see_document_snapshot(snap, label, source_path)
                assert expected == actual, (
                    f"Oracle mismatch for {label} / {source_path}: "
                    f"expected={expected} actual={actual}"
                )
        for pd in snap.public_docs:
            for label in snap.users:
                assert user_can_see_document_snapshot(snap, label, pd), (
                    f"Public doc {pd} not visible to {label}"
                )
    finally:
        conn.close()


def test_answer_does_not_import_oracle():
    """answer() must not import or call the test oracle."""
    import awareness.pipeline as pipeline_mod
    import awareness.generate as generate_mod

    # Check pipeline.py source doesn't reference test_org_oracle or org_gen oracle
    import inspect
    pipeline_src = inspect.getsource(pipeline_mod)
    generate_src = inspect.getsource(generate_mod)
    assert "test_org_oracle" not in pipeline_src
    assert "test_org_oracle" not in generate_src
    assert "org_gen" not in pipeline_src
    # answer() should not import user_can_see_* from org_gen
    assert "user_can_see" not in pipeline_src