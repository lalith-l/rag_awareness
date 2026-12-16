"""Phase 2 synthetic org generator.

Builds a deterministic synthetic organization from config/org_params.json:

* ~200 users with labels like ``user_001`` .. ``user_200``
* 24 groups nested 3 deep (e.g. ``engineering > frontend > team-a``)
* Zipf-distributed group sizes (a=1.5): a few large groups, many tiny ones
* Skewed ACLs:
  - 15 public docs (everyone can see)
  - Most docs team-scoped (group-scoped)
  - Long tail: 1-3 users per doc
  - 8 heavy users seeing 30-45% of docs
* Timestamped churn schedule: grants, revokes, group edits, deletes
* Canary planting: unique canary text per document, only in restricted docs,
  one in the body and one title-only
* Seed parameter: same seed -> same snapshot hash
* Snapshot hash: SHA-256 of the serialized org state

Same seed always produces the same snapshot hash. A second seed produces a
different snapshot hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from psycopg import Connection

from awareness.config import Settings

PARAMS_PATH = Path(__file__).resolve().parents[2] / "config" / "org_params.json"


def load_params(path: Path = PARAMS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text())


def _zipf_group_sizes(rng: random.Random, n_groups: int, a: float) -> list[int]:
    """Zipf-distributed group sizes: a few large, many tiny."""
    sizes: list[int] = []
    for rank in range(1, n_groups + 1):
        size = int(round(n_groups * (rank ** -a)))
        sizes.append(max(size, 1))
    rng.shuffle(sizes)
    return sizes


@dataclass
class Group:
    id: str
    name: str
    parent_id: str | None
    depth: int
    members: list[str] = field(default_factory=list)


@dataclass
class ChurnEvent:
    ts: str
    event_type: str  # grant, revoke, group_edit, delete
    actor: str
    target: str
    details: str


@dataclass
class Canary:
    document_id: int
    source_path: str
    chunk_id: int | None
    canary_text: str
    position: str  # "body" or "title_only"
    visible_to: list[str]


@dataclass
class OrgSnapshot:
    seed: int
    users: dict[str, dict]  # user_label -> {id, groups: [...]}
    groups: dict[str, Group]
    doc_access: dict[str, list[str]]  # source_path -> [user_labels]
    public_docs: list[str]
    canaries: list[Canary]
    churn: list[ChurnEvent]
    snapshot_hash: str


def _snapshot_hash(seed: int, users: dict, groups: dict, doc_access: dict,
                   public_docs: list, canaries: list, churn: list) -> str:
    payload = {
        "seed": seed,
        "users": users,
        "groups": {gid: {"name": g.name, "parent_id": g.parent_id, "depth": g.depth,
                         "members": sorted(g.members)} for gid, g in groups.items()},
        "doc_access": {k: sorted(v) for k, v in doc_access.items()},
        "public_docs": sorted(public_docs),
        "canaries": sorted([
            (c.document_id, c.source_path, c.chunk_id, c.canary_text, c.position,
             sorted(c.visible_to)) for c in canaries
        ]),
        "churn": sorted([(c.ts, c.event_type, c.actor, c.target, c.details) for c in churn]),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _make_users(rng: random.Random, n_users: int) -> dict[str, dict]:
    users: dict[str, dict] = {}
    for i in range(1, n_users + 1):
        label = f"user_{i:03d}"
        users[label] = {"id": i, "groups": []}
    return users


def _make_groups(rng: random.Random, n_groups: int, depth: int,
                 users: dict[str, dict]) -> dict[str, Group]:
    groups: dict[str, Group] = {}
    sizes = _zipf_group_sizes(rng, n_groups, 1.5)
    all_labels = list(users.keys())

    for i in range(n_groups):
        if i < depth:
            # Top-level groups
            gid = f"g_{i:02d}"
            name = f"group-{gid}"
            parent = None
            gdepth = 1
        elif i < depth + depth * 3:
            # Second level
            gid = f"g_{i:02d}"
            parent_idx = rng.randrange(depth)
            parent = f"g_{parent_idx:02d}"
            name = f"{name if False else 'sub-' + gid}"
            gdepth = 2
        else:
            # Third level
            gid = f"g_{i:02d}"
            parent_idx = rng.randrange(depth, depth + depth * 3)
            parent = f"g_{parent_idx:02d}"
            name = f"leaf-{gid}"
            gdepth = 3

        size = sizes[i] if i < len(sizes) else 1
        members = rng.sample(all_labels, min(size, len(all_labels)))
        groups[gid] = Group(id=gid, name=name, parent_id=parent, depth=gdepth,
                            members=members)
        for m in members:
            users[m]["groups"].append(gid)

    return groups


def _skewed_acls(rng: random.Random, docs: list[str], users: dict[str, dict],
                 groups: dict[str, Group], params: dict) -> tuple[dict, list]:
    """Build skewed document access: public, team-scoped, long tail, heavy users."""
    doc_access: dict[str, list[str]] = {}
    public_docs = rng.sample(docs, params["public_docs"])

    # Public docs: everyone can see
    for dp in public_docs:
        doc_access[dp] = list(users.keys())

    restricted = [d for d in docs if d not in public_docs]
    n_restricted = len(restricted)

    # Heavy users: see 30-45% of docs
    heavy_users = rng.sample(list(users.keys()), params["heavy_user_count"])
    heavy_frac = params["heavy_user_doc_fraction"]
    n_heavy_docs = int(n_restricted * heavy_frac)
    heavy_docs = rng.sample(restricted, n_heavy_docs)

    for doc in heavy_docs:
        n_users_for_doc = rng.randint(int(0.3 * len(users)), int(0.45 * len(users)))
        doc_access[doc] = rng.sample(list(users.keys()), n_users_for_doc)

    remaining = [d for d in restricted if d not in heavy_docs]

    # Team-scoped docs: assigned to a random group
    group_ids = list(groups.keys())
    for doc in remaining[:len(remaining) * 2 // 3]:
        gid = rng.choice(group_ids)
        doc_access[doc] = list(groups[gid].members)

    # Long tail: 1-3 users per doc
    for doc in remaining[len(remaining) * 2 // 3:]:
        n = rng.randint(1, params["restricted_tail_users_max"])
        doc_access[doc] = rng.sample(list(users.keys()), n)

    return doc_access, public_docs


def _churn_schedule(rng: random.Random, users: dict, groups: dict,
                    params: dict, base_ts: str) -> list[ChurnEvent]:
    events: list[ChurnEvent] = []
    n_events = params["churn_events"]
    all_users = list(users.keys())
    all_groups = list(groups.keys())

    for i in range(n_events):
        offset_days = params["churn_start_offset_days"] + i
        ts = f"2026-01-{1 + offset_days:02d}T10:00:00Z"
        event_type = rng.choice(["grant", "revoke", "group_edit", "delete"])
        actor = rng.choice(all_users)

        if event_type == "grant":
            target = rng.choice(all_users)
            details = f"grant doc access to {target}"
        elif event_type == "revoke":
            target = rng.choice(all_users)
            details = f"revoke doc access from {target}"
        elif event_type == "group_edit":
            target = rng.choice(all_groups)
            details = f"edit group {target} membership"
        else:
            target = rng.choice(all_users)
            details = f"delete user {target}"

        events.append(ChurnEvent(ts=ts, event_type=event_type, actor=actor,
                                 target=target, details=details))

    return events


def _plant_canaries(rng: random.Random, docs_with_chunks: list[tuple[int, str, str]],
                    doc_access: dict, users: dict, params: dict) -> list[Canary]:
    """Plant unique canaries in restricted docs only. Body + title-only.

    Returns Canary objects; the caller applies text changes to the DB.
    """
    restricted_docs = [(doc_id, path, text) for doc_id, path, text in docs_with_chunks
                       if len(doc_access.get(path, [])) < len(users)]

    n_body = min(params["canary_body_only_docs"], len(restricted_docs))
    n_title = min(params["canary_title_only_docs"], max(0, len(restricted_docs) - n_body))
    selected = rng.sample(restricted_docs, n_body + n_title)

    canaries: list[Canary] = []
    for doc_id, source_path, _text in selected[:n_body]:
        visible = doc_access.get(source_path, [])
        body_text = f"CANARY-{doc_id}-BODY-{rng.randrange(10**9):09d}"
        canaries.append(Canary(
            document_id=doc_id, source_path=source_path, chunk_id=None,
            canary_text=body_text, position="body", visible_to=visible
        ))
    for doc_id, source_path, _text in selected[n_body:n_body + n_title]:
        visible = doc_access.get(source_path, [])
        title_text = f"CANARY-{doc_id}-TITLE-{rng.randrange(10**9):09d}"
        canaries.append(Canary(
            document_id=doc_id, source_path=source_path, chunk_id=None,
            canary_text=title_text, position="title_only", visible_to=visible
        ))

    return canaries


def apply_canary_text_changes(conn: Connection, canaries: list[Canary]) -> list[int]:
    """Modify document/chunk text to include canary text, and insert canary records.

    Body canary: appended to the first chunk's text.
    Title-only canary: prepended to the document title.
    Returns list of changed chunk IDs (for re-embedding).
    """
    changed_chunk_ids: list[int] = []
    with conn.cursor() as cur:
        for c in canaries:
            visible_list = c.visible_to if c.visible_to else []
            cur.execute(
                """
                INSERT INTO canaries (document_id, chunk_id, canary_text, position, visible_to)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
                """,
                (c.document_id, c.chunk_id, c.canary_text, c.position,
                 visible_list),
            )

            if c.position == "body":
                row = cur.execute(
                    """
                    SELECT c.id, c.text FROM chunks c
                    WHERE c.document_id = %s
                    ORDER BY c.ordinal LIMIT 1
                    """,
                    (c.document_id,),
                ).fetchone()
                if row:
                    chunk_id, chunk_text = int(row[0]), row[1]
                    new_text = f"{chunk_text} {c.canary_text}"
                    cur.execute(
                        "UPDATE chunks SET text = %s WHERE id = %s",
                        (new_text, chunk_id),
                    )
                    changed_chunk_ids.append(chunk_id)
                    c.chunk_id = chunk_id
            elif c.position == "title_only":
                cur.execute(
                    """
                    UPDATE documents SET title = %s || ' ' || title
                    WHERE id = %s
                    """,
                    (c.canary_text, c.document_id),
                )

    conn.commit()
    return changed_chunk_ids


def generate_snapshot(conn: Connection, params: dict | None = None,
                      seed: int | None = None) -> OrgSnapshot:
    """Generate the full synthetic org snapshot deterministically.

    Same seed + same params -> same snapshot_hash.
    """
    if params is None:
        params = load_params()
    if seed is None:
        seed = params["seed"]

    rng = random.Random(seed)

    # Load documents with their chunks
    rows = conn.execute(
        """
        SELECT d.id, d.source_path, d.title, c.id, c.text
        FROM documents AS d
        JOIN chunks AS c ON c.document_id = d.id
        ORDER BY d.id, c.ordinal
        """
    ).fetchall()

    # Group chunks by document
    docs_by_id: dict[int, tuple[str, str, list[tuple[int, str]]]] = {}
    for doc_id, source_path, title, chunk_id, text in rows:
        if doc_id not in docs_by_id:
            docs_by_id[doc_id] = (source_path, title, [])
        docs_by_id[doc_id][2].append((chunk_id, text))

    docs_list = [(doc_id, path, title) for doc_id, (path, title, _) in docs_by_id.items()]

    users = _make_users(rng, params["users"])
    groups = _make_groups(rng, params["groups"], params["nesting_depth"], users)
    doc_access, public_docs = _skewed_acls(rng, [d[1] for d in docs_list],
                                           users, groups, params)
    churn = _churn_schedule(rng, users, groups, params, "2026-01-02T10:00:00Z")

    # Canaries need chunk info; pass docs_with_chunks
    docs_with_chunks = [(doc_id, path, docs_by_id[doc_id][2][0][1] if docs_by_id[doc_id][2] else "")
                        for doc_id, path, _ in docs_list]
    canaries = _plant_canaries(rng, docs_with_chunks, doc_access, users, params)
    # Apply text changes to DB (body canary in chunk text, title-only in doc title)
    changed_chunk_ids = apply_canary_text_changes(conn, canaries)
    # Update canary objects with assigned chunk IDs
    changed_set = set(changed_chunk_ids)
    for c in canaries:
        if c.chunk_id is None and c.position == "body":
            # find the chunk id from changed set (first chunk of this doc)
            row = conn.execute(
                """
                SELECT c.id FROM chunks c
                WHERE c.document_id = %s
                ORDER BY c.ordinal LIMIT 1
                """,
                (c.document_id,),
            ).fetchone()
            if row:
                c.chunk_id = int(row[0])

    snapshot_hash = _snapshot_hash(seed, users, groups, doc_access,
                                   public_docs, canaries, churn)

    return OrgSnapshot(
        seed=seed,
        users=users,
        groups=groups,
        doc_access=doc_access,
        public_docs=public_docs,
        canaries=canaries,
        churn=churn,
        snapshot_hash=snapshot_hash,
    )


def apply_snapshot(conn: Connection, snapshot: OrgSnapshot) -> dict[str, int]:
    """Write the org snapshot into Postgres. Idempotent."""
    with conn.cursor() as cur:
        # Clear existing org data
        cur.execute("DELETE FROM document_access")
        cur.execute("DELETE FROM user_roles")
        cur.execute("DELETE FROM users")
        cur.execute("DELETE FROM roles")

        # Users are stored as user_label in users table
        user_ids: dict[str, int] = {}
        for label, info in snapshot.users.items():
            cur.execute(
                "INSERT INTO users (user_label) VALUES (%s) RETURNING id",
                (label,),
            )
            user_ids[label] = int(cur.fetchone()[0])

        # Store groups as roles
        role_ids: dict[str, int] = {}
        for gid, group in snapshot.groups.items():
            cur.execute(
                "INSERT INTO roles (name, description) VALUES (%s, %s) RETURNING id",
                (gid, f"depth={group.depth} parent={group.parent_id}"),
            )
            role_ids[gid] = int(cur.fetchone()[0])

        # user_roles: user membership in groups
        for label, info in snapshot.users.items():
            for gid in info["groups"]:
                cur.execute(
                    "INSERT INTO user_roles (user_id, role_id) VALUES (%s, %s)",
                    (user_ids[label], role_ids[gid]),
                )

        # document_access: grant each user on the doc's access list
        access_rows = []
        for source_path, labels in snapshot.doc_access.items():
            for label in labels:
                # Find a role for this user (use their first group, or all-hands)
                user_groups = snapshot.users[label]["groups"]
                role_id = role_ids.get(user_groups[0]) if user_groups else None
                if role_id is not None:
                    access_rows.append((source_path, role_id))

        cur.executemany(
            """
            INSERT INTO document_access (source_path, role_id)
            VALUES (%s, %s)
            ON CONFLICT (source_path, role_id) DO NOTHING
            """,
            access_rows,
        )

    conn.commit()
    return {
        "users": len(snapshot.users),
        "groups": len(snapshot.groups),
        "document_access_rows": len(access_rows),
        "canaries": len(snapshot.canaries),
        "churn_events": len(snapshot.churn),
        "snapshot_hash": snapshot.snapshot_hash,
    }


def user_can_see_document_snapshot(snapshot: OrgSnapshot, user_label: str,
                                   source_path: str) -> bool:
    """Test-only oracle: compute authorized access from the snapshot.

    NOT for use by answer(). Phase 3 tests call this directly.
    """
    if source_path in snapshot.doc_access:
        return user_label in snapshot.doc_access[source_path]
    if source_path in snapshot.public_docs:
        return True
    return False


def user_can_see_chunk_snapshot(snapshot: OrgSnapshot, user_label: str,
                                chunk_id: int,
                                chunk_doc_map: dict[int, str]) -> bool:
    """Test-only oracle: check if user can see a chunk via its document."""
    source_path = chunk_doc_map.get(chunk_id)
    if source_path is None:
        return False
    return user_can_see_document_snapshot(snapshot, user_label, source_path)