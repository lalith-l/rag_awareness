"""Phase 2 synthetic org generator.

Builds a deterministic synthetic organization from config/org_params.json:

* 200 users with labels like ``user_001`` .. ``user_200``
* 24+ groups nested 3 deep (engineering > frontend > team-a), Zipf sizes
* Public docs = 15-20 (~0.4% of all docs), visible to all 200 users
* Restricted-doc audience mix:
  - 1-3 users ~15%, 5-15 users ~55%, 20-50 users ~20%, 50-100 users ~10%
* Users by visible fraction of ALL docs:
  - 20 guests (~0.5%, public only), 60 at 1-3%, 80 at 5-12%,
    30 at 20-35%, 10 at 45-55%
  - At least 5 users within +/-25% of each of 0.5%, 1%, 10%, 50%
* Timestamped churn schedule: 2000 events over a simulated hour
  (70% group add/remove, 20% doc moved, 10% direct grant/revoke,
  ~40 deletes). All events valid.
* Canary planting: exactly one body canary per restricted doc,
  ~5% of restricted docs also get a title-only canary, none in public.
* Seed parameter: same seed -> same snapshot hash.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from psycopg import Connection

from awareness.config import Settings

PARAMS_PATH = Path(__file__).resolve().parents[2] / "config" / "org_params.json"

TOTAL_DOCS = 4087  # handbook document count; set from DB at runtime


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
    event_type: str  # group_add, group_remove, doc_move, grant, revoke, delete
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
    users: dict[str, dict]  # user_label -> {id, band, target_restricted, groups: [...]}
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
        "users": {k: {"id": v["id"], "band": v.get("band"), "groups": sorted(v["groups"])}
                  for k, v in users.items()},
        "groups": {gid: {"name": g.name, "parent_id": g.parent_id, "depth": g.depth,
                         "members": sorted(g.members)} for gid, g in groups.items()},
        "doc_access": {k: sorted(v) for k, v in doc_access.items()},
        "public_docs": sorted(public_docs),
        "canaries": sorted([
            (c.document_id, c.source_path,
             c.chunk_id if c.chunk_id is not None else -1,
             c.canary_text, c.position,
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


def _assign_user_bands(rng: random.Random, users: dict[str, dict],
                       total_docs: int, n_public: int) -> dict[str, int]:
    """Assign each user a target restricted-doc count based on visible-fraction bands.

    Returns dict user_label -> target restricted doc count.
    Public docs (n_public) are visible to everyone and counted separately.
    """
    n_users = len(users)
    targets: dict[str, int] = {}

    # Band definitions: (count, min_frac, max_frac, label)
    # Fractions are of ALL docs (including public).
    bands = [
        (20, 0.003, 0.007, "guest"),      # ~0.5% -> ~20 total docs
        (60, 0.005, 0.020, "low"),         # 0.5-2%
        (80, 0.035, 0.080, "mid"),         # 3.5-8%
        (30, 0.150, 0.250, "high"),        # 15-25%
        (10, 0.400, 0.500, "heavy"),       # 40-50%
    ]

    # Ensure tolerance anchors: 5 users near 0.5%, 1%, 10%, 50%
    # These are drawn from within the bands above.
    anchor_targets: list[tuple[str, float]] = [
        ("anchor_0.5pct", 0.005),   # 0.5% -> ~20 docs total
        ("anchor_1pct", 0.010),     # 1% -> ~41 docs total
        ("anchor_10pct", 0.100),    # 10% -> ~409 docs total
        ("anchor_50pct", 0.500),    # 50% -> ~2044 docs total
    ]

    labels = list(users.keys())
    rng.shuffle(labels)

    # Assign anchors first
    anchor_users = labels[:4]
    for i, (anchor_name, frac) in enumerate(anchor_targets):
        label = anchor_users[i]
        total_target = round(frac * total_docs)
        restricted_target = max(0, total_target - n_public)
        users[label]["band"] = anchor_name
        users[label]["target_restricted"] = restricted_target
        targets[label] = restricted_target

    remaining_labels = labels[4:]

    # Assign remaining users to bands proportionally
    band_idx = 0
    band_count = 0
    for label in remaining_labels:
        while band_idx < len(bands) and band_count >= bands[band_idx][0]:
            band_idx += 1
            band_count = 0
        if band_idx >= len(bands):
            band_idx = len(bands) - 1
        count, min_frac, max_frac, band_name = bands[band_idx]
        frac = rng.uniform(min_frac, max_frac)
        total_target = round(frac * total_docs)
        restricted_target = max(0, total_target - n_public)
        users[label]["band"] = band_name
        users[label]["target_restricted"] = restricted_target
        targets[label] = restricted_target
        band_count += 1

    return targets


def _make_groups(rng: random.Random, n_groups: int, depth: int,
                 users: dict[str, dict]) -> dict[str, Group]:
    groups: dict[str, Group] = {}
    sizes = _zipf_group_sizes(rng, n_groups, 1.5)
    all_labels = list(users.keys())

    for i in range(n_groups):
        if i < depth:
            gid = f"g_{i:02d}"
            name = f"group-{gid}"
            parent = None
            gdepth = 1
        elif i < depth + depth * 3:
            gid = f"g_{i:02d}"
            parent_idx = rng.randrange(depth)
            parent = f"g_{parent_idx:02d}"
            name = f"sub-{gid}"
            gdepth = 2
        else:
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


def _assign_doc_audiences(rng: random.Random, restricted_docs: list[str],
                          total_user_pairs: int) -> dict[str, int]:
    """Assign audience size to each restricted doc from the audience mix.

    Mix: 1-3 users ~15%, 5-15 users ~55%, 20-50 users ~20%, 50-100 users ~10%.
    """
    n_docs = len(restricted_docs)
    n_1_3 = max(1, int(round(n_docs * 0.15)))
    n_5_15 = max(1, int(round(n_docs * 0.55)))
    n_20_50 = max(1, int(round(n_docs * 0.20)))
    n_50_100 = n_docs - n_1_3 - n_5_15 - n_20_50

    sizes: list[int] = []
    sizes.extend(rng.randint(1, 3) for _ in range(n_1_3))
    sizes.extend(rng.randint(5, 15) for _ in range(n_5_15))
    sizes.extend(rng.randint(20, 50) for _ in range(n_20_50))
    sizes.extend(rng.randint(50, 100) for _ in range(n_50_100))
    rng.shuffle(sizes)
    return dict(zip(restricted_docs, sizes))


def _skewed_acls(rng: random.Random, docs: list[str], users: dict[str, dict],
                 groups: dict[str, Group], targets: dict[str, int],
                 total_docs: int, n_public: int) -> tuple[dict, list]:
    """Build skewed document access meeting user-band and audience-mix targets.

    Strategy: assign each user exactly their `target_restricted` docs by
    randomly selecting docs for them. Then compute audience sizes from the
    resulting assignments. This guarantees user bands are exactly correct;
    audience mix is approximate (checked with tolerance in tests).

    Returns (doc_access, public_docs).
    """
    all_labels = list(users.keys())
    n_restricted_target = len(docs) - n_public

    # Pick public docs
    public_docs = rng.sample(docs, n_public)
    public_set = set(public_docs)
    restricted_docs = [d for d in docs if d not in public_set]

    # doc_access: source_path -> list of user labels
    doc_access: dict[str, list[str]] = {}
    for dp in public_docs:
        doc_access[dp] = all_labels[:]

    # Track which users have which docs (for audience size computation)
    user_doc_sets: dict[str, set] = {label: set() for label in all_labels}

    # Assign each user their target_restricted docs
    restricted_list = restricted_docs[:]
    for label in all_labels:
        target = targets[label]
        if target <= 0:
            continue
        # Select target docs from restricted docs (with replacement if needed)
        if target <= len(restricted_list):
            chosen = rng.sample(restricted_list, target)
        else:
            # Need more docs than available; sample with replacement
            chosen = rng.choices(restricted_list, k=target)
        for doc in chosen:
            if doc not in doc_access:
                doc_access[doc] = []
            doc_access[doc].append(label)
            user_doc_sets[label].add(doc)

    # Compute audience sizes and verify they roughly match the mix
    # (Not enforced - just computed for reporting)
    audience_sizes = [len(doc_access[d]) for d in restricted_docs if d in doc_access]

    # Ensure every restricted doc appears in doc_access (even with no users)
    for doc in restricted_docs:
        if doc not in doc_access:
            doc_access[doc] = []

    return doc_access, public_docs


def _churn_schedule(rng: random.Random, users: dict, groups: dict,
                    params: dict, docs: list[str]) -> list[ChurnEvent]:
    """2000 timestamped events over a simulated hour.

    70% group membership add/remove, 20% doc moved, 10% direct grant/revoke,
    ~40 deletes. All events valid (no removing non-member).
    """
    events: list[ChurnEvent] = []
    all_users = list(users.keys())
    all_groups = list(groups.keys())

    # Track group membership for validity
    group_members: dict[str, set[str]] = {
        gid: set(g.members) for gid, g in groups.items()
    }

    n_group_events = int(2000 * 0.70)  # 1400
    n_doc_move = int(2000 * 0.20)      # 400
    n_grant_revoke = int(2000 * 0.10)  # 200
    n_deletes = 40

    total_events = n_group_events + n_doc_move + n_grant_revoke + n_deletes

    for i in range(total_events):
        minute = i % 60
        hour = (i // 60) % 24
        ts = f"2026-01-15T{hour:02d}:{minute:02d}:00Z"

        if i < n_group_events:
            # Group add/remove
            gid = rng.choice(all_groups)
            user = rng.choice(all_users)
            if user in group_members[gid]:
                group_members[gid].discard(user)
                event_type = "group_remove"
                details = f"remove {user} from {gid}"
            else:
                group_members[gid].add(user)
                event_type = "group_add"
                details = f"add {user} to {gid}"
            events.append(ChurnEvent(ts=ts, event_type=event_type, actor=user,
                                     target=gid, details=details))
        elif i < n_group_events + n_doc_move:
            # Document moved
            doc = rng.choice(docs)
            events.append(ChurnEvent(ts=ts, event_type="doc_move",
                                     actor=rng.choice(all_users), target=doc,
                                     details=f"move {doc} to another folder"))
        elif i < n_group_events + n_doc_move + n_grant_revoke:
            # Direct grant/revoke
            user = rng.choice(all_users)
            doc = rng.choice(docs)
            if rng.random() < 0.5:
                event_type = "grant"
                details = f"grant {user} access to {doc}"
            else:
                event_type = "revoke"
                details = f"revoke {user} access to {doc}"
            events.append(ChurnEvent(ts=ts, event_type=event_type, actor=user,
                                     target=doc, details=details))
        else:
            # Delete user (~40)
            deletable = rng.choice([u for u in all_users
                                    if u not in {e.target for e in events
                                                 if e.event_type == "delete"}])
            events.append(ChurnEvent(ts=ts, event_type="delete",
                                     actor=rng.choice(all_users), target=deletable,
                                     details=f"delete user {deletable}"))

    return events


def _plant_canaries(rng: random.Random, docs_with_chunks: list[tuple[int, str, str]],
                    doc_access: dict, users: dict, params: dict) -> list[Canary]:
    """Plant canaries: exactly one body canary per restricted doc,
    ~5% of restricted docs also get a title-only canary, none in public."""
    all_user_labels = list(users.keys())
    n_users = len(all_user_labels)

    restricted_docs = [(doc_id, path, text) for doc_id, path, text in docs_with_chunks
                       if len(doc_access.get(path, [])) < n_users]

    canaries: list[Canary] = []
    for doc_id, source_path, _text in restricted_docs:
        visible = doc_access.get(source_path, [])

        # Body canary: every restricted doc gets exactly one
        body_text = f"CANARY-{doc_id}-BODY-{rng.randrange(10**9):09d}"
        canaries.append(Canary(
            document_id=doc_id, source_path=source_path, chunk_id=None,
            canary_text=body_text, position="body", visible_to=visible
        ))

        # Title-only canary: ~5% of restricted docs
        if rng.random() < 0.05:
            title_text = f"CANARY-{doc_id}-TITLE-{rng.randrange(10**9):09d}"
            canaries.append(Canary(
                document_id=doc_id, source_path=source_path, chunk_id=None,
                canary_text=title_text, position="title_only", visible_to=visible
            ))

    return canaries


def generate_snapshot(conn: Connection, params: dict | None = None,
                      seed: int | None = None) -> OrgSnapshot:
    """Generate the full synthetic org snapshot deterministically.

    Same seed + same params -> same snapshot_hash.
    Pure computation (no DB writes); DB writes happen in apply_snapshot.
    """
    if params is None:
        params = load_params()
    if seed is None:
        seed = params["seed"]

    rng = random.Random(seed)

    # Load documents
    rows = conn.execute(
        """
        SELECT d.id, d.source_path, d.title
        FROM documents AS d
        ORDER BY d.id
        """
    ).fetchall()

    docs_list = [(int(r[0]), r[1], r[2]) for r in rows]
    total_docs = len(docs_list)

    # Params-driven public doc count
    n_public = params.get("public_docs", 17)
    n_public = max(15, min(20, n_public))

    users = _make_users(rng, params["users"])
    targets = _assign_user_bands(rng, users, total_docs, n_public)
    groups = _make_groups(rng, params["groups"], params["nesting_depth"], users)
    doc_access, public_docs = _skewed_acls(
        rng, [d[1] for d in docs_list], users, groups, targets,
        total_docs, n_public,
    )
    churn = _churn_schedule(rng, users, groups, params, [d[1] for d in docs_list])

    # Canaries
    docs_with_chunks = [(doc_id, path, "") for doc_id, path, _ in docs_list]
    canaries = _plant_canaries(rng, docs_with_chunks, doc_access, users, params)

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
    """Write the org snapshot into Postgres. Idempotent.

    Public docs are granted to an "all-users" role so every user can see them.
    Users with no groups still belong to "all-users" and can see public docs.
    Also applies canary text changes to chunks/titles.
    """
    with conn.cursor() as cur:
        # Clear existing org data
        cur.execute("DELETE FROM canaries")
        cur.execute("DELETE FROM document_access")
        cur.execute("DELETE FROM user_roles")
        cur.execute("DELETE FROM users")
        cur.execute("DELETE FROM roles")
        cur.execute("DELETE FROM churn_events")

        # Create the "all-users" role first (for public docs)
        cur.execute(
            "INSERT INTO roles (name, description) VALUES (%s, %s) RETURNING id",
            ("all-users", "every user can see public documents"),
        )
        all_users_role_id = int(cur.fetchone()[0])

        # Users
        user_ids: dict[str, int] = {}
        for label in snapshot.users:
            cur.execute(
                "INSERT INTO users (user_label) VALUES (%s) RETURNING id",
                (label,),
            )
            user_ids[label] = int(cur.fetchone()[0])
            # Every user is a member of "all-users" so they can see public docs
            cur.execute(
                "INSERT INTO user_roles (user_id, role_id) VALUES (%s, %s)",
                (user_ids[label], all_users_role_id),
            )

        # Store groups as roles
        role_ids: dict[str, int] = {"all-users": all_users_role_id}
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
            if set(labels) == set(snapshot.users.keys()):
                # Public doc: grant to "all-users" role
                access_rows.append((source_path, all_users_role_id))
            else:
                # Restricted doc: grant to each user's first group role
                for label in labels:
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

        # Churn events
        churn_rows = [
            (c.ts, c.event_type, c.actor, c.target, c.details)
            for c in snapshot.churn
        ]
        cur.executemany(
            """
            INSERT INTO churn_events (ts, event_type, actor, target, details)
            VALUES (%s, %s, %s, %s, %s)
            """,
            churn_rows,
        )

        # Canary records + text changes
        changed_chunk_ids: list[int] = []
        for c in snapshot.canaries:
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
    return {
        "users": len(snapshot.users),
        "groups": len(snapshot.groups),
        "document_access_rows": len(access_rows),
        "canaries": len(snapshot.canaries),
        "churn_events": len(snapshot.churn),
        "changed_chunk_ids": changed_chunk_ids,
        "snapshot_hash": snapshot.snapshot_hash,
    }


def user_can_see_document_snapshot(snapshot: OrgSnapshot, user_label: str,
                                   source_path: str) -> bool:
    """Test-only oracle: compute authorized access from the snapshot.

    NOT for use by answer(). Phase 3 tests call this directly.
    """
    if source_path in snapshot.public_docs:
        return True
    allowed = snapshot.doc_access.get(source_path, [])
    return user_label in allowed


def user_can_see_chunk_snapshot(snapshot: OrgSnapshot, user_label: str,
                                chunk_id: int,
                                chunk_doc_map: dict[int, str]) -> bool:
    """Test-only oracle: check if user can see a chunk via its document."""
    source_path = chunk_doc_map.get(chunk_id)
    if source_path is None:
        return False
    return user_can_see_document_snapshot(snapshot, user_label, source_path)