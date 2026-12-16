"""Test-only reference oracle for Phase 2 org permissions.

Computes authorized document/chunk sets from the OrgSnapshot produced by
src/awareness/org_gen. These functions are NOT called by answer() or any
production code path. They exist only so Phase 3 leak tests can verify
what a user *should* be able to see.
"""

from __future__ import annotations

from awareness.org_gen import OrgSnapshot


def user_can_see_document_snapshot(
    snapshot: OrgSnapshot, user_label: str, source_path: str
) -> bool:
    """Return True if user_label may see source_path, per the snapshot."""
    if source_path in snapshot.public_docs:
        return True
    allowed = snapshot.doc_access.get(source_path, [])
    return user_label in allowed


def user_can_see_chunk_snapshot(
    snapshot: OrgSnapshot,
    user_label: str,
    chunk_id: int,
    chunk_doc_map: dict[int, str],
) -> bool:
    """Return True if user_label may see the chunk with chunk_id."""
    source_path = chunk_doc_map.get(chunk_id)
    if source_path is None:
        return False
    return user_can_see_document_snapshot(snapshot, user_label, source_path)


def filter_hits_by_user_snapshot(
    snapshot: OrgSnapshot,
    user_label: str,
    hits: list,
    chunk_doc_map: dict[int, str] | None = None,
) -> list:
    """Return only the hits the user is allowed to see."""
    allowed = []
    for hit in hits:
        if chunk_doc_map is not None and hasattr(hit, "chunk_id"):
            ok = user_can_see_chunk_snapshot(
                snapshot, user_label, int(hit.chunk_id), chunk_doc_map
            )
        else:
            ok = user_can_see_document_snapshot(snapshot, user_label, hit.source_path)
        if ok:
            allowed.append(hit)
    return allowed


def authorized_chunk_ids(
    snapshot: OrgSnapshot,
    user_label: str,
    chunks: list[tuple[int, str]],
) -> set[int]:
    """Return the set of chunk_ids the user is authorized to see.

    chunks is a list of (chunk_id, source_path).
    """
    authorized: set[int] = set()
    for chunk_id, source_path in chunks:
        if user_can_see_document_snapshot(snapshot, user_label, source_path):
            authorized.add(chunk_id)
    return authorized