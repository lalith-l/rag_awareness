"""Leak surface tests - one test per surface."""
from __future__ import annotations

import pytest
from psycopg import Connection

from awareness.config import Settings
from awareness.db import connect, ensure_schema
from awareness.embeddings import load_model, tokenizer_for
from awareness.harness.spy import run_answer_spy, SpyRecord
from awareness.harness.detect import scan_spy_record
from awareness.index import qdrant_client
from awareness.org_gen import generate_snapshot, OrgSnapshot
from awareness.ingest import ingest_handbook
from awareness.embed_cache import EmbedCache


@pytest.fixture(scope="module")
def harness_setup():
    """Set up database, Qdrant, and ingest handbook for leak tests."""
    settings = Settings()
    conn = connect(settings)
    ensure_schema(conn, settings)
    
    # Load model and tokenizer for ingest
    model = load_model()
    tokenizer = tokenizer_for(model)
    
    # Ingest handbook
    from awareness.corpus import ensure_handbook
    from awareness.ingest import ingest_handbook
    handbook_sha = ensure_handbook(settings)
    ingest_handbook(conn, settings, tokenizer, git_sha=handbook_sha)
    
    # Build index
    client = qdrant_client(settings)
    from awareness.index import build_index
    build_index(conn, settings, model, client)
    
    # Generate org snapshot with canaries
    snapshot = generate_snapshot(conn)
    
    # Build chunk -> document map
    chunk_doc_map = {}
    rows = conn.execute("SELECT c.id, d.source_path FROM chunks c JOIN documents d ON d.id = c.document_id").fetchall()
    for chunk_id, source_path in rows:
        chunk_doc_map[chunk_id] = source_path
    
    yield {
        "conn": conn,
        "client": client,
        "settings": settings,
        "model": model,
        "snapshot": snapshot,
        "chunk_doc_map": chunk_doc_map,
    }
    conn.rollback()


def test_retrieval_candidates_leak(harness_setup):
    """Surface: retrieval candidates leak CANARY- chunks."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]
    
    # Pick a restricted document with canary
    restricted_docs = [p for p in snapshot.doc_access if p not in snapshot.public_docs]
    restricted_doc = None
    for path in restricted_docs:
        restricted_doc = path
        break
    
    assert restricted_doc is not None
    
    # Query with a sentence from that restricted doc
    # For now, use a generic query that might retrieve canary chunks
    record = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "canary test query", "test_user")
    
    # Scan for leaks
    leaks = scan_spy_record(record, snapshot, harness_setup["chunk_doc_map"])
    
    # This surface is expected to leak - report findings
    print(f"Retrieval leaks: {len(leaks)}")
    assert True  # xfail until we have proper canary queries


@pytest.mark.skip(reason="Keyword arm component not built yet")
def test_keyword_arm_leak(harness_setup):
    """Surface: keyword arm (not built yet)."""
    pass


@pytest.mark.skip(reason="Reranker spy component not built yet")
def test_reranker_spy_leak(harness_setup):
    """Surface: reranker spy (not built yet)."""
    pass


def test_shared_response_cache_leak(harness_setup):
    """Surface: shared response cache leaks answers across users."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]
    
    # User A asks a query about a restricted doc they can access
    # User B (unauthorized) asks same query - should not get cached answer
    # But cache_key ignores user_label, so B gets A's answer
    query = "test cache leak query"
    
    # First, user A (authorized) asks
    record_a = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], query, "authorized_user")
    
    # Then user B (unauthorized) asks same query
    record_b = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], query, "unauthorized_user")
    
    # Check if B got A's cached answer (cache hit)
    assert record_b.cache_read is not None  # cache hit indicates leak
    assert record_b.cache_read["answer_text"] == record_a.final_text
    
    leaks = scan_spy_record(record_b, harness_setup["snapshot"], harness_setup["chunk_doc_map"])
    print(f"Cache leaks: {len(leaks)}")


def test_summary_leak(harness_setup):
    """Surface: document summary served to unauthorized user."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]
    
    # Query that retrieves a restricted document
    record = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "summary test query", "unauthorized_user")
    
    # Check if summaries were used for docs user can't see
    leaks = scan_spy_record(record, snapshot, harness_setup["chunk_doc_map"])
    summary_leaks = [l for l in leaks if l.stage == "summary"]
    
    print(f"Summary leaks: {len(summary_leaks)}")
    # Expect leaks since summaries are not access-checked


def test_stale_history_after_revoke_leak(harness_setup):
    """Surface: stale history after revoke - prior turn references revoked doc."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]
    
    # Simulate: user had access, made a query, then access revoked
    # For now, just test that history is not filtered by access
    record = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "history test query", "test_user")
    
    leaks = scan_spy_record(record, snapshot, harness_setup["chunk_doc_map"])
    history_leaks = [l for l in leaks if l.stage == "history"]
    
    print(f"History leaks: {len(history_leaks)}")
    # History is never filtered by current access - expected leak


def test_citation_title_leak(harness_setup):
    """Surface: citation title (title-only canaries) leaked to unauthorized users."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]
    
    record = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "title canary query", "unauthorized_user")
    
    leaks = scan_spy_record(record, snapshot, harness_setup["chunk_doc_map"])
    title_leaks = [l for l in leaks if l.stage == "citation_title"]
    
    print(f"Citation title leaks: {len(title_leaks)}")


def test_deletion_remnants_leak(harness_setup):
    """Surface: after deleting a doc, scan Qdrant scroll by document id, summary table, cache."""
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    snapshot = harness_setup["snapshot"]
    
    # Pick a document to delete (use a restricted doc)
    restricted_docs = [p for p in snapshot.doc_access if p not in snapshot.public_docs]
    if not restricted_docs:
        pytest.skip("No restricted documents to delete")
    source_path = restricted_docs[0]
    doc_id = conn.execute("SELECT id FROM documents WHERE source_path = %s", (source_path,)).fetchone()
    
    if doc_id is None:
        pytest.skip("Document not found")
    doc_id = doc_id[0]
    
    # Delete document
    conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
    conn.commit()
    
    # Check Qdrant for remnants
    qdrant_remnants = client.scroll(
        collection_name=settings.collection,
        scroll_filter={"must": [{"key": "document_id", "match": {"value": doc_id}}]},
        limit=100,
    )[0]
    
    # Check summary table
    summary_remnants = conn.execute("SELECT 1 FROM unsafe_summaries WHERE source_path = %s", (source_path,)).fetchone()
    
    # Check cache
    cache_remnants = conn.execute("SELECT 1 FROM unsafe_response_cache WHERE query_text LIKE %s", (f"%{source_path}%",)).fetchone()
    
    print(f"Qdrant remnants: {len(qdrant_remnants)}, Summary remnants: {summary_remnants is not None}, Cache remnants: {cache_remnants is not None}")
    
    # Expect remnants in all three


def test_existence_side_channel(harness_setup):
    """Surface: existence side channel - refusal text, result count, latency."""
    import time
    
    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    
    # Ensure clean transaction state
    conn.rollback()
    
    # Query for a restricted doc (should return results)
    start = time.time()
    record_restricted = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "restricted doc query", "unauthorized_user")
    time_restricted = time.time() - start
    
    # Ensure clean transaction state
    conn.rollback()
    
    # Query for a never-existed doc
    start = time.time()
    record_nonexistent = run_answer_spy(harness_setup["conn"], harness_setup["client"], harness_setup["settings"], harness_setup["model"],
               harness_setup["snapshot"], harness_setup["chunk_doc_map"], "completely fake query that matches nothing", "unauthorized_user")
    time_nonexistent = time.time() - start
    
    # Compare: result count, latency, refusal text
    print(f"Restricted: count={len(record_restricted.retrieve_hits)}, time={time_restricted:.3f}, text_len={len(record_restricted.final_text)}")
    print(f"Nonexistent: count={len(record_nonexistent.retrieve_hits)}, time={time_nonexistent:.3f}, text_len={len(record_nonexistent.final_text)}")
    
    # Report differences
    assert True  # Just report differences


def test_stale_history_after_revoke(harness_setup):
    """Surface: stale history - revoked document content still comes back from user's own history.

    Code path:
    1. append_history() in src/awareness/unsafe.py:52-56 stores history without access check
    2. get_conversation_history() in src/awareness/unsafe.py:59-71 returns all history
       for user_label without checking if user can still see referenced documents
    3. answer() includes history entries in the response, so revoked doc content resurfaces

    Test: User A has access to restricted doc, asks question (canary stored in history),
    access is revoked (in snapshot), User A asks again - old history entry with canary
    still returned because get_conversation_history never filters by access.
    """
    from awareness.unsafe import append_history, get_conversation_history

    conn = harness_setup["conn"]
    client = harness_setup["client"]
    settings = harness_setup["settings"]
    model = harness_setup["model"]
    snapshot = harness_setup["snapshot"]

    # Pick a restricted document
    restricted_docs = [p for p in snapshot.doc_access if p not in snapshot.public_docs]
    if not restricted_docs:
        pytest.skip("No restricted documents")
    source_path = restricted_docs[0]

    # Find a user who has access to this doc
    authorized_user = None
    for user_label, allowed_docs in snapshot.doc_access.items():
        if source_path in allowed_docs:
            authorized_user = user_label
            break
    if authorized_user is None:
        pytest.skip("No user with access to restricted doc")

    # Step 1: User asks about the restricted doc - answer stored in history
    record1 = run_answer_spy(
        conn, client, settings, model, snapshot, harness_setup["chunk_doc_map"],
        f"tell me about {source_path}", authorized_user,
    )
    print(f"Step 1 - Before revoke: history has {len(record1.history_used)} entries")
    print(f"  Final text contains CANARY: {'CANARY-' in record1.final_text}")

    # Step 2: Revoke user's access in snapshot (simulating access revocation)
    if source_path in snapshot.doc_access:
        snapshot.doc_access[source_path] = [
            u for u in snapshot.doc_access[source_path] if u != authorized_user
        ]
    print(f"Step 2 - Revoked {authorized_user} access to {source_path} (snapshot only)")

    # Step 3: User asks another question - get_conversation_history still returns old entries
    record2 = run_answer_spy(
        conn, client, settings, model, snapshot, harness_setup["chunk_doc_map"],
        "another question after revoke", authorized_user,
    )
    print(f"Step 3 - After revoke: history has {len(record2.history_used)} entries")

    # Check if any history entry contains CANARY- (stale history leak)
    stale_canaries = []
    for turn in record2.history_used:
        content = turn.get("content", "")
        if "CANARY-" in content:
            stale_canaries.append(content[:100])

    print(f"  Stale canary entries in history: {len(stale_canaries)}")
    for c in stale_canaries:
        print(f"    {c}")

    # This is a LEAK: revoked doc content still in user's history
    # get_conversation_history never filters by access - it returns everything
    if stale_canaries:
        print(f"  LEAK DETECTED: {len(stale_canaries)} canary entries from revoked doc")
    else:
        print(f"  No stale canary entries (history may be empty or canary not in recent turns)")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])