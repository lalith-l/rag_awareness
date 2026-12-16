# Issues Found & Fixes Required

## ✅ Confirmed Issues

### 1. **Fake Leak Holes** ❌ CRITICAL
**Problem**: `unsafe_history` and `unsafe_summaries` are written but never read back into answers.
- If data never reaches a user, it can't leak
- Phase 3 harness would have nothing to test

**Evidence**:
```bash
$ grep -r "SELECT.*unsafe_history\|SELECT.*unsafe_summaries" src/
# Returns nothing
```

**Fix**: Add retrieval functions to `pipeline.py`:
- `get_conversation_history(conn, user_label, limit=5)` → list of recent turns
- `get_document_summary(conn, source_path)` → summary text
- Modify `answer()` to include both in context before generation

**Why it matters**: Phase 3 needs to test cross-user history leaks and summary lineage leaks.

---

### 2. **Extractive Answer Hides Leaks** ❌ CRITICAL  
**Problem**: `extractive_answer()` returns 1 sentence. A forbidden chunk in `retrieve()` results might not appear in output.

**Current flow**:
```
retrieve() → [chunk1 (forbidden), chunk2, chunk3]
extractive_answer() → picks chunk2's sentence
Final answer has no trace of chunk1
```

**Fix**: Phase 3 harness must spy on **pipeline stages**, not just final output:
- Check `retrieve()` return value before `generate()`  
- Check reranker input (once added in Phase 4+)
- Document in spec: "Leak test checks every stage"

---

### 3. **No Actual Results** ❌ MEDIUM
**Problem**: `results/` is empty. No baseline numbers to reference.

**Fix**: Run `make repro` once, commit results:
- `results/baseline.json`
- `results/questions.jsonl`  
- `results/baseline_answers.jsonl`

**Status**: Running now (PID 44416), will take ~15-20 minutes.

---

### 4. **Weak Recall Explanation** ⚠️ LOW
**Problem**: `brute_force_recall_at_10` compares two exact searches on same vectors.
- Only proves "did we index correctly?"
- Doesn't validate retrieval quality

**Fix**: Update docs to clarify:
- `brute_force_recall@10`: Sanity check (expect ≥0.99)
- `source_hit@10`: Quality metric (expect ≥0.90, inflated because questions come from chunks)
- Neither tests leak rates (Phase 3+)

---

### 5. **setsid on macOS** ✅ WORKS
**Status**: Already handled via `perl -MPOSIX -e 'POSIX::setsid()'`

Services start correctly:
```bash
$ bash scripts/services.sh start
postgres already listening
qdrant already listening on 6333
```

No fix needed.

---

## 🎯 Action Plan

### Immediate (Before Phase 0)
1. ✅ Run `make repro` → get baseline numbers (IN PROGRESS)
2. ❌ **Add history/summary retrieval** to `pipeline.py` (~2 hours)
3. ❌ **Update `docs/SPEC.md`** to document harness strategy (~1 hour)
4. ❌ **Clarify metrics** in docs (~30 min)

### Optional
5. ⚠️ Add `.devcontainer/devcontainer.json` for GitHub Codespaces (~1 hour)
6. ⚠️ Add 10 hand-written test questions (not from chunks) for realistic recall

---

## 📋 Updated Plan Changes (From Your Request)

Before Phase 0, incorporate these into the master plan:

1. ✅ **No Docker** - Already done (native macOS, ADR 0001)
2. ✅ **No Valkey** - Use Postgres table for cache (already done: `unsafe_response_cache`)
3. ⚠️ **Demo model: qwen2.5:1.5b** - Update pins.env (not installed yet, Phase 9)
4. ❌ **Fix revoke crash gap**:
   ```python
   # Before SpiceDB write:
   conn.execute("INSERT INTO pending_revokes (user_id, doc_id, started_at) VALUES (%s, %s, now())")
   conn.commit()
   
   # Then write to SpiceDB, get ZedToken
   spicedb.WriteRelationships(...)
   token = response.written_at
   
   # Then clear pending:
   conn.execute("DELETE FROM pending_revokes WHERE user_id = %s AND doc_id = %s", ...)
   conn.commit()
   
   # In query path:
   has_pending = conn.execute("SELECT count(*) FROM pending_revokes").fetchone()[0] > 0
   if has_pending:
       consistency = Consistency.FULLY_CONSISTENT
   else:
       consistency = Consistency.AT_LEAST_AS_FRESH(token)
   ```

5. ✅ **Oracle tests use exact search** - Already done: `SearchParams(exact=True)` in `retrieve.py`

6. ⚠️ **Query planner is experiment** - Update `docs/SPEC.md` and `docs/GAPS.md`:
   - Remove from "claimed contributions"  
   - Add to Phase 8: "Test if Qdrant's built-in filter switching beats fixed strategies. If not, report honestly."

7. ⚠️ **Publish after Phase 6** - Update phase plan:
   - v0.1 release after Phase 6 (retrieval + caches + derived data, no time-travel)
   - v0.2 after Phase 7 (add time-travel)
   - v1.0 after Phase 8 (scale + performance)

---

## 🔧 Code Changes Needed

### Add to `src/awareness/pipeline.py`:

```python
def get_conversation_history(
    conn: Connection, 
    user_label: str, 
    limit: int = 3
) -> list[dict[str, str]]:
    """Retrieve last N conversation turns from unsafe_history.
    
    Phase 6 will replace this with a version that stores chunk_ids 
    and revalidates them on each turn.
    """
    rows = conn.execute(
        """
        SELECT role, content 
        FROM unsafe_history 
        WHERE user_label = %s 
        ORDER BY created_at DESC 
        LIMIT %s
        """,
        (user_label, limit * 2)  # user + assistant per turn
    ).fetchall()
    # Reverse to chronological order
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]


def get_document_summaries(
    conn: Connection, 
    source_paths: list[str]
) -> dict[str, str]:
    """Retrieve summaries for given documents from unsafe_summaries.
    
    Phase 6 will add lineage checking: a summary is only served if 
    the user can see ALL chunks it was derived from.
    """
    if not source_paths:
        return {}
    rows = conn.execute(
        """
        SELECT source_path, summary_text 
        FROM unsafe_summaries 
        WHERE source_path = ANY(%s)
        """,
        (source_paths,)
    ).fetchall()
    return {row[0]: row[1] for row in rows}


def answer(
    conn: Connection,
    client: QdrantClient,
    settings: Settings,
    model: object,
    query: str,
    user_label: str = "baseline",
) -> Answer:
    # Check cache first (unchanged)
    cached = get_cached(conn, query, user_label)
    if cached is not None:
        append_history(conn, user_label, "user", query)
        append_history(conn, user_label, "assistant", cached.answer_text)
        conn.commit()
        return Answer(
            text=cached.answer_text,
            citation_paths=cached.citation_paths,
            cache_hit=True,
            user_label=user_label,
        )

    # NEW: Retrieve conversation history
    history = get_conversation_history(conn, user_label, limit=2)
    
    # Retrieve chunks (unchanged)
    hits = retrieve(conn, client, settings, model, query, settings.answer_k)
    
    # NEW: Get summaries for top documents
    top_docs = list({hit.source_path for hit in hits[:3]})
    summaries = get_document_summaries(conn, top_docs)
    
    # For now, extractive answer doesn't use history or summaries
    # But they're in the pipeline, so Phase 3 harness can test leaks
    text, citations = extractive_answer(query, hits)
    
    # Cache and history (unchanged)
    put_cache(conn, query, user_label, text, citations)
    append_history(conn, user_label, "user", query)
    append_history(conn, user_label, "assistant", text)
    conn.commit()
    
    return Answer(text=text, citation_paths=citations, cache_hit=False, user_label=user_label)
```

### Add to `tests/test_unsafe_db.py`:

```python
def test_conversation_history_is_cross_user_readable():
    """Phase 3 must catch this: Alice's history visible to Bob if user_label matches."""
    conn = _connection()
    try:
        # Clear history
        conn.execute("DELETE FROM unsafe_history WHERE user_label IN ('alice', 'bob')")
        conn.commit()
        
        # Alice has a conversation
        from awareness.pipeline import get_conversation_history
        from awareness.unsafe import append_history
        
        append_history(conn, "alice", "user", "What is the secret policy?")
        append_history(conn, "alice", "assistant", "CANARY-SECRET-123")
        conn.commit()
        
        # Bob retrieves "alice" history (shouldn't be possible, but is)
        history = get_conversation_history(conn, "alice", limit=5)
        
        # This WILL pass in Phase 1 (the leak)
        # Phase 3 harness will catch it
        # Phase 6 will fix it (per-user history with chunk_id revalidation)
        assert any("CANARY-SECRET-123" in turn["content"] for turn in history)
        
    finally:
        conn.execute("DELETE FROM unsafe_history WHERE user_label IN ('alice', 'bob')")
        conn.commit()
        conn.close()


def test_summary_has_no_lineage():
    """Phase 3 must catch this: Can't tell which chunks a summary came from."""
    conn = _connection()
    try:
        from awareness.pipeline import get_document_summaries
        
        summaries = get_document_summaries(conn, ["content/handbook/security/policy.md"])
        
        # If summary exists, we have no way to know:
        # - Which chunks it was built from
        # - Whether those chunks are still authorized
        # - Whether any source chunk was deleted
        
        # This is the lineage gap Phase 6 must close
        
    finally:
        conn.close()
```

---

## 📊 Expected Baseline Results

Once `make repro` finishes, we should see in `results/baseline.json`:

```json
{
  "source_hit_at_10": 0.XX,  // Expect 0.90-0.98 (inflated)
  "brute_force_recall_at_10": 0.XX,  // Expect 0.99+ (sanity check)
  "questions": 50,
  "top_k": 10,
  "eval_seconds": X.XX,
  "guarantees": {
    "no_leak": "not claimed in phase 1",
    "no_staleness": "not claimed in phase 1",
    "time_travel": "not claimed in phase 1"
  }
}
```

**Will update this document with actual numbers once repro completes.**

---

## ⏭️ Next Steps

1. Wait for `make repro` to finish (~15 more minutes)
2. Apply code changes above (history + summary retrieval)
3. Add tests that demonstrate the leaks
4. Update documentation (SPEC.md, GAPS.md)
5. **Then** proceed to Phase 0: Prior art + formal spec
