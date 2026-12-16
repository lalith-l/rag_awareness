# Critical Fixes Required Before Phase 0

## Issue 1: Fake Leak Holes - Data Written But Never Served ❌

### Problem
- `unsafe_history` table: Written by `pipeline.answer()` via `append_history()`, but **never read back**
- `unsafe_summaries` table: Written by `ingest.py`, but **never served in answers**
- If data is never served, it can't leak → Phase 3 harness would have nothing to catch

### Evidence
```bash
$ grep -r "unsafe_history\|unsafe_summaries" src/ --include="*.py" | grep -v "INSERT\|append_history"
# Returns nothing - no SELECT queries on these tables
```

### Fix Required
Add to `pipeline.py`:

**A. Conversation history retrieval**
```python
def get_conversation_history(conn: Connection, user_label: str, limit: int = 5) -> list[dict]:
    """Retrieve last N turns from unsafe_history. Phase 6 will revalidate chunk_ids instead."""
    rows = conn.execute(
        "SELECT role, content FROM unsafe_history WHERE user_label = %s ORDER BY created_at DESC LIMIT %s",
        (user_label, limit * 2)  # user + assistant per turn
    ).fetchall()
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]

def answer(...):
    # BEFORE retrieve(), add:
    history = get_conversation_history(conn, user_label, limit=2)
    # Include history in prompt context (even though extractive answer doesn't use it yet)
```

**B. Summary serving**
```python
def get_document_summary(conn: Connection, source_path: str) -> str | None:
    """Retrieve unsafe summary. Phase 6 will check lineage before serving."""
    row = conn.execute(
        "SELECT summary_text FROM unsafe_summaries WHERE source_path = %s",
        (source_path,)
    ).fetchone()
    return row[0] if row else None

def answer(...):
    # AFTER retrieve(), add summaries to context:
    for hit in hits[:3]:  # top 3 documents
        summary = get_document_summary(conn, hit.source_path)
        if summary:
            # Prepend to hit text or add to separate context section
            pass
```

### Why This Matters
- Phase 3 harness needs to test: "Alice queries → history includes chunk X → revoke X → Bob queries same thing → does Bob see X in history?"
- Phase 3 harness needs to test: "Summary built from restricted chunks → unauthorized user queries topic → does summary leak?"
- Without reading these back, the leak surfaces don't exist

---

## Issue 2: Extractive Answer Hides Retrieval Leaks ❌

### Problem
`generate.extractive_answer()` returns **only 1 sentence**. A forbidden chunk could be in `hits` but not in the output sentence → harness misses the leak.

### Current Pipeline
```python
def answer(...):
    hits = retrieve(...)  # Could include forbidden chunks
    text, citations = extractive_answer(query, hits)  # Only 1 sentence from hits
    # If forbidden chunk wasn't the best sentence, it disappears
```

### Fix Required
Phase 3 harness must check **inputs to each stage**, not just final output:

```python
# In tests/test_leak_harness.py (Phase 3):
def test_retrieval_leak():
    # Spy on retrieve() return value BEFORE generate step
    with patch('awareness.pipeline.retrieve') as mock_retrieve:
        mock_retrieve.return_value = [
            Hit(chunk_id=FORBIDDEN_CHUNK, ...),  # User shouldn't see this
            Hit(chunk_id=ALLOWED_CHUNK, ...)
        ]
        answer_result = answer(conn, client, settings, model, "query", user_label="bob")
        
        # MUST check: did retrieve() return forbidden chunk?
        retrieved_ids = [hit.chunk_id for hit in mock_retrieve.return_value]
        assert FORBIDDEN_CHUNK not in retrieved_ids, "Retrieval leak: forbidden chunk returned"
        
        # Also check final answer (but this alone is insufficient)
        assert "forbidden content" not in answer_result.text
```

### Also Needed
Document in `docs/SPEC.md`:
> The leak test checks every stage: candidate generation (Qdrant results), post-filter (hits passed to reranker), and final output. A chunk that reaches the answer stage but isn't in the final sentence still counts as a leak.

---

## Issue 3: No Actual Results - Need Real Numbers ❌

### Problem
`results/` directory is empty. We need baseline metrics from a real `make repro` run.

### Fix Required
Run once and commit results:

```bash
cd /Users/lalithkumargn/Desktop/Awarness_rag
make repro
# Wait ~10-20 minutes for handbook ingest + embedding
```

Expected output files:
- `results/baseline.json` - Metrics with actual numbers
- `results/questions.jsonl` - 50 generated questions
- `results/baseline_answers.jsonl` - 5 sample answers

### Why This Matters
- README claims reproducibility but shows no reference numbers
- Phase 0 spec should state actual baseline: "source_hit_at_10 = 0.XX, brute_force_recall = 0.XX"
- Reviewers need to see real performance, not "about 0.85-0.95"

**Action**: I should run this now if services are up and there's enough disk space.

---

## Issue 4: Weak Recall Check - Circular Validation ❌

### Problem
`brute_force_recall_at_10` compares Qdrant exact search vs numpy exact search **on the same vectors**.
- This only proves: "did we index what we computed?"
- Doesn't validate retrieval quality

### Current Metric
```python
# evaluate.py
brute = top_k_ids(vectors, ids, vector, k=10)  # numpy exact
qdrant = search_ids(client, settings, vector, k=10)  # Qdrant exact
overlap = set_recall(qdrant, brute)
# overlap should be ~1.0 if Qdrant stored vectors correctly
```

This is a **sanity check**, not a quality metric.

### Real Quality Metric
`source_hit_at_10` is better but inflated:
- Question is a sentence copied from chunk X
- Test: is chunk X in top-10?
- **Expected**: Very high (0.95+) because query literally came from that chunk
- **Weakness**: Doesn't test real user questions

### Fix for Docs
In `docs/SPEC.md`, reframe:

> **Metrics:**
> - `brute_force_recall_at_10`: Sanity check that Qdrant indexed the vectors we computed (expect ≥0.99)
> - `source_hit_at_10`: Retrieval quality on seeded questions where the query is a sentence from the source chunk (expect ≥0.90, inflated by design)
> - Neither metric tests real user questions or leak rates; those come in Phase 3+

### Optional Improvement (Phase 1)
Add 10 hand-written questions that DON'T come from chunks:
```python
REAL_QUESTIONS = [
    "How does GitLab handle remote work?",
    "What is the PTO policy?",
    # ... 8 more
]
# Manually label expected source documents
# Report recall@10 on these (expect lower, more realistic)
```

---

## Issue 5: setsid Availability on macOS ✅

### Status
**Already handled correctly** - `scripts/services.sh` uses `perl -MPOSIX -e 'POSIX::setsid()'` which works on macOS.

Verified:
```bash
$ bash scripts/services.sh start
postgres already listening
database awareness exists
qdrant 1.20.3 already installed
qdrant already listening on 6333
```

No fix needed.

---

## Additional Note: GitHub Codespaces + Colab Strategy ✅

### Decision
- **Development**: GitHub Codespaces (avoid local 8GB RAM limit)
- **Heavy embedding**: Google Colab (1M chunks in Phase 8)
- **Local Mac**: Browser only

### Implementation
1. Create `.devcontainer/devcontainer.json` for Codespaces:
```json
{
  "name": "Awareness RAG",
  "image": "mcr.microsoft.com/devcontainers/python:3.11",
  "features": {
    "ghcr.io/devcontainers/features/postgres:1": {"version": "16"}
  },
  "postCreateCommand": "pip install uv && make sync",
  "forwardPorts": [5432, 6333, 6334]
}
```

2. Update `scripts/services.sh` to detect Codespaces:
```bash
if [ -n "$CODESPACES" ]; then
  # Use system postgres in codespace
  PG_DATA="/var/lib/postgresql/data"
  PG_CTL="pg_ctl"
fi
```

3. Add `notebooks/embed_1m_colab.ipynb` for Phase 8:
- Load Wikipedia dataset
- Batch embed with GPU
- Save as numpy arrays
- Download to Codespaces

---

## Summary: What Must Be Fixed Before Phase 0

| Issue | Status | Priority | Effort |
|-------|--------|----------|--------|
| 1. History/summaries never read | ❌ MUST FIX | HIGH | ~2 hours - add retrieval functions |
| 2. Extractive answer hides leaks | ❌ DOCUMENT | HIGH | ~1 hour - update spec + test design |
| 3. No actual results | ❌ RUN | MEDIUM | ~20 min - `make repro` |
| 4. Weak recall explanation | ❌ DOCUMENT | LOW | ~30 min - update docs |
| 5. setsid on macOS | ✅ WORKS | N/A | Done |
| 6. Codespaces setup | ⚠️ OPTIONAL | LOW | ~1 hour - devcontainer config |

---

## Recommended Order

1. **Run `make repro`** to get baseline numbers (do this first so we know current state)
2. **Fix history/summaries** - add read functions so leak surfaces are real
3. **Document extractive answer issue** - update spec to clarify harness must check pipeline stages
4. **Update recall explanation** - clarify what each metric proves
5. **(Optional) Add Codespaces config** - if you want to develop in browser

After these fixes, **then** proceed to Phase 0 (prior art + formal spec).
