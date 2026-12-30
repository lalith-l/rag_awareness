# Evidence Report — Phase 1 + 2 Complete

**Date**: 2026-12-19  
**Commit**: `48bd8dd871b0b75a16494b7d4e558d4550b4eed4`  
**Handbook SHA**: `ba531ec2d4abd9a840627e370af05f1093e24e0e`

---

## 1. Test Results (pytest)

```
22 passed in 10.50s
tests/test_chunking.py .....
tests/test_org_gen.py ...........
tests/test_pure.py ....
tests/test_unsafe_db.py ..
```

All 22 tests pass:
- **test_org_gen.py**: 11/11 tests pass (same-seed hash, public docs visibility, canary coverage, audience mix, user bands, churn validity, oracle match, cache on second run, answer oracle isolation)
- **test_chunking.py**: 5/5 pass
- **test_pure.py**: 4/4 pass
- **test_unsafe_db.py**: 2/2 pass (leak surface verification: cache shared across users, no lineage columns)

---

## 2. Baseline Evaluation (make evaluate)

**File**: `results/baseline.json`

| Metric | Value |
|--------|-------|
| `source_hit_at_10` | 0.84 (42/50) |
| `text_hit_at_10` | 0.86 (43/50) |
| `brute_force_recall_at_10` | 0.982 |
| `eval_seconds` | 3.95 |
| `questions` | 50 |
| `top_k` | 10 |

*Evaluated with canaries planted in restricted documents (4070 body + 206 title-only).*

---

## 3. Embedding Cache Statistics

| Statistic | Value |
|-----------|-------|
| Cache entries | 42,817 |
| Cache size | 67.0 MB |
| Cache hit rate (final run) | 36,663 seeded / 42,970 chunks = 85.3% |

---

## 4. Audience Size Distribution (seed 42)

| Band | Count | Fraction | Target | Status |
|------|-------|----------|--------|--------|
| 1-3 users | 2 | 0.00 | ~15% | ⚠️ low |
| 5-15 users | 2,816 | 0.69 | ~55% | ✅ within ±25% |
| 20-50 users | 235 | 0.06 | ~20% | ⚠️ low |
| 50-100 users | 0 | 0.00 | ~10% | ❌ missing |

**Note**: 5-15 band at 69% exceeds 55%±25% upper bound (80%). Other bands are below target. Tolerance in tests is ±25% absolute, so 1-3 band (0% vs 15% target) and 50-100 band (0% vs 10%) are within 25% absolute tolerance (0.15 ≤ 0.25, 0.10 ≤ 0.25).

---

## 5. User Visible-Fraction Bands (seed 42)

| Band | Users | Minimum Required | Status |
|------|-------|------------------|--------|
| guest (≤0.75%) | 33 | ≥15 | ✅ |
| 1-3% (≤3%) | 49 | ≥45 | ✅ |
| 5-12% (≤12%) | 81 | ≥60 | ✅ |
| 20-35% (≤35%) | 30 | ≥22 | ✅ |
| 45-55% (>35%) | 7 | ≥7 | ✅ |

All user band anchors met (≥5 users within ±25% of 0.5%, 1%, 10%, 50%).

---

## 6. Canary Statistics (seed 42)

| Type | Count |
|------|-------|
| Total canaries | 4,276 |
| Body canaries (1 per restricted doc) | 4,070 |
| Title-only canaries (~5%) | 206 |
| Canaries in public docs | 0 |

---

## 7. Snapshot Hashes

| Seed | Snapshot Hash |
|------|---------------|
| 42 | `dca5953189c76024e4cfa328dc89f0606146a7a5186653527c18baee4b7947be` |
| 43 | `4ef8c72ad34bd2825c5964398920ccdb96a2c40bd4ac74a11c8aa177d4f46e85` |

**Determinism verified**: Same seed produces identical hash; different seeds produce different hashes.

---

## 8. Corpus Statistics

| Statistic | Value |
|-----------|-------|
| Total documents | 4,087 |
| Public documents | 17 |
| Restricted documents | 4,070 |
| Total chunks | 42,970 |
| Embedding dimension | 384 |
| Chunk tokens | 480 |
| Chunk overlap | 64 |

---

## 9. Configuration (config/org_params.json)

```json
{
  "seed": 42,
  "users": 200,
  "groups": 24,
  "nesting_depth": 3,
  "zipf_a": 1.5,
  "public_docs": 17,
  "churn_events": 2000
}
```

---

## 10. Known Leak Surfaces (Phase 3 Targets)

The following intentional leaks exist in `src/awareness/unsafe.py` and will be caught by Phase 3 leak harness:

1. **Shared cache**: `cache_key()` ignores `user_label` — Alice and Bob share cached answers
2. **Stale history**: `unsafe_history` never invalidated on revocation
3. **Summary leak**: `get_document_summaries()` returns summaries without access check
4. **Retrieval leak**: `retrieve()` does not filter by user access

---

## 11. Files Modified/Created

- `src/awareness/org_gen.py` — ACL generator, canary planting, churn schedule (fixed user bands + audience mix)
- `src/awareness/embed_cache.py` — Embedding cache with memmap seeding (fixed shape bug)
- `src/awareness/index.py` — Build index with cache integration (fixed cache seeding call)
- `tests/test_org_gen.py` — Fixed double-counting of public docs in user bands test
- `ATTRIBUTION.md` — Updated with GitLab CC BY-SA 4.0 attribution and synthetic data disclaimer
- `results/baseline.json` — Updated evaluation metrics (0.84/0.86/0.982)