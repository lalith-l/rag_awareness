# Current Project State - Phase 1 Files

## What Already Exists

This is a **Phase 1 baseline RAG implementation** with **intentional security holes** that Phase 3's harness must detect. It's native macOS (no Docker), runs on 8GB RAM with ~10GB free disk.

---

## Documentation Files

### `/README.md`
- Project overview stating this is Phase 1 with no permissions
- Links to `docs/SPEC.md` and `docs/GAPS.md`
- Instructions: `make repro` rebuilds everything
- States corpus is GitLab Handbook (CC BY-SA 4.0)
- Explains metrics: `source_hit_at_10` and `brute_force_recall_at_10`

### `/docs/SPEC.md`
- Defines the 3 guarantees (no leak, no staleness, time-travel)
- States Phase 1 implements **none** of them
- Threat model (in-scope and out-of-scope attacks)
- Lists claimed contributions vs prior art
- Decisions: SpiceDB on Postgres, Valkey (not Redis), Qdrant, group capability labels
- Phase 1 boundary: handbook HEAD only, 480 tokens/chunk, exact search, extractive answers
- Three unsafe tables documented as intentional holes

### `/docs/GAPS.md`
- Table comparing what already exists vs what this project measures
- Warden: 3-gate retrieval, stale revocation safety
- VaultRAG: ACL in query
- Filtered-ANN literature: ACORN, Filtered-DiskANN
- States what's NOT claimed (custom HNSW, prompt injection defense, etc.)

### `/docs/adr/0001-native-macos-no-docker.md`
- Decision: Run Postgres via Homebrew, Qdrant from pinned binary
- Rationale: 8GB RAM, 10GB free disk can't afford Docker images
- SpiceDB and Valkey deferred to later phases (also native binaries)

### `/docs/adr/0002-exact-search-extractive-answers.md`
- Decision: Qdrant exact search (not approximate) for reproducibility
- Chunk with model tokenizer (480 tokens, 64 overlap)
- Extractive answers (sentence selection) because no disk space for LLM
- `brute_force_recall_at_10` compares Qdrant vs numpy memmap oracle

---

## Configuration Files

### `/config/pins.env`
Pinned versions for reproducibility:
- Qdrant: 1.20.3 (checksum verified)
- Handbook: `ba531ec2d4abd9a840627e370af05f1093e24e0e`
- Embedding: `BAAI/bge-small-en-v1.5` (384d, MIT license)
- Chunk: 480 tokens, 64 overlap
- Questions: 50 generated, seed 42, top-10 retrieval, 5 for answers
- Postgres DB: `awareness`
- Qdrant: collection `chunks`, ports 6333/6334

### `/pyproject.toml`
Dependencies (no PyTorch):
- `fastembed>=0.6` (ONNX embeddings)
- `numpy>=2.1`
- `psycopg[binary]>=3.2`
- `qdrant-client>=1.13`
- Dev: `pytest>=8.3`

Python: 3.11 only

### `/Makefile`
Targets:
- `make services` - Start Postgres and Qdrant via script
- `make sync` - Install Python deps with `uv`
- `make test` - Run pytest
- `make repro` - Full rebuild (ingest, embed, eval)
- `make evaluate` - Reprint metrics without re-embedding

---

## Infrastructure Files

### `/scripts/services.sh`
Bash script that:
- Starts Homebrew Postgres 16 if not running
- Creates `awareness` database if missing
- Downloads Qdrant 1.20.3 binary (checksum verified) to `var/bin/`
- Starts Qdrant with 2 workers (8GB RAM limit)
- Uses `setsid` so services survive script exit
- Checks free space (refuses if < 3GiB)

### `/sql/schema.sql`
Phase 1 tables:
- `documents`: source_path, title, git_sha, word_count
- `chunks`: document_id, ordinal, heading, text, token_count
- **`unsafe_response_cache`**: cache_key, query_text, answer_text, citation_paths (NO user column - shared across users)
- **`unsafe_summaries`**: source_path, summary_text (NO chunk lineage)
- **`unsafe_history`**: user_label, role, content (raw text, NO chunk_ids for revalidation)
- `corpus_meta`: key-value for handbook SHA, counts

**These 3 unsafe tables are the Phase 3 leak surfaces.**

---

## Python Source Code

### `/src/awareness/__init__.py`
Package docstring: "Baseline RAG. Phase 1 has no authorization."

### `/src/awareness/config.py`
- `repo_root()`: Find project root by looking for `config/pins.env`
- `load_pins()`: Parse pins.env into dict
- `Settings` class: Properties for all configuration (database name, paths, model settings, etc.)
- Derives paths: handbook_dir, var_dir, model_dir, embedding_dir, results_dir

### `/src/awareness/db.py`
Postgres utilities:
- `connect()`: Connect to `awareness` database
- `schema_ready()`: Check if `chunks` table exists
- `apply_schema()`: Execute SQL from file (splits on semicolons, skips comments)
- `ensure_schema()`: Apply if not ready
- `reset_database()`: DROP CASCADE + CREATE SCHEMA + apply
- `set_meta()`, `get_meta()`: Read/write corpus_meta table

### `/src/awareness/corpus.py`
GitLab handbook checkout:
- `handbook_sha()`: Get current git SHA
- `ensure_handbook()`: Clone or verify pinned SHA
  - Sparse checkout of `content/handbook` only
  - Refuses to silently change corpus if SHA mismatch
  - Uses `--filter=blob:none` for smaller clone

### `/src/awareness/chunking.py`
Markdown → token windows:
- `prepare_markdown()`: Extract title from front matter, remove shortcodes/images/HTML comments
- `split_sections()`: Split on h2/h3 headings (doesn't cross sections)
- `token_windows()`: Sliding window with overlap (drops tiny tail if < 32 tokens)
- `chunk_body()`: Main function - splits sections, tokenizes, windows, returns `ChunkDraft` objects
- Uses model's tokenizer so chunks don't get truncated during embedding
- **Tokenizer protocol**: `encode_spans(text) -> list[tuple[start, end]]` for character offsets

### `/src/awareness/embeddings.py`
fastembed wrapper (ONNX, no PyTorch):
- `load_model()`: Load `BAAI/bge-small-en-v1.5` via fastembed, CPU-only, 2 threads
- `tokenizer_for()`: Extract tokenizer from model, wrap in `_FastembedTokenizer`
- `embed_passages()`: Batch embed, L2-normalize to unit vectors
- `embed_query()`: Single query embed with bge query prefix (via `model.query_embed`)
- Environment setup: 2 OMP threads, disable tokenizers parallelism, set cache path

### `/src/awareness/ingest.py`
Load handbook into Postgres:
- `iter_markdown()`: Find all .md files recursively
- `ingest_handbook()`: For each file:
  - Parse markdown, chunk with tokenizer
  - Insert into `documents` and `chunks`
  - Insert **unsafe summary** (first chunk, 80 words, NO lineage)
  - Batch commit every 500 files
  - Write metadata: handbook_sha, document_count, chunk_count
- Returns stats dict

### `/src/awareness/index.py`
Build vector index + oracle:
- `qdrant_client()`: Connect to Qdrant
- `recreate_collection()`: Delete + create with cosine distance
- `build_index()`: 
  - Fetch all chunks from Postgres
  - Batch embed (size 64)
  - Write to **memmap** (`var/embeddings/vectors.f32` + `ids.npy`) - this is the oracle
  - Write to **Qdrant** (payload: chunk_id, document_id, source_path, title)
  - Write metadata JSON
  - Both have same L2-normalized vectors
- `load_oracle()`: Load memmap + ids, verify handbook SHA and model match

### `/src/awareness/retrieve.py`
Candidate retrieval (no authorization yet):
- `Hit` dataclass: chunk_id, text, heading, source_path, title, score
- `search_ids()`: Query Qdrant with `SearchParams(exact=True)`, return (chunk_id, score) tuples
- `load_hits()`: Fetch chunk text from Postgres for given IDs
- `retrieve()`: Embed query, search Qdrant, load hits

### `/src/awareness/ranking.py`
Oracle for exact recall:
- `top_k_ids()`: Brute-force cosine similarity (numpy dot product), sort, return top-k IDs
  - Ties broken by smaller chunk ID (deterministic)
- `set_recall()`: Overlap between two lists / size of reference list

### `/src/awareness/generate.py`
Extractive answer (no LLM):
- `sentences()`: Split text on `[.!?]`, filter by word count (4-60), skip tables
- `extractive_answer()`: Find sentence with most word overlap with query
  - Ties broken by position (earlier wins)
  - Returns (sentence, [unique source_paths])

### `/src/awareness/pipeline.py`
**The main answer function** that Phase 3+ will extend:
- `Answer` dataclass: text, citation_paths, cache_hit, user_label
- `answer()`: 
  1. Check **unsafe cache** (shared across users)
  2. If miss: retrieve → extract answer → put cache
  3. Append to **unsafe history** (raw text)
  4. Commit and return
- **This is the pipeline every phase extends**

### `/src/awareness/unsafe.py`
**Intentional leak surfaces** (DO NOT "clean up" before Phase 3):
- `cache_key()`: SHA256 of normalized query, **ignores user_label** - Alice and Bob share cache
- `get_cached()`: Read from `unsafe_response_cache`
- `put_cache()`: Write to `unsafe_response_cache` (upsert)
- `append_history()`: Write to `unsafe_history` (raw text, no chunk IDs)
- **Docstring**: "Phase 3's harness has to fail on these. Phase 6 replaces them."

### `/src/awareness/evaluate.py`
Baseline metrics:
- `pick_sentence()`: Extract usable sentence from chunk (12-35 words, 70%+ letters, no URLs/tables)
- `build_questions()`: Sample 50 chunks, extract one sentence each (seeded)
- `evaluate()`:
  - Load oracle (memmap)
  - For each question: query Qdrant + oracle, compare top-10
  - Metrics: `source_hit_at_10` (source chunk in top-10), `brute_force_recall_at_10` (Qdrant vs oracle overlap)
  - Run 5 sample answers through `answer()` pipeline
  - Write JSON: `results/baseline.json`, `questions.jsonl`, `baseline_answers.jsonl`
  - States guarantees: "not claimed in phase 1"

### `/src/awareness/cli.py`
CLI commands:
- `repro()`: Full rebuild
  - Check disk space (refuse if < 3GiB)
  - Start services
  - Ensure handbook
  - Load model, reset DB, ingest, build index, evaluate
  - Write results, fail if `brute_force_recall_at_10 < 0.99`
- `evaluate_only()`: Reprint metrics without re-embedding
- `main()`: argparse for `repro` or `evaluate`

### `/src/awareness/__main__.py`
Entry point: calls `cli.main()`

---

## Test Files

### `/tests/test_chunking.py`
Tests for chunking logic:
- Front matter removal, shortcode removal
- Token windows with overlap, dropping tiny tail
- Chunks don't cross headings
- Text keeps original casing (tokenizer is uncased but stored text isn't)

### `/tests/test_pure.py`
Pure function tests (no DB):
- `top_k_ids()`: Tie-breaking by smaller ID
- `set_recall()`: Overlap calculation
- `extractive_answer()`: Sentence selection by word overlap
- **`cache_key()`: Verifies that user is ignored** (the leak)

### `/tests/test_unsafe_db.py`
Database tests that **lock in the leak surfaces**:
- Checks schema: `unsafe_response_cache` has NO `user_label` column
- Checks schema: `unsafe_summaries` has NO `chunk_id` column
- Checks schema: `unsafe_history` has `content` (raw text)
- **Test: Alice puts cache, Bob reads same answer** (the shared cache leak)
- Requires running Postgres

---

## What This Implementation Does

### Working Features (Phase 1 Complete)
1. **Corpus management**: Clone/verify GitLab handbook at pinned SHA
2. **Chunking**: Markdown → 480-token windows, heading-aware, no cross-section splits
3. **Embedding**: fastembed (ONNX), `bge-small-en-v1.5`, L2-normalized, CPU-only
4. **Dual indexing**: Same vectors in Qdrant (exact search) and memmap oracle
5. **Retrieval**: Top-k by cosine similarity, load hits from Postgres
6. **Answer generation**: Extractive (sentence with most query word overlap)
7. **Evaluation**: 50 seeded questions, `source_hit_at_10`, `brute_force_recall_at_10`
8. **Reproducibility**: Pinned versions, fixed seeds, one-command rebuild

### Intentional Holes (For Phase 3 Harness)
1. **Shared cache**: `unsafe_response_cache` has no user column - Alice and Bob share answers
2. **No summary lineage**: `unsafe_summaries` doesn't track source chunks
3. **Raw history**: `unsafe_history` stores text, not chunk IDs (can't revalidate on permission change)
4. **No authorization**: Single user, no SpiceDB, no ACL checks

### Not Yet Implemented
- SpiceDB integration (Phase 4)
- Authorization checks (Phase 4)
- Live check with ZedTokens (Phase 5)
- Safe caches with dependency tracking (Phase 6)
- Summary lineage (Phase 6)
- Conversation revalidation (Phase 6)
- Citation safety (Phase 6)
- Time-travel / versioning (Phase 7)
- 1M chunk scale (Phase 8)
- Query planner (Phase 8, experiment only)
- Demo UI (Phase 9)

---

## Key Design Decisions Already Made

1. **Native services, no Docker** - 8GB RAM, 10GB disk can't afford images
2. **Exact search in Phase 1** - Approximate search would make baseline unreproducible
3. **Extractive answers** - No disk space for 3B model weights
4. **Oracle via memmap** - `brute_force_recall_at_10` proves Qdrant matches expected vectors
5. **Unsafe tables are intentional** - Tests lock them in place so "cleanup" doesn't delete the bug
6. **Handbook HEAD only** - Git history comes in Phase 7
7. **480 token chunks** - bge-small truncates at 512; stay under to avoid silent data loss
8. **One answer path** - `pipeline.answer()` is the only function; eval and later UI call it

---

## File Count Summary
- **Documentation**: 5 files (README, SPEC, GAPS, 2 ADRs)
- **Configuration**: 4 files (pins.env, pyproject.toml, Makefile, services.sh)
- **SQL**: 1 file (schema.sql)
- **Python source**: 15 files (1 package + 14 modules)
- **Tests**: 3 files
- **Total**: 28 tracked files in git

---

## What This Enables

This baseline lets Phase 2-9 proceed with:
1. **A reproducible corpus** (pinned handbook SHA)
2. **Known unsafe surfaces** (3 tables that will leak)
3. **A working pipeline** (`answer()` function to extend)
4. **Evaluation infrastructure** (question generation, oracle comparison)
5. **Service management** (native Postgres + Qdrant)

**Next step**: Phase 0 (prior art + formal spec), then Phase 2 (synthetic org generator), then Phase 3 (leak harness that fails on these holes).
