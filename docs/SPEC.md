# Spec

A retrieval-augmented generation system for one company knowledge base whose documents have different audiences. Three guarantees define done. Phase 1 implements none of them. It exists so later phases have a reproducible corpus and a pipeline with the leak holes still open.

## Guarantees

**No leak.** A user never receives information derived from a document they may not see, through retrieval, reranking, caches, summaries, conversation history, citations, or deletion remnants. Result phrasing, once measured: zero leaks observed under the stated threat model across N adversarial tests. This is not a proof that the system cannot leak.

**No staleness.** Revoking access or deleting a document takes effect on the next query that starts after the caller holds the SpiceDB ZedToken for that write. That includes caches and summaries. Physical removal from the index is a separate, slower number (time-to-purge). A query already inside an authorization check may still return the old document. In-flight requests are outside the v1 guarantee.

**Time-travel.** “What did the policy say last March?” is answered from the chunk version whose validity interval contains that date. The user’s permissions are the permissions they have now, not the permissions they had in March. One version of a document reaches the model.

## Threat model

In scope once the later phases exist: unauthorized chunks from vector or keyword search, a reranker that sees text before the check, shared caches, summaries and other derived data, conversation history, citation titles, existence signals in refusal text and result counts, and deletion leftovers in the index, caches, summaries, and logs.

Out of scope, including for the final write-up: prompt injection inside documents, embedding inversion, memorization from model training, a compromised administrator, and timing side channels. Timing may be measured. It will not be claimed as zero.

The index is a candidate generator. Before text reaches the generator, every candidate is checked against SpiceDB with `at_least_as_fresh` set to the newest ZedToken the app has stored. SpiceDB’s default `minimize_latency` misses recent writes and fails the revocation guarantee. That check is not in Phase 1.

## What is claimed

The claims worth building are a property-based leak harness, ZedToken revocation while the index is paused, derived-data leaks (cache, summary, history, citations), as-of answers on GitLab handbook history, and an honest latency/recall curve at about 1M chunks. Filtered approximate nearest neighbor search is not a claim. Warden, VaultRAG, ACORN, and Filtered-DiskANN already cover that ground. The comparison is in `docs/GAPS.md`.

## Decisions

SpiceDB on Postgres, Valkey, Qdrant plus a later pgvector baseline, group capability labels as the index predicate, extractive answers until a local model fits on disk. Services run as Homebrew Postgres and the official Qdrant binary. No Docker. Measured machine for Phase 1: Apple M1, 8 GB RAM, about 10 GB free.

## Phase 1 boundary

Phase 1 ingests GitLab handbook commit `ba531ec2d4abd9a840627e370af05f1093e24e0e` (CC BY-SA 4.0), chunks it with the bge-small tokenizer at 480 tokens, embeds with `BAAI/bge-small-en-v1.5` through ONNX, and retrieves with Qdrant in exact mode. Answers are sentences copied from retrieved chunks. There is one user and no authorization.

Three tables are deliberately unsafe: `unsafe_response_cache` has no user column, `unsafe_summaries` has no chunk lineage, `unsafe_history` stores raw text. Tests lock those holes in place so a later “cleanup” cannot delete the bug before the harness exists.

### Phase 3 note: duplicate chunks

The handbook contains near-duplicate chunks (self-retrieval returns score 1.0 for a different chunk id on rare pairs). Leak checks therefore operate on both **chunk id and document id**, never chunk id alone. Canaries injected for leak tests must be unique per document so a match cannot be explained by a duplicate. Ranking ties break by smaller chunk id (deterministic, per `ranking.top_k_ids`).

## Exit

`make repro` rebuilds the database and the index and writes `results/baseline.json`.

`source_hit_at_10` is the fraction of 50 seeded questions whose source chunk is in the top 10. The question is a sentence taken from that chunk. This is a retrieval-quality number. It is not a leak rate.

`brute_force_recall_at_10` is the overlap between Qdrant exact search and a numpy scan of the same vectors. It must be at least 0.99. A lower number means the index does not match the vectors we stored.

Phase 1 does not claim no leak, no staleness, or time-travel.
