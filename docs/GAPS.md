# Gap analysis

Read before calling any retrieval feature new. Phase 1 builds none of the right-hand column except the corpus checkout and the unsafe tables the harness will later attack.

| Already shipped or published | Where | What this project still measures |
| --- | --- | --- |
| Label pushdown into the index, then a fail-closed graph check, then session and citation recheck | Warden (`geminimir/warden`) | A property-based harness over random permission traces, not a fixed list of about 10 scenarios |
| Stale revocations are safe if the live check exists; stale grants silently lose recall | Warden | Grants refresh the label cache immediately; revocations are covered by the ZedToken check, including while the index consumer is paused |
| ACL predicate inside the same query as vector and keyword search; leak rate reported next to recall | VaultRAG | The same pairing, on caches, summaries, history, citations, and deletion, not only on the SQL retrieval |
| Authorization-first retrieval beats retrieve-then-filter | TrustNLP 2026 paper, 247 chunks | The same ordering, stated as an observed leak count on a larger adversarial set |
| Filtered ANN (Filtered-DiskANN, ACORN); Weaviate already switches strategy by selectivity | Papers and Weaviate | No new index. A planner that picks exact scoring versus Qdrant’s payload filter, or an honest report that it does not win |
| ZedTokens / Zookies for the new-enemy problem | Zanzibar paper, SpiceDB docs | `at_least_as_fresh` on the candidate check; time-to-enforce and time-to-purge reported separately |
| Git history of a real policy corpus | GitLab handbook, CC BY-SA 4.0 | As-of retrieval of the chunk version that was valid on a date, under today’s permissions |

Not claimed, because it already exists or it is out of scope: a custom HNSW, prompt-injection defence, cross-user semantic answer cache as a default, Kubernetes, a second authorization engine.

Open only after Phase 1: whether the laptop can embed the 1M-chunk corpus, and whether a short write-up stops at the repo or continues to Zenodo.
