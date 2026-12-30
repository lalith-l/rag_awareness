# Attribution

## GitLab Handbook Content

This project uses the GitLab Handbook, which is licensed under the **Creative Commons Attribution-ShareAlike 4.0 International License (CC BY-SA 4.0)**.

**Source**: https://gitlab.com/gitlab-com/www-gitlab-com/-/tree/master/source/handbook
**Commit**: `ba531ec2d4abd9a840627e370af05f1093e24e0e`
**License**: CC BY-SA 4.0 — https://creativecommons.org/licenses/by-sa/4.0/

Per the CC BY-SA 4.0 license:
- You must give appropriate credit to GitLab
- You must indicate if changes were made
- You must distribute any adapted material under the same license (CC BY-SA 4.0)

### Modifications Made
- The handbook was ingested as a corpus for retrieval-augmented generation
- Documents were split into chunks (~480 tokens, 64 overlap) for embedding
- Synthetic canaries were planted in restricted documents for leak detection
- Access control lists (ACLs) were synthetically generated for testing

These modifications create a derived work. The derived work is also licensed under **CC BY-SA 4.0**.

## Synthetic Data Disclaimer

All users, groups, roles, document access grants, churn events, and canaries in this project are **synthetically generated** for testing purposes. They do not represent real GitLab employees, teams, or access policies. The `org_gen.py` generator creates:
- 200 synthetic users distributed across visibility bands
- 24 nested groups with Zipf-distributed sizes
- Skewed document access patterns (public ~0.4%, team ~75%, long-tail ~15%)
- 2,000 timestamped churn events (group membership, doc moves, grants/revokes, deletes)
- Unique canaries per restricted document (body + ~5% title-only)

No real person or organizational data is included.

## Canary Text

Canary strings (`CANARY-<doc_id>-BODY-<n>` and `CANARY-<doc_id>-TITLE-<n>`) are inserted into handbook chunks by `src/awareness/org_gen.py`:

* `apply_canary_text_changes()` appends body canaries to the first chunk's `text` field (`src/awareness/org_gen.py:295`).
* Title-only canaries are prepended to the document `title` (`src/awareness/org_gen.py:302`).

Canaries are planted only in restricted (non-public) documents, one canary per document, unique per document. They are synthetic markers — not part of the original GitLab handbook content — used by Phase 3's leak harness to detect cross-user information flow through cache, history, summaries, and retrieval.

The canary text is stored in the `canaries` table (`sql/schema.sql`) with `document_id`, `chunk_id`, `canary_text`, `position` (body|title_only), and `visible_to` (authorized user labels).

Baseline `results/baseline.json` is computed before canary planting and is unchanged by it. Canary-specific results are written separately to `results/canary.json`.