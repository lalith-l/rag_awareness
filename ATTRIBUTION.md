# Attribution

## Canary text

Canary strings (`CANARY-<doc_id>-BODY-<n>` and `CANARY-<doc_id>-TITLE-<n>`)
are inserted into handbook chunks by `src/awareness/org_gen.py`:

* `apply_canary_text_changes()` appends body canaries to the first chunk's
  `text` field (`src/awareness/org_gen.py:295`).
* Title-only canaries are prepended to the document `title`
  (`src/awareness/org_gen.py:302`).

Canaries are planted only in restricted (non-public) documents, one canary
per document, unique per document. They are synthetic markers — not part of
the original GitLab handbook content — used by Phase 3's leak harness to
detect cross-user information flow through cache, history, summaries, and
retrieval.

The canary text is stored in the `canaries` table
(`sql/schema.sql`) with `document_id`, `chunk_id`, `canary_text`,
`position` (body|title_only), and `visible_to` (authorized user labels).

Baseline `results/baseline.json` is computed before canary planting and is
unchanged by it. Canary-specific results are written separately to
`results/canary.json`.
