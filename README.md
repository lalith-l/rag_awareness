# Awareness RAG

Phase 1 is a reproducible baseline over the GitLab handbook. It does not enforce permissions. The guarantees and the prior-art limits are in `docs/SPEC.md` and `docs/GAPS.md`.

## Run

Postgres 16 from Homebrew must already be installed. Qdrant is downloaded on first run (pinned binary, about 30 MB). Python dependencies install into `.venv` through `uv` and do not include PyTorch.

```bash
make repro
```

That starts Postgres and Qdrant, resets the `awareness` database, ingests handbook commit `ba531ec2d4abd9a840627e370af05f1093e24e0e`, embeds it, and writes:

- `results/baseline.json` — `source_hit_at_10` and `brute_force_recall_at_10`
- `results/questions.jsonl` — the 50 seeded questions
- `results/baseline_answers.jsonl` — five extractive answers

`make test` runs the unit tests and the checks that the shared cache and the summary table still have their intentional holes.

`make evaluate` reprints the metrics from the existing index without re-embedding.

The rebuild stops if less than 3 GiB is free. Handbook markdown and vectors live under `data/handbook` and `var/`, which are local only.

## Corpus

GitLab Handbook text is CC BY-SA 4.0: https://handbook.gitlab.com/handbook/about/handbook-usage/

The checkout is a sparse clone of `content/handbook` at the pinned SHA. This repository does not redistribute that text.

## What the numbers are

`source_hit_at_10` is how often the chunk a question sentence came from appears in the top 10. `text_hit_at_10` is how often the question sentence appears in *any* top-10 chunk (a sibling chunk in the same document counts). `brute_force_recall_at_10` is how often Qdrant’s exact search agrees with a numpy scan of the same vectors. Neither number is a leak rate. There is no authorization in this phase.
