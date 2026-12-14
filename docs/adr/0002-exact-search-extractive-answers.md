# ADR 0002: Exact search and extractive answers in Phase 1

Status: accepted
Date: 2026-12-15

## Context

Phase 1’s exit test is a number that a second run can reprint. A local chat model is not deterministic across machines, and a 3B-parameter weight file does not fit the disk budget. Approximate search would make the baseline itself an ANN-tuning project.

bge-small truncates inputs at 512 tokens. A word-count chunker can exceed that and drop the end of a policy section with no error.

## Decision

Chunk with the model tokenizer at 480 tokens, overlap 64, split on handbook `h2`/`h3` so a window does not cross a section. Query with fastembed’s `query_embed` so the bge query prefix is applied. Passages are stored L2-normalized.

Qdrant queries use exact cosine search. The same vectors are stored in a memmap. `brute_force_recall_at_10` is the overlap of the two top-10 lists and must stay at or above 0.99.

The answer is the retrieved sentence with the largest word overlap with the question. Five sample answers are written to `results/baseline_answers.jsonl`. Generation quality is not a Phase 1 metric.

## Consequences

`source_hit_at_10` measures whether the chunk a sentence was taken from comes back in the top 10. It will look strong, because the question is a sentence from that chunk. That is the intended baseline, not a claim about open-ended questions.

A later approximate index has to beat this exact baseline on recall, not replace the metric. A later local model plugs into `answer()` and does not change the retrieval numbers.

## Rejected

Tuning chunk size for weeks. Downloading Qwen or Llama weights. Using the model as a judge of its own answers.
