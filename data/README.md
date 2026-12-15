# Benchmark Data (`benchmark_v2`)

This directory stores the cleaned, disambiguated tool catalog and 6 evaluation
splits derived from Berkeley Function Calling Leaderboard v4 (BFCL v4).

## Contents (`data/benchmark_v2/`)

- `tools_catalog.json` — **214 unique disambiguated tools** from BFCL v4
  (`live_simple`, `simple_python`, `live_irrelevance`, `irrelevance`). Schema
  name collisions with different parameter signatures are disambiguated
  (`__v2`, etc.) and all parameter types are recursively normalized to valid
  OpenAI JSON Schema.
- `tools_catalog_enriched_en.json` / `tools_catalog_enriched_bilingual.json` —
  offline-enriched catalogs generated strictly from tool descriptions (no
  access to dev/test queries), adding a concise domain note and synthetic
  example queries (EN and RU+EN) for router indexing only.
- `enrichment_cache.json` / `ru_paraphrase_cache.json` — deterministic caches
  for catalog enrichment and Russian query paraphrases.
- 6 stratified evaluation splits (`dev` 20% = 44 queries, `test` 80% = 174 EN /
  171 RU queries; **1,299 query–pool pairs** in total):
  - `eval_clean_n30.jsonl` — EN queries, $N=30$ random non-clone distractors.
  - `eval_hard_n30.jsonl` — EN queries, $N=30$ semantically closest non-clone
    distractors (hard negatives).
  - `eval_clean_n150.jsonl` — EN queries, $N=150$ large catalog pool.
  - `eval_ru_n30.jsonl` — Russian paraphrased queries to EN APIs, $N=30$.
  - `eval_ru_hard_n30.jsonl` — Russian paraphrased queries + $N=30$ hard
    negatives.
  - `eval_ru_n150.jsonl` — Russian paraphrased queries + $N=150$ large pool.

## Regenerating

```bash
python scripts/build_benchmark_suite.py
python scripts/enrich_tool_catalog.py
```

Each JSONL line contains: `id`, `query`, `candidate_tools`, `expected_tool`
(or `"none"` for irrelevance cases), `expected_args`, `source`, `category`,
and `split` (`"dev"` or `"test"`).
