from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import random
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bfcl_adapter import (
    GITHUB_RAW_BASE,
    NONE_TOOL,
    _fetch_jsonl_url,
    build_eval_pools,
    build_tool_catalog,
    normalize_records,
)
from src.llm_client import ModelConfig, _chat_completion


LOGGER = logging.getLogger(__name__)

BENCHMARK_V2_FILES = (
    ("BFCL_v4_live_simple.json", 110),
    ("BFCL_v4_simple_python.json", 55),
    ("BFCL_v4_live_irrelevance.json", 40),
    ("BFCL_v4_irrelevance.json", 15),
)


def load_v2_records(seed: int = 42) -> list[dict[str, Any]]:
    import requests

    records: list[dict[str, Any]] = []
    for file_idx, (file_name, target_count) in enumerate(BENCHMARK_V2_FILES):
        data_url = f"{GITHUB_RAW_BASE}/{file_name}"
        answer_url = f"{GITHUB_RAW_BASE}/possible_answer/{file_name}"
        data_rows = _fetch_jsonl_url(requests, data_url)
        answer_rows = _fetch_jsonl_url(requests, answer_url, allow_missing=True)
        answers_by_id = {
            str(row.get("id")): row.get("ground_truth")
            for row in answer_rows
            if isinstance(row, dict) and row.get("id") is not None
        }

        rng = random.Random(seed + 100 + file_idx)
        shuffled = list(data_rows)
        rng.shuffle(shuffled)

        category = file_name.removesuffix(".json").replace("BFCL_v4_", "")
        used = 0
        for row in shuffled:
            if not isinstance(row, dict):
                continue
            record = dict(row)
            rid = str(record.get("id") or "")
            if rid in answers_by_id:
                record["ground_truth"] = answers_by_id[rid]
            record["_source"] = f"bfcl_github:{file_name}"
            record["_category"] = category
            records.append(record)
            used += 1
            if used >= target_count:
                break
        LOGGER.info("Loaded %d records from %s", used, file_name)
    return records


def assign_dev_test_splits(
    pools: list[dict[str, Any]],
    dev_ratio: float = 0.20,
    seed: int = 42,
) -> dict[str, str]:
    """Stratified dev/test assignment by category so both splits share class balance."""
    by_cat: dict[str, list[str]] = defaultdict(list)
    for row in pools:
        by_cat[str(row.get("category") or "unknown")].append(str(row["id"]))

    rng = random.Random(seed)
    split_map: dict[str, str] = {}
    for cat in sorted(by_cat.keys()):
        ids = list(by_cat[cat])
        rng.shuffle(ids)
        dev_count = max(1, round(len(ids) * dev_ratio))
        for idx, rid in enumerate(ids):
            split_map[rid] = "dev" if idx < dev_count else "test"
    return split_map


def _paraphrase_one_ru(
    row: dict[str, Any],
    tool_name: str,
    config: ModelConfig,
    timeout: float = 30.0,
) -> tuple[str, str]:
    query = str(row["query"])
    is_irr = tool_name == NONE_TOOL

    sys_prompt = (
        "Ты переводишь и перефразируешь пользовательский запрос для бенчмарка LLM-агента на естественный русский язык. "
        "Строгие правила:\n"
        "1. Передай ровно тот же смысл и сохрани ВСЕ числа, даты, имена собственные, города, URL, коды, идентификаторы, тикеры и конкретные значения аргументов в исходном виде (латиницу в названиях компаний/городов/переменных можно оставить, чтобы значения аргументов остались точными).\n"
        "2. НЕ упоминай имя функции и НЕ используй английские технические названия параметров.\n"
        "3. Перефразируй естественно, как реальный русскоязычный пользователь, без кальки.\n"
        "4. Верни ТОЛЬКО готовый русский запрос одной строкой, без кавычек, префиксов и пояснений."
    )
    user_prompt = (
        f"Исходный запрос: {query}\n"
        + (
            "Примечание: это запрос без подходящего инструмента, сохрани точный смысл."
            if is_irr
            else f"Запрещённое имя функции (НЕ включай в ответ): {tool_name}"
        )
    )

    raw = _chat_completion(
        config=config,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        tools=None,
        tool_choice=None,
        timeout=timeout,
        temperature=0.2,
    )
    text = str(raw["choices"][0]["message"].get("content") or "").strip()
    text = text.strip('"').strip("'").strip()
    text = re.sub(r"\s+", " ", text)
    if not text or not re.search(r"[А-Яа-яЁё]", text):
        raise ValueError(f"Non-Russian paraphrase returned for {row['id']}: {text!r}")
    return str(row["id"]), text


def generate_ru_paraphrases(
    rows: list[dict[str, Any]],
    config: ModelConfig,
    workers: int = 8,
    cache_path: Path | None = None,
) -> dict[str, str]:
    cached: dict[str, str] = {}
    if cache_path and cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    pending = [row for row in rows if str(row["id"]) not in cached]
    LOGGER.info("Russian paraphrases: %d cached, %d to generate", len(cached), len(pending))

    if pending:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_paraphrase_one_ru, row, str(row["expected_tool"]), config): row["id"]
                for row in pending
            }
            for fut in concurrent.futures.as_completed(futures):
                rid = futures[fut]
                try:
                    out_id, ru_text = fut.result()
                    cached[out_id] = ru_text
                except Exception as exc:
                    LOGGER.warning("Paraphrase failed for %s: %s", rid, exc)

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")

    return cached


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build clean v2 benchmark suite (EN + RU paraphrase, N=30 & N=150).")
    parser.add_argument("--out-dir", default="data/benchmark_v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--small-pool", type=int, default=30)
    parser.add_argument("--large-pool", type=int, default=150)
    parser.add_argument("--dev-ratio", type=float, default=0.20)
    parser.add_argument("--generate-ru", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_records = load_v2_records(seed=args.seed)
    cases = normalize_records(raw_records, logger=LOGGER)
    tools = build_tool_catalog(cases)
    LOGGER.info("Normalized %d cases and %d unique disambiguated tools", len(cases), len(tools))

    large_pool_size = min(args.large_pool, len(tools))
    pools_n30 = build_eval_pools(cases, tools, pool_size=args.small_pool, seed=args.seed)
    pools_n150 = build_eval_pools(cases, tools, pool_size=large_pool_size, seed=args.seed + 1)

    split_map = assign_dev_test_splits(pools_n30, dev_ratio=args.dev_ratio, seed=args.seed)
    for row in pools_n30:
        row["split"] = split_map[str(row["id"])]
    for row in pools_n150:
        row["split"] = split_map[str(row["id"])]

    write_json(out_dir / "tools_catalog.json", tools)
    write_jsonl(out_dir / "eval_clean_n30.jsonl", pools_n30)
    write_jsonl(out_dir / f"eval_clean_n{large_pool_size}.jsonl", pools_n150)

    cat_counts = Counter(r["category"] for r in pools_n30)
    split_counts = Counter(r["split"] for r in pools_n30)
    print(f"Catalog tools: {len(tools)}")
    print(f"Clean eval rows: {len(pools_n30)} | splits={dict(split_counts)} | categories={dict(cat_counts)}")
    print(f"Pool sizes built: N={args.small_pool}, N={large_pool_size}")

    if args.generate_ru:
        cfg = ModelConfig.from_env()
        ru_map = generate_ru_paraphrases(
            pools_n30,
            config=cfg,
            workers=args.workers,
            cache_path=out_dir / "ru_paraphrase_cache.json",
        )
        ru_n30: list[dict[str, Any]] = []
        ru_n150: list[dict[str, Any]] = []
        for row30, row150 in zip(pools_n30, pools_n150):
            rid = str(row30["id"])
            if rid not in ru_map:
                continue
            r30 = dict(row30)
            r30["query_en"] = r30["query"]
            r30["query"] = ru_map[rid]
            r30["source"] = f"curated_ru_paraphrase:{r30['source']}"
            ru_n30.append(r30)

            r150 = dict(row150)
            r150["query_en"] = r150["query"]
            r150["query"] = ru_map[rid]
            r150["source"] = f"curated_ru_paraphrase:{r150['source']}"
            ru_n150.append(r150)

        write_jsonl(out_dir / "eval_ru_n30.jsonl", ru_n30)
        write_jsonl(out_dir / f"eval_ru_n{large_pool_size}.jsonl", ru_n150)
        print(f"Russian paraphrased rows built: {len(ru_n30)} (N={args.small_pool} & N={large_pool_size})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
