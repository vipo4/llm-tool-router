from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluate_llm import (
    arguments_match,
    build_prediction_index,
    extract_expected_args,
    extract_expected_tool,
    extract_query,
    load_jsonl,
    load_tool_catalog,
    normalize_tool_name,
    select_tools,
    tool_name,
)
from src.llm_client import ModelConfig, call_model_for_tool


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def mcnemar_exact_pvalue(a_correct: list[bool], b_correct: list[bool]) -> float:
    """Two-sided exact binomial McNemar p-value over discordant pairs."""
    n01 = sum(1 for a, b in zip(a_correct, b_correct) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_correct, b_correct) if a and (not b))
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    # Exact two-sided binomial p-value for p=0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def bootstrap_ci(values: list[float], n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n)) / n
        means.append(s)
    means.sort()
    return (means[int(0.025 * n_boot)], means[int(0.975 * n_boot)])


def evaluate_one_mode(
    records: list[dict[str, Any]],
    catalog_by_name: dict[str, dict[str, Any]],
    pred_index: dict[str, dict[Any, dict[str, Any]]],
    mode: str,
    k: int,
    use_adaptive: bool,
    config: ModelConfig,
    details_path: Path,
    workers: int = 6,
    timeout: float = 60.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cached_by_idx: dict[int, dict[str, Any]] = {}
    if details_path.exists():
        for row in load_jsonl(details_path):
            if row.get("status") == "ok" and isinstance(row.get("index"), int):
                cached_by_idx[row["index"]] = row

    def run_item(idx: int, rec: dict[str, Any]) -> dict[str, Any]:
        orig_index = int(rec.get("_orig_index", idx))
        query = extract_query(rec)
        expected_tool = normalize_tool_name(extract_expected_tool(rec))
        expected_args = extract_expected_args(rec)
        tools = select_tools(
            rec, pred_index, mode, k, orig_index, catalog_by_name, use_adaptive=use_adaptive
        )
        candidate_names = [tool_name(t) for t in tools]
        expected_schema = None
        if expected_tool and expected_tool in catalog_by_name:
            expected_schema = catalog_by_name[expected_tool].get("input_schema")

        if orig_index in cached_by_idx:
            row = dict(cached_by_idx[orig_index])
            # Re-score deterministically with current matcher
            selected_tool = normalize_tool_name(row.get("selected_tool"))
            selected_args = row.get("selected_args") if isinstance(row.get("selected_args"), dict) else {}
            tool_correct = selected_tool == expected_tool
            args_exact = (
                tool_correct and arguments_match(selected_args, expected_args, tool_schema=expected_schema)
                if (expected_tool is not None and expected_args is not None)
                else None
            )
            row["tool_correct"] = tool_correct
            row["args_exact"] = args_exact
            return row

        res = call_model_for_tool(
            query=query,
            tools=tools,
            timeout=timeout,
            temperature=0,
            config=config,
            max_retries=2,
        )
        selected_tool = normalize_tool_name(res.get("selected_tool"))
        selected_args = res.get("args") if isinstance(res.get("args"), dict) else {}
        tool_correct = selected_tool == expected_tool
        args_exact = (
            tool_correct and arguments_match(selected_args, expected_args, tool_schema=expected_schema)
            if (expected_tool is not None and expected_args is not None)
            else None
        )
        router_covered = None if expected_tool is None else (expected_tool in candidate_names)

        # Error taxonomy classification
        if expected_tool is None:
            error_type = "ok_no_tool" if tool_correct else "false_tool_call"
        else:
            if not router_covered:
                error_type = "router_miss"
            elif not tool_correct:
                error_type = "llm_missed_call" if selected_tool is None else "llm_wrong_tool"
            elif args_exact is False:
                error_type = "arg_mismatch"
            else:
                error_type = "ok_exact"

        return {
            "status": "ok" if res.get("mode") not in {"error", "schema_error"} else "error",
            "index": orig_index,
            "id": rec.get("id"),
            "query": query,
            "mode": mode,
            "k": len(candidate_names),
            "expected_tool": expected_tool,
            "expected_args": expected_args,
            "candidate_tools": candidate_names,
            "router_covered": router_covered,
            "selected_tool": selected_tool,
            "selected_args": selected_args,
            "tool_correct": tool_correct,
            "args_exact": args_exact,
            "error_type": error_type,
            "latency_ms": res.get("latency_ms"),
            "prompt_tokens": res.get("prompt_tokens"),
            "completion_tokens": res.get("completion_tokens"),
            "call_mode": res.get("mode"),
        }

    results_by_pos: dict[int, dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(run_item, i, r): i for i, r in enumerate(records)}
        for fut in concurrent.futures.as_completed(futs):
            pos = futs[fut]
            results_by_pos[pos] = fut.result()

    ordered = [results_by_pos[i] for i in range(len(records))]
    write_jsonl(details_path, ordered)

    n = len(ordered)
    correct = sum(1 for r in ordered if r["tool_correct"])
    no_tool_rows = [r for r in ordered if r["expected_tool"] is None]
    no_tool_ok = sum(1 for r in no_tool_rows if r["tool_correct"])
    tool_rows = [r for r in ordered if r["expected_tool"] is not None]
    tool_ok = sum(1 for r in tool_rows if r["tool_correct"])
    arg_rows = [r for r in ordered if r["args_exact"] is not None]
    arg_ok = sum(1 for r in arg_rows if r["args_exact"])
    ptoks = [int(r["prompt_tokens"]) for r in ordered if isinstance(r.get("prompt_tokens"), (int, float))]
    lats = [int(r["latency_ms"] or 0) for r in ordered]
    ks_used = [int(r["k"]) for r in ordered]
    errors = sum(1 for r in ordered if r.get("status") != "ok")
    tax = Counter(r.get("error_type", "unknown") for r in ordered)

    ci_lo, ci_hi = bootstrap_ci([1.0 if r["tool_correct"] else 0.0 for r in ordered])

    summary = {
        "mode": mode,
        "use_adaptive": use_adaptive,
        "total": n,
        "avg_k": round(sum(ks_used) / n, 2) if n else 0.0,
        "accuracy": round(correct / n, 6) if n else 0.0,
        "accuracy_ci95_lo": round(ci_lo, 4),
        "accuracy_ci95_hi": round(ci_hi, 4),
        "tool_accuracy": round(tool_ok / len(tool_rows), 6) if tool_rows else 0.0,
        "no_tool_accuracy": round(no_tool_ok / len(no_tool_rows), 6) if no_tool_rows else 0.0,
        "argument_exact_accuracy": round(arg_ok / len(arg_rows), 6) if arg_rows else 0.0,
        "avg_api_prompt_tokens": round(sum(ptoks) / len(ptoks), 2) if ptoks else 0.0,
        "avg_latency_ms": round(sum(lats) / n, 1) if n else 0.0,
        "errors": errors,
        "router_miss": tax.get("router_miss", 0),
        "llm_wrong_tool": tax.get("llm_wrong_tool", 0),
        "llm_missed_call": tax.get("llm_missed_call", 0),
        "false_tool_call": tax.get("false_tool_call", 0),
        "arg_mismatch": tax.get("arg_mismatch", 0),
    }
    return summary, ordered


def main() -> int:
    parser = argparse.ArgumentParser(description="Run concurrent end-to-end LLM tool calling evaluation on test split.")
    parser.add_argument("--eval", required=True)
    parser.add_argument("--tools", default="data/benchmark_v2/tools_catalog.json")
    parser.add_argument("--predictions", action="append", default=[])
    parser.add_argument("--modes", required=True, help="Comma-separated specs: mode[:k[:adaptive]] e.g. all_tools,bm25:4,qwen3_rerank:4,raw__qwen3_rerank__conformal:8:adaptive")
    parser.add_argument("--split", default="test")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", default="results/benchmark_v2/e2e")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    eval_path = PROJECT_ROOT / args.eval
    all_records = load_jsonl(eval_path)
    records = []
    for idx, rec in enumerate(all_records):
        if args.split and rec.get("split") != args.split:
            continue
        item = dict(rec)
        item["_orig_index"] = idx
        records.append(item)

    catalog_by_name = load_tool_catalog(PROJECT_ROOT / args.tools, eval_path)
    all_preds: list[dict[str, Any]] = []
    for p_str in args.predictions:
        p = PROJECT_ROOT / p_str
        if p.exists():
            all_preds.extend(load_jsonl(p))

    config = ModelConfig.from_env()
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    correct_vectors: dict[str, list[bool]] = {}

    for spec in [s.strip() for s in args.modes.split(",") if s.strip()]:
        parts = spec.split(":")
        mode_name = parts[0]
        k = int(parts[1]) if len(parts) > 1 and parts[1] else 4
        use_adaptive = (len(parts) > 2 and parts[2] == "adaptive")
        label = spec.replace(":", "_")

        # For sota_predictions files that carry both catalog='raw' and 'enriched_bi', allow 'catalog|method'
        if "|" in mode_name:
            cat_filter, actual_method = mode_name.split("|", 1)
            filtered_preds = [
                p for p in all_preds
                if str(p.get("catalog", "raw")) == cat_filter and str(p.get("method")) == actual_method
            ]
            pred_index = build_prediction_index(filtered_preds, actual_method)
            run_mode = actual_method
        else:
            pred_index = build_prediction_index(all_preds, mode_name)
            run_mode = mode_name

        print(f"\n>>> Running E2E [{args.tag}] {spec} on {len(records)} {args.split} cases (workers={args.workers})...")
        summary, ordered = evaluate_one_mode(
            records=records,
            catalog_by_name=catalog_by_name,
            pred_index=pred_index,
            mode=run_mode,
            k=k,
            use_adaptive=use_adaptive,
            config=config,
            details_path=out_dir / f"e2e_{args.tag}_{label.replace('|', '_')}.jsonl",
            workers=args.workers,
        )
        summary["benchmark"] = args.tag
        summary["spec"] = spec
        summary_rows.append(summary)
        correct_vectors[spec] = [bool(r["tool_correct"]) for r in ordered]
        print(
            f"    acc={summary['accuracy']:.3f} [{summary['accuracy_ci95_lo']:.3f}, {summary['accuracy_ci95_hi']:.3f}] "
            f"| tool={summary['tool_accuracy']:.3f} | no_tool={summary['no_tool_accuracy']:.3f} "
            f"| args={summary['argument_exact_accuracy']:.3f} | tokens={summary['avg_api_prompt_tokens']:.1f} "
            f"| avg_k={summary['avg_k']} | lat={summary['avg_latency_ms']:.0f}ms | err={summary['errors']}"
        )

    # Pairwise McNemar vs first baseline (usually all_tools)
    if summary_rows:
        base_spec = summary_rows[0]["spec"]
        base_vec = correct_vectors[base_spec]
        for row in summary_rows:
            row["mcnemar_p_vs_first"] = round(mcnemar_exact_pvalue(base_vec, correct_vectors[row["spec"]]), 6)

    write_csv(
        out_dir / f"e2e_summary_{args.tag}.csv",
        summary_rows,
        fieldnames=[
            "benchmark",
            "spec",
            "mode",
            "use_adaptive",
            "total",
            "avg_k",
            "accuracy",
            "accuracy_ci95_lo",
            "accuracy_ci95_hi",
            "tool_accuracy",
            "no_tool_accuracy",
            "argument_exact_accuracy",
            "avg_api_prompt_tokens",
            "avg_latency_ms",
            "errors",
            "router_miss",
            "llm_wrong_tool",
            "llm_missed_call",
            "false_tool_call",
            "arg_mismatch",
            "mcnemar_p_vs_first",
        ],
    )
    print(f"\nSaved E2E summary -> {out_dir / f'e2e_summary_{args.tag}.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
