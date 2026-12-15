from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache" / "matplotlib"))

from src.metrics import estimate_tokens


DEFAULT_KS = "1,2,4,8,16"


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze router outputs and prompt-token savings.")
    parser.add_argument("--eval", default="data/eval_pools.jsonl")
    parser.add_argument("--tools", default="data/tools_catalog.json")
    parser.add_argument("--router-recall", default="results/router_recall.csv")
    parser.add_argument("--router-predictions", default="results/router_predictions.jsonl")
    parser.add_argument("--ks", default=DEFAULT_KS)
    parser.add_argument("--tokens-out", default="results/prompt_tokens.csv")
    parser.add_argument("--figures-dir", default="results/figures")
    return run(parser.parse_args())


def run(args: argparse.Namespace) -> int:
    records = load_jsonl(PROJECT_ROOT / args.eval)
    catalog = load_tools(PROJECT_ROOT / args.tools)
    predictions = load_jsonl(PROJECT_ROOT / args.router_predictions)
    ks = [int(item.strip()) for item in args.ks.split(",") if item.strip()]

    token_rows = compute_prompt_tokens(records, catalog, predictions, ks)
    write_csv(PROJECT_ROOT / args.tokens_out, token_rows)

    figures_dir = PROJECT_ROOT / args.figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_router_recall(PROJECT_ROOT / args.router_recall, figures_dir / "recall_vs_k.png")
    plot_prompt_tokens(PROJECT_ROOT / args.tokens_out, figures_dir / "tokens_vs_k.png")

    print(f"wrote {args.tokens_out}")
    print(f"wrote {figures_dir / 'recall_vs_k.png'}")
    print(f"wrote {figures_dir / 'tokens_vs_k.png'}")
    return 0


def compute_prompt_tokens(
    records: list[dict[str, Any]],
    catalog: dict[str, dict[str, Any]],
    predictions: list[dict[str, Any]],
    ks: list[int],
) -> list[dict[str, Any]]:
    pool_sizes = [len(record.get("candidate_tools", [])) for record in records if record.get("candidate_tools")]
    avg_pool_size = round(sum(pool_sizes) / len(pool_sizes)) if pool_sizes else 0
    all_tools_tokens = [
        prompt_tokens(record, resolve_candidates(record.get("candidate_tools", []), catalog))
        for record in records
    ]
    avg_all_tools = average(all_tools_tokens)
    rows = [
        {
            "method": "all_tools",
            "k": avg_pool_size,
            "avg_prompt_tokens": f"{avg_all_tools:.2f}",
            "compression_ratio": "1.000000",
            "records": len(records),
        }
    ]

    predictions_by_method: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in predictions:
        method = str(row.get("method") or "")
        if method:
            predictions_by_method[method].append(row)

    for method, method_rows in sorted(predictions_by_method.items()):
        by_index = {
            int(row["record_index"]): row
            for row in method_rows
            if isinstance(row.get("record_index"), int)
        }
        for k in ks:
            token_values = []
            for index, record in enumerate(records):
                prediction = by_index.get(index, {})
                predicted_names = prediction.get("predicted_tools") or []
                selected = resolve_candidates(predicted_names[:k], catalog)
                token_values.append(prompt_tokens(record, selected))

            avg_tokens = average(token_values)
            rows.append(
                {
                    "method": method,
                    "k": k,
                    "avg_prompt_tokens": f"{avg_tokens:.2f}",
                    "compression_ratio": f"{avg_tokens / avg_all_tools:.6f}" if avg_all_tools else "",
                    "records": len(token_values),
                }
            )

    return rows


def prompt_tokens(record: dict[str, Any], tools: list[dict[str, Any]]) -> int:
    payload = {
        "query": record.get("query", ""),
        "tools": [tool_for_prompt(tool) for tool in tools],
    }
    return estimate_tokens(payload)


def tool_for_prompt(tool: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": tool.get("name"),
        "description": tool.get("description", ""),
        "parameters": tool.get("input_schema") or tool.get("parameters") or {},
    }


def resolve_candidates(candidates: Any, catalog: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    if not isinstance(candidates, list):
        return []

    resolved: list[dict[str, Any]] = []
    for candidate in candidates:
        if isinstance(candidate, dict):
            name = str(candidate.get("name") or "")
            resolved.append(catalog.get(name, candidate))
        elif isinstance(candidate, str):
            resolved.append(catalog.get(candidate, {"name": candidate, "description": "", "input_schema": {}}))
    return resolved


def plot_router_recall(csv_path: Path, output_path: Path) -> None:
    rows = load_csv(csv_path)
    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for row in rows:
        if row.get("method") == "all_tools":
            continue
        grouped[str(row["method"])].append((int(row["k"]), float(row["recall"])))

    plt.figure(figsize=(7, 4.5))
    for method, values in sorted(grouped.items()):
        values.sort()
        plt.plot([item[0] for item in values], [item[1] for item in values], marker="o", label=method)
    plt.xlabel("k")
    plt.ylabel("Router recall@k")
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_prompt_tokens(csv_path: Path, output_path: Path) -> None:
    rows = load_csv(csv_path)
    if not rows:
        return

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    all_tools_value = None
    for row in rows:
        method = str(row["method"])
        k = int(row["k"])
        tokens = float(row["avg_prompt_tokens"])
        if method == "all_tools":
            all_tools_value = tokens
        else:
            grouped[method].append((k, tokens))

    plt.figure(figsize=(7, 4.5))
    if all_tools_value is not None:
        plt.axhline(all_tools_value, color="black", linestyle="--", label="all_tools")
    for method, values in sorted(grouped.items()):
        values.sort()
        plt.plot([item[0] for item in values], [item[1] for item in values], marker="o", label=method)
    plt.xlabel("k")
    plt.ylabel("Average prompt tokens")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def load_tools(path: Path) -> dict[str, dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Tools catalog must be a JSON array: {path}")
    return {
        str(tool.get("name")): tool
        for tool in payload
        if isinstance(tool, dict) and tool.get("name")
    }


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["method", "k", "avg_prompt_tokens", "compression_ratio", "records"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def average(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


if __name__ == "__main__":
    raise SystemExit(main())
