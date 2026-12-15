from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import abstention_auroc, router_recall_summary
from src.routers import (  # noqa: E402
    BM25Router,
    CrossEncoderRerankRouter,
    HybridRouter,
    RandomRouter,
    SemanticRouter,
    TfidfRouter,
    tool_name,
)


DEFAULT_METHODS = "random,tfidf,bm25,semantic,hybrid"
DEFAULT_KS = "1,2,4,8,16"


def parse_csv_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def fallback_records() -> list[dict[str, Any]]:
    tools = [
        {
            "name": "get_weather",
            "description": "Get current weather and forecast for a city and date.",
            "category": "weather",
            "examples": ["Weather tomorrow in Moscow"],
            "input_schema": {"city": "string", "date": "string"},
        },
        {
            "name": "calculator",
            "description": "Evaluate arithmetic expressions and percentages.",
            "category": "math",
            "examples": ["Calculate 15 percent of 3490"],
            "input_schema": {"expression": "string"},
        },
        {
            "name": "search_docs",
            "description": "Search project documents by keywords.",
            "category": "search",
            "examples": ["Find notes about router recall"],
            "input_schema": {"query": "string"},
        },
    ]
    return [
        {
            "query": "What is the weather tomorrow in Moscow?",
            "candidate_tools": tools,
            "expected_tool": "get_weather",
            "expected_args": {"city": "Moscow", "date": "tomorrow"},
        },
        {
            "query": "Calculate 15 percent of 3490",
            "candidate_tools": tools,
            "expected_tool": "calculator",
            "expected_args": {"expression": "3490 * 0.15"},
        },
        {
            "query": "Explain what RAG means in simple words",
            "candidate_tools": tools,
            "expected_tool": "none",
            "expected_args": {},
        },
    ]


def load_tools_catalog(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as handle:
        raw_tools = json.load(handle)

    if not isinstance(raw_tools, list):
        raise ValueError(f"Tools catalog must be a JSON array: {path}")

    catalog: dict[str, dict[str, Any]] = {}
    for tool in raw_tools:
        if not isinstance(tool, dict):
            continue
        name = tool_name(tool)
        if name:
            catalog[name] = tool
    return catalog


def load_records(path: Path, limit: Optional[int]) -> list[dict[str, Any]]:
    if not path.exists():
        records = fallback_records()
        return records[:limit] if limit else records

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_number}: {exc}") from exc
            if limit and len(records) >= limit:
                break
    return records


def resolve_candidate_tools(
    records: list[dict[str, Any]],
    tools_catalog: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if not tools_catalog:
        return records

    resolved_records: list[dict[str, Any]] = []
    for record in records:
        resolved = dict(record)
        candidates = record.get("candidate_tools") or []
        if not isinstance(candidates, list):
            candidates = []

        resolved_candidates: list[dict[str, Any]] = []
        for candidate in candidates:
            if isinstance(candidate, dict):
                name = tool_name(candidate)
                resolved_candidates.append(tools_catalog.get(name, candidate))
            elif isinstance(candidate, str) and candidate in tools_catalog:
                resolved_candidates.append(tools_catalog[candidate])
            elif isinstance(candidate, str):
                resolved_candidates.append({"name": candidate, "description": "", "input_schema": {}})

        resolved["candidate_tools"] = resolved_candidates
        resolved_records.append(resolved)
    return resolved_records


def build_router(
    method: str,
    model_name: str = "BAAI/bge-m3",
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
    stage1_k: int = 20,
    device: Optional[str] = None,
    fusion: str = "rrf",
    allow_fallback: bool = False,
    shared_semantic: Optional[SemanticRouter] = None,
):
    if method == "random":
        return RandomRouter(seed=42)
    if method == "tfidf":
        return TfidfRouter()
    if method == "bm25":
        return BM25Router()
    if method == "semantic":
        return shared_semantic or SemanticRouter(
            model_name=model_name,
            device=device,
            allow_fallback=allow_fallback,
        )
    if method == "hybrid":
        sem = shared_semantic or SemanticRouter(
            model_name=model_name,
            device=device,
            allow_fallback=allow_fallback,
        )
        return HybridRouter(
            alpha=0.5,
            semantic_router=sem,
            fusion=fusion,
            allow_fallback=allow_fallback,
        )
    if method == "rerank":
        sem = shared_semantic or SemanticRouter(
            model_name=model_name,
            device=device,
            allow_fallback=allow_fallback,
        )
        first_stage = HybridRouter(
            alpha=0.5,
            semantic_router=sem,
            fusion=fusion,
            allow_fallback=allow_fallback,
        )
        return CrossEncoderRerankRouter(
            first_stage=first_stage,
            reranker_model=reranker_model,
            stage1_k=stage1_k,
            device=device,
        )
    raise ValueError(f"Unknown router method: {method}")


def evaluate(
    records: list[dict[str, Any]],
    methods: list[str],
    ks: list[int],
    tools_catalog: Optional[dict[str, dict[str, Any]]] = None,
    model_name: str = "BAAI/bge-m3",
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
    stage1_k: int = 20,
    device: Optional[str] = None,
    fusion: str = "rrf",
    allow_fallback: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    max_k = max(ks)
    metric_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    catalog_list = list(tools_catalog.values()) if tools_catalog else []

    shared_semantic: Optional[SemanticRouter] = None
    if any(m in {"semantic", "hybrid", "rerank"} for m in methods):
        shared_semantic = SemanticRouter(
            model_name=model_name,
            device=device,
            allow_fallback=allow_fallback,
        )
        if catalog_list:
            shared_semantic.index_catalog(catalog_list)

    for method in methods:
        router = build_router(
            method,
            model_name=model_name,
            reranker_model=reranker_model,
            stage1_k=stage1_k,
            device=device,
            fusion=fusion,
            allow_fallback=allow_fallback,
            shared_semantic=shared_semantic,
        )
        if catalog_list:
            router.index_catalog(catalog_list)

        method_predictions: list[list[str]] = []
        top1_scores: list[float] = []
        latencies_ms: list[float] = []
        backends: set[str] = set()

        for index, record in enumerate(records):
            query = str(record.get("query") or "")
            tools = record.get("candidate_tools") or []
            if not isinstance(tools, list):
                tools = []

            started = time.perf_counter()
            ranked = router.rank(query, tools)[:max_k]
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            latencies_ms.append(elapsed_ms)

            predicted_tools = [tool_name(item["tool"]) for item in ranked]
            scores = [round(float(item["score"]), 8) for item in ranked]
            method_predictions.append(predicted_tools)
            top1_scores.append(scores[0] if scores else 0.0)
            backends.add(str(getattr(router, "backend", "unknown")))

            prediction_rows.append(
                {
                    "record_index": index,
                    "id": record.get("id"),
                    "method": method,
                    "backend": getattr(router, "backend", "unknown"),
                    "query": query,
                    "expected_tool": record.get("expected_tool"),
                    "predicted_tools": predicted_tools,
                    "scores": scores,
                    "latency_ms": round(elapsed_ms, 4),
                }
            )

        backend = "+".join(sorted(backends)) if backends else getattr(router, "backend", "")
        auroc = abstention_auroc(records, top1_scores)
        avg_latency = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
        for k in ks:
            summary = router_recall_summary(records, method_predictions, k)
            metric_rows.append(
                {
                    "method": method,
                    "k": k,
                    "recall": f"{float(summary['recall']):.6f}",
                    "mrr": f"{float(summary['mrr']):.6f}",
                    "ndcg": f"{float(summary['ndcg']):.6f}",
                    "abstention_auroc": f"{auroc:.6f}" if auroc is not None else "",
                    "avg_router_latency_ms": f"{avg_latency:.4f}",
                    "covered": summary["covered"],
                    "total": summary["total"],
                    "backend": backend,
                }
            )

    return metric_rows, prediction_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "method",
                "k",
                "recall",
                "mrr",
                "ndcg",
                "abstention_auroc",
                "avg_router_latency_ms",
                "covered",
                "total",
                "backend",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate router recall@k.")
    parser.add_argument("--eval", default="data/eval_pools.jsonl")
    parser.add_argument("--methods", default=DEFAULT_METHODS)
    parser.add_argument("--ks", default=DEFAULT_KS)
    parser.add_argument("--out", default="results/router_recall.csv")
    parser.add_argument("--predictions", default="results/router_predictions.jsonl")
    parser.add_argument("--tools", default="data/tools_catalog.json")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default="BAAI/bge-m3")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--stage1-k", type=int, default=20)
    parser.add_argument("--device", default=None)
    parser.add_argument("--fusion", default="rrf", choices=["rrf", "linear"])
    parser.add_argument("--allow-fallback", action="store_true")
    args = parser.parse_args()

    methods = parse_csv_list(args.methods)
    ks = parse_int_list(args.ks)
    if not ks:
        raise ValueError("--ks must contain at least one integer")

    records = load_records(Path(args.eval), args.limit)
    tools_catalog = load_tools_catalog(Path(args.tools))
    records = resolve_candidate_tools(records, tools_catalog)
    metric_rows, prediction_rows = evaluate(
        records,
        methods,
        ks,
        tools_catalog=tools_catalog,
        model_name=args.model_name,
        reranker_model=args.reranker_model,
        stage1_k=args.stage1_k,
        device=args.device,
        fusion=args.fusion,
        allow_fallback=args.allow_fallback,
    )
    write_csv(Path(args.out), metric_rows)
    write_jsonl(Path(args.predictions), prediction_rows)

    print(f"records={len(records)}")
    print(f"wrote {args.out}")
    print(f"wrote {args.predictions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
