from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive import (
    calibrate_adaptive_policy,
    calibrate_conformal_policy,
    evaluate_adaptive_policy,
    evaluate_conformal_curve,
    evaluate_largest_gap,
    select_conformal_shortlist,
)
from src.metrics import abstention_auroc, router_recall_summary
from src.routers import (
    BM25Router,
    CrossEncoderRerankRouter,
    HybridRouter,
    JinaListwiseRerankRouter,
    Qwen3CausalRerankRouter,
    SemanticRouter,
    TfidfRouter,
    tool_name,
)


QWEN3_QUERY_INSTRUCT = (
    "Instruct: Given a user request, retrieve the most relevant API tool description\nQuery: "
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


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


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def resolve_records(
    records: list[dict[str, Any]], catalog_by_name: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        item["candidate_tools"] = [catalog_by_name[name] for name in rec["candidate_tools"] if name in catalog_by_name]
        resolved.append(item)
    return resolved


def score_method_across_splits(
    method_name: str,
    catalog_tag: str,
    router: Any,
    splits: dict[str, list[dict[str, Any]]],
    catalog_by_name: dict[str, dict[str, Any]],
    ks: list[int],
    max_k: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    summary_rows: list[dict[str, Any]] = []
    preds_by_split: dict[str, list[dict[str, Any]]] = {}

    for split_name, records in splits.items():
        resolved = resolve_records(records, catalog_by_name)
        test_indices = [i for i, r in enumerate(records) if r.get("split") != "dev"]

        method_preds: list[dict[str, Any]] = []
        latencies: list[float] = []
        for idx, rec in enumerate(resolved):
            query = str(rec["query"])
            tools = rec["candidate_tools"]
            t0 = time.perf_counter()
            ranked = router.rank(query, tools)[:max_k]
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed)

            method_preds.append(
                {
                    "record_index": idx,
                    "id": rec["id"],
                    "split": rec.get("split", "test"),
                    "method": method_name,
                    "catalog": catalog_tag,
                    "backend": getattr(router, "backend", method_name),
                    "query": query,
                    "expected_tool": rec["expected_tool"],
                    "predicted_tools": [tool_name(x["tool"]) for x in ranked],
                    "scores": [round(float(x["score"]), 8) for x in ranked],
                    "latency_ms": round(elapsed, 4),
                }
            )

        preds_by_split[split_name] = method_preds

        test_recs = [resolved[i] for i in test_indices]
        test_preds = [method_preds[i]["predicted_tools"] for i in test_indices]
        test_top1 = [method_preds[i]["scores"][0] if method_preds[i]["scores"] else 0.0 for i in test_indices]
        auroc = abstention_auroc(test_recs, test_top1)
        avg_lat = sum(latencies[i] for i in test_indices) / max(len(test_indices), 1)

        for k in ks:
            m = router_recall_summary(test_recs, test_preds, k)
            summary_rows.append(
                {
                    "catalog": catalog_tag,
                    "benchmark": split_name,
                    "method": method_name,
                    "k": k,
                    "recall": f"{m['recall']:.6f}",
                    "mrr": f"{m['mrr']:.6f}",
                    "ndcg": f"{m['ndcg']:.6f}",
                    "abstention_auroc": f"{auroc:.6f}" if auroc is not None else "",
                    "avg_router_latency_ms": f"{avg_lat:.3f}",
                    "covered": m["covered"],
                    "total": m["total"],
                    "backend": getattr(router, "backend", method_name),
                }
            )

        r4 = next(r for r in summary_rows[-len(ks) :] if r["k"] == 4)
        r1 = next(r for r in summary_rows[-len(ks) :] if r["k"] == 1)
        print(
            f"  [{catalog_tag} | {method_name} | {split_name}] "
            f"R@1={float(r1['recall']):.3f} R@4={float(r4['recall']):.3f} "
            f"MRR@4={float(r4['mrr']):.3f} AUROC={r4['abstention_auroc'][:5]} lat={avg_lat:.1f}ms"
        )

    return summary_rows, preds_by_split


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SOTA 2025 GPU benchmark (Zero-Gated RRF, Qwen3-4B, Jina-v3, Enrichment, Conformal).")
    parser.add_argument("--data-dir", default="data/benchmark_v2")
    parser.add_argument("--out-dir", default="results/benchmark_v2")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--stage1-k", type=int, default=20)
    parser.add_argument("--ks", default="1,2,4,8,16")
    parser.add_argument("--qwen-embed", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--qwen-rerank", default="Qwen/Qwen3-Reranker-4B")
    parser.add_argument("--jina-rerank", default="jinaai/jina-reranker-v3")
    parser.add_argument("--skip-enrichment", action="store_true")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]

    # Load all 6 benchmark splits
    splits: dict[str, list[dict[str, Any]]] = {}
    for name in ["clean_n30", "hard_n30", "clean_n150", "ru_n30", "ru_hard_n30", "ru_n150"]:
        p = data_dir / f"eval_{name}.jsonl"
        if p.exists():
            splits[name] = load_jsonl(p)
    print(f"Loaded {len(splits)} splits: {list(splits.keys())}")

    raw_catalog = load_json(data_dir / "tools_catalog.json")
    raw_by_name = {t["name"]: t for t in raw_catalog}

    enriched_path = data_dir / "tools_catalog_enriched_bilingual.json"
    enriched_catalog = load_json(enriched_path) if (enriched_path.exists() and not args.skip_enrichment) else None
    enriched_by_name = {t["name"]: t for t in enriched_catalog} if enriched_catalog else None

    all_summary: list[dict[str, Any]] = []
    all_preds_by_split: dict[str, list[dict[str, Any]]] = {s: [] for s in splits}

    def collect(rows: list[dict[str, Any]], preds_map: dict[str, list[dict[str, Any]]]) -> None:
        all_summary.extend(rows)
        for s, plist in preds_map.items():
            all_preds_by_split[s].extend(plist)

    # =========================================================================
    # TRACK 1: BGE-M3 + Zero-Gated RRF vs Naive RRF + bge-reranker-v2-m3 (2024 baseline fixed)
    # =========================================================================
    print("\n=== TRACK 1: BGE-M3 + Zero-Gated RRF + bge-reranker-v2-m3 ===")
    bm25 = BM25Router()
    bge_sem = SemanticRouter(model_name="BAAI/bge-m3", device=args.device, allow_fallback=False)
    bge_sem.index_catalog(raw_catalog)

    bge_zg_hybrid = HybridRouter(alpha=0.5, lexical_router=bm25, semantic_router=bge_sem, fusion="zero_gated_rrf")
    collect(*score_method_across_splits("bge_zg_hybrid", "raw", bge_zg_hybrid, splits, raw_by_name, ks))

    bge_rerank = CrossEncoderRerankRouter(
        first_stage=bge_zg_hybrid,
        reranker_model="BAAI/bge-reranker-v2-m3",
        stage1_k=args.stage1_k,
        device=args.device,
    )
    collect(*score_method_across_splits("bge_zg_rerank", "raw", bge_rerank, splits, raw_by_name, ks))

    # Enrichment ablation on BM25 + BGE-M3 + BGE-Reranker
    if enriched_catalog and enriched_by_name:
        print("\n=== TRACK 1B: Offline Bilingual Enrichment (BM25 + BGE-M3 + BGE-Rerank) ===")
        collect(*score_method_across_splits("bm25", "enriched_bi", bm25, splits, enriched_by_name, ks))
        bge_sem.index_catalog(enriched_catalog)
        collect(*score_method_across_splits("bge_dense", "enriched_bi", bge_sem, splits, enriched_by_name, ks))
        collect(*score_method_across_splits("bge_zg_hybrid", "enriched_bi", bge_zg_hybrid, splits, enriched_by_name, ks))
        collect(*score_method_across_splits("bge_zg_rerank", "enriched_bi", bge_rerank, splits, enriched_by_name, ks))

    del bge_rerank, bge_zg_hybrid, bge_sem
    free_gpu()

    # =========================================================================
    # TRACK 2: Qwen3-Embedding-4B + Zero-Gated RRF + Qwen3-Reranker-4B (2025 SOTA)
    # =========================================================================
    print(f"\n=== TRACK 2: {args.qwen_embed} + {args.qwen_rerank} ===")
    qwen_sem = SemanticRouter(
        model_name=args.qwen_embed,
        device=args.device,
        batch_size=16,
        query_instruction=QWEN3_QUERY_INSTRUCT,
        torch_dtype="bfloat16",
        allow_fallback=False,
    )
    qwen_sem.index_catalog(raw_catalog)
    qwen_zg_hybrid = HybridRouter(alpha=0.5, lexical_router=bm25, semantic_router=qwen_sem, fusion="zero_gated_rrf")

    collect(*score_method_across_splits("qwen3_dense", "raw", qwen_sem, splits, raw_by_name, ks))
    collect(*score_method_across_splits("qwen3_zg_hybrid", "raw", qwen_zg_hybrid, splits, raw_by_name, ks))

    if enriched_catalog and enriched_by_name:
        qwen_sem.index_catalog(enriched_catalog)
        collect(*score_method_across_splits("qwen3_dense", "enriched_bi", qwen_sem, splits, enriched_by_name, ks))
        collect(*score_method_across_splits("qwen3_zg_hybrid", "enriched_bi", qwen_zg_hybrid, splits, enriched_by_name, ks))

    # Load Qwen3-Reranker-4B alongside Qwen3-Embedding-4B (both ~8GB bf16 = ~16GB of 32GB 5090!)
    qwen_rerank = Qwen3CausalRerankRouter(
        first_stage=qwen_zg_hybrid,
        reranker_model=args.qwen_rerank,
        stage1_k=args.stage1_k,
        device=args.device,
        batch_size=16,
    )
    collect(*score_method_across_splits("qwen3_rerank", "raw", qwen_rerank, splits, raw_by_name, ks))
    if enriched_catalog and enriched_by_name:
        collect(*score_method_across_splits("qwen3_rerank", "enriched_bi", qwen_rerank, splits, enriched_by_name, ks))

    del qwen_rerank
    free_gpu()

    # =========================================================================
    # TRACK 3: Listwise jina-reranker-v3 (0.6B) on top of Qwen3 Zero-Gated Hybrid!
    # =========================================================================
    print(f"\n=== TRACK 3: Listwise {args.jina_rerank} ===")
    try:
        jina_rerank = JinaListwiseRerankRouter(
            first_stage=qwen_zg_hybrid,
            reranker_model=args.jina_rerank,
            stage1_k=args.stage1_k,
            device=args.device,
        )
        collect(*score_method_across_splits("jina_v3_listwise", "raw", jina_rerank, splits, raw_by_name, ks))
        if enriched_catalog and enriched_by_name:
            collect(*score_method_across_splits("jina_v3_listwise", "enriched_bi", jina_rerank, splits, enriched_by_name, ks))
        del jina_rerank
    except Exception as exc:
        print(f"WARNING: jina-reranker-v3 failed: {exc}")

    del qwen_zg_hybrid, qwen_sem
    free_gpu()

    # Save raw SOTA summary + per-split predictions
    write_csv(
        out_dir / "sota_router_benchmark_summary.csv",
        all_summary,
        fieldnames=[
            "catalog",
            "benchmark",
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
    for split_name, plist in all_preds_by_split.items():
        write_jsonl(out_dir / f"sota_predictions_{split_name}.jsonl", plist)

    print(f"\nSaved SOTA router summary -> {out_dir / 'sota_router_benchmark_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
