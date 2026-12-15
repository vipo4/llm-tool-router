from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive import (
    AdaptivePolicy,
    calibrate_adaptive_policy,
    evaluate_adaptive_policy,
    select_adaptive_shortlist,
)
from src.bfcl_adapter import NONE_TOOL, _content_tokens, _jaccard, _tool_tokens
from src.metrics import abstention_auroc, router_recall_summary
from src.routers import (
    BM25Router,
    CrossEncoderRerankRouter,
    HybridRouter,
    RandomRouter,
    SemanticRouter,
    TfidfRouter,
    tool_name,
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


def build_hard_negative_pools(
    base_records: list[dict[str, Any]],
    catalog: list[dict[str, Any]],
    semantic_router: SemanticRouter,
    pool_size: int = 30,
    clone_jaccard_threshold: float = 0.65,
    irrelevance_overlap_threshold: float = 0.35,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Replace random distractors with the semantically closest non-clone hard negatives."""
    catalog_by_name = {t["name"]: t for t in catalog}
    all_names = [t["name"] for t in catalog]
    tool_token_map = {t["name"]: _tool_tokens(t) for t in catalog}

    # Ensure catalog embeddings are cached and build normalized matrix once
    semantic_router.index_catalog(catalog)
    from src.routers import tool_to_text

    doc_texts = [tool_to_text(t) for t in catalog]
    mat = np.vstack([semantic_router._doc_cache[doc] for doc in doc_texts])
    tool_sim_matrix = mat @ mat.T
    name_to_idx = {name: i for i, name in enumerate(all_names)}

    rng = random.Random(seed)
    hard_records: list[dict[str, Any]] = []

    for rec in base_records:
        out = dict(rec)
        expected = str(rec["expected_tool"])
        if expected == NONE_TOOL:
            # Score all catalog tools against the query, take close-but-safe distractors
            q_scores = semantic_router.scores(str(rec["query"]), catalog)
            q_tokens = _content_tokens(str(rec.get("query_en") or rec["query"]))
            ranked_idx = sorted(range(len(catalog)), key=lambda i: -q_scores[i])
            picked: list[str] = []
            # Keep original first tool from base pool if available (often original BFCL irrelevant tool)
            for idx in ranked_idx:
                cand = all_names[idx]
                t_tokens = tool_token_map[cand]
                overlap = len(q_tokens & t_tokens) / len(q_tokens) if q_tokens else 0.0
                # Avoid leaking a genuinely matching tool (high lexical overlap or >0.82 cosine)
                if overlap < irrelevance_overlap_threshold and q_scores[idx] < 0.80:
                    picked.append(cand)
                if len(picked) >= pool_size:
                    break
            if len(picked) < pool_size:
                for idx in ranked_idx:
                    if all_names[idx] not in picked:
                        picked.append(all_names[idx])
                    if len(picked) >= pool_size:
                        break
            rng.shuffle(picked)
            out["candidate_tools"] = picked[:pool_size]
        else:
            exp_idx = name_to_idx[expected]
            exp_tokens = tool_token_map[expected]
            sims = tool_sim_matrix[exp_idx]
            ranked_idx = sorted(range(len(catalog)), key=lambda i: -float(sims[i]))
            distractors: list[str] = []
            for idx in ranked_idx:
                cand = all_names[idx]
                if cand == expected:
                    continue
                if _jaccard(exp_tokens, tool_token_map[cand]) >= clone_jaccard_threshold:
                    continue
                distractors.append(cand)
                if len(distractors) >= pool_size - 1:
                    break
            pool = distractors[: pool_size - 1]
            pool.insert(rng.randrange(pool_size), expected)
            out["candidate_tools"] = pool

        hard_records.append(out)
    return hard_records


def resolve_records(
    records: list[dict[str, Any]], catalog_by_name: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    resolved: list[dict[str, Any]] = []
    for rec in records:
        item = dict(rec)
        item["candidate_tools"] = [catalog_by_name[name] for name in rec["candidate_tools"] if name in catalog_by_name]
        resolved.append(item)
    return resolved


def run_split_suite(
    split_name: str,
    records: list[dict[str, Any]],
    catalog_by_name: dict[str, dict[str, Any]],
    routers: dict[str, Any],
    ks: list[int],
    out_dir: Path,
    k_max_adaptive: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resolved = resolve_records(records, catalog_by_name)
    max_k = max(max(ks), k_max_adaptive)

    dev_indices = [i for i, r in enumerate(records) if r.get("split") == "dev"]
    test_indices = [i for i, r in enumerate(records) if r.get("split") != "dev"]

    summary_rows: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    rerank_preds: list[dict[str, Any]] = []

    for method, router in routers.items():
        method_preds_all: list[dict[str, Any]] = []
        latencies_ms: list[float] = []

        for idx, rec in enumerate(resolved):
            query = str(rec["query"])
            tools = rec["candidate_tools"]
            t0 = time.perf_counter()
            ranked = router.rank(query, tools)[:max_k]
            elapsed = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed)

            pred_names = [tool_name(item["tool"]) for item in ranked]
            scores = [round(float(item["score"]), 8) for item in ranked]
            pred_row = {
                "record_index": idx,
                "id": rec["id"],
                "split": rec.get("split", "test"),
                "method": method,
                "backend": getattr(router, "backend", method),
                "query": query,
                "expected_tool": rec["expected_tool"],
                "predicted_tools": pred_names,
                "scores": scores,
                "latency_ms": round(elapsed, 4),
            }
            method_preds_all.append(pred_row)

        if method == "rerank":
            rerank_preds = method_preds_all

        all_predictions.extend(method_preds_all)

        # Evaluate strictly on TEST split (and also record overall)
        test_recs = [resolved[i] for i in test_indices]
        test_preds = [method_preds_all[i]["predicted_tools"] for i in test_indices]
        test_top1 = [method_preds_all[i]["scores"][0] if method_preds_all[i]["scores"] else 0.0 for i in test_indices]
        test_auroc = abstention_auroc(test_recs, test_top1)
        avg_lat = sum(latencies_ms[i] for i in test_indices) / max(len(test_indices), 1)

        for k in ks:
            m = router_recall_summary(test_recs, test_preds, k)
            summary_rows.append(
                {
                    "benchmark": split_name,
                    "eval_split": "test",
                    "method": method,
                    "k": k,
                    "recall": f"{m['recall']:.6f}",
                    "mrr": f"{m['mrr']:.6f}",
                    "ndcg": f"{m['ndcg']:.6f}",
                    "abstention_auroc": f"{test_auroc:.6f}" if test_auroc is not None else "",
                    "avg_router_latency_ms": f"{avg_lat:.3f}",
                    "covered": m["covered"],
                    "total": m["total"],
                    "backend": getattr(router, "backend", method),
                }
            )

    # Calibrate Adaptive-k + Pre-LLM Abstention strictly on DEV split of rerank predictions, evaluate on TEST!
    adaptive_report: dict[str, Any] = {}
    if rerank_preds and dev_indices and test_indices:
        dev_recs = [resolved[i] for i in dev_indices]
        dev_preds = [rerank_preds[i] for i in dev_indices]
        test_recs = [resolved[i] for i in test_indices]
        test_preds = [rerank_preds[i] for i in test_indices]

        policy, dev_metrics = calibrate_adaptive_policy(
            dev_recs,
            dev_preds,
            k_min=1,
            k_max=k_max_adaptive,
            min_recall_drop=0.02,
            k_penalty=0.015,
        )
        test_metrics = evaluate_adaptive_policy(test_recs, test_preds, policy)

        # Attach adaptive_tools to rerank predictions and emit separate 'adaptive_rerank' rows
        for idx, pred in enumerate(rerank_preds):
            selected, abstained = select_adaptive_shortlist(
                pred["predicted_tools"], pred["scores"], policy
            )
            pred["adaptive_tools"] = selected
            pred["abstained"] = abstained
            adaptive_row = dict(pred)
            adaptive_row["method"] = "adaptive_rerank"
            adaptive_row["predicted_tools"] = selected
            all_predictions.append(adaptive_row)

        adaptive_report = {
            "benchmark": split_name,
            "policy": policy.to_dict(),
            "dev_metrics": dev_metrics,
            "test_metrics": test_metrics,
        }

    write_jsonl(out_dir / f"router_predictions_{split_name}.jsonl", all_predictions)
    return summary_rows, adaptive_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full GPU router & adaptive-k benchmark on RTX 5090.")
    parser.add_argument("--data-dir", default="data/benchmark_v2")
    parser.add_argument("--out-dir", default="results/benchmark_v2")
    parser.add_argument("--embedding-model", default="BAAI/bge-m3")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--stage1-k", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ks", default="1,2,4,8,16")
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    out_dir = PROJECT_ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]

    catalog = load_json(data_dir / "tools_catalog.json")
    catalog_by_name = {t["name"]: t for t in catalog}
    print(f"Loaded catalog: {len(catalog)} tools")

    # Initialize GPU models once and index catalog once
    t_init = time.perf_counter()
    semantic_router = SemanticRouter(model_name=args.embedding_model, device=args.device, allow_fallback=False)
    semantic_router.index_catalog(catalog)
    print(f"Indexed catalog with {semantic_router.backend} in {time.perf_counter() - t_init:.2f}s")

    bm25_router = BM25Router()
    tfidf_router = TfidfRouter()
    tfidf_router.index_catalog(catalog)
    hybrid_router = HybridRouter(alpha=0.5, lexical_router=bm25_router, semantic_router=semantic_router, fusion="rrf")
    rerank_router = CrossEncoderRerankRouter(
        first_stage=hybrid_router,
        reranker_model=args.reranker_model,
        stage1_k=args.stage1_k,
        device=args.device,
    )
    print(f"Loaded reranker: {rerank_router.backend}")

    routers = {
        "random": RandomRouter(seed=42),
        "tfidf": tfidf_router,
        "bm25": bm25_router,
        "semantic": semantic_router,
        "hybrid": hybrid_router,
        "rerank": rerank_router,
    }

    # Build hard-negative splits from clean_n30 and ru_n30
    clean_n30 = load_jsonl(data_dir / "eval_clean_n30.jsonl")
    hard_n30 = build_hard_negative_pools(clean_n30, catalog, semantic_router, pool_size=30, seed=42)
    write_jsonl(data_dir / "eval_hard_n30.jsonl", hard_n30)

    splits_to_run: list[tuple[str, list[dict[str, Any]]]] = [
        ("clean_n30", clean_n30),
        ("hard_n30", hard_n30),
    ]

    large_files = sorted(data_dir.glob("eval_clean_n*.jsonl"))
    for lf in large_files:
        if lf.name != "eval_clean_n30.jsonl":
            name = lf.stem.replace("eval_", "")
            splits_to_run.append((name, load_jsonl(lf)))

    ru_n30_path = data_dir / "eval_ru_n30.jsonl"
    if ru_n30_path.exists():
        ru_n30 = load_jsonl(ru_n30_path)
        ru_hard_n30 = build_hard_negative_pools(ru_n30, catalog, semantic_router, pool_size=30, seed=42)
        write_jsonl(data_dir / "eval_ru_hard_n30.jsonl", ru_hard_n30)
        splits_to_run.append(("ru_n30", ru_n30))
        splits_to_run.append(("ru_hard_n30", ru_hard_n30))

        for lf in sorted(data_dir.glob("eval_ru_n*.jsonl")):
            if lf.name != "eval_ru_n30.jsonl":
                name = lf.stem.replace("eval_", "")
                splits_to_run.append((name, load_jsonl(lf)))

    all_summary_rows: list[dict[str, Any]] = []
    all_adaptive_reports: list[dict[str, Any]] = []

    for split_name, records in splits_to_run:
        print(f"\n=== Running split: {split_name} ({len(records)} records) ===")
        t0 = time.perf_counter()
        rows, adaptive_rep = run_split_suite(
            split_name, records, catalog_by_name, routers, ks, out_dir
        )
        all_summary_rows.extend(rows)
        if adaptive_rep:
            all_adaptive_reports.append(adaptive_rep)
            tm = adaptive_rep["test_metrics"]
            print(
                f"  Adaptive-k (test): recall={tm['recall']:.3f}, abstain_rec={tm['abstention_recall']:.3f}, "
                f"abstain_f1={tm['abstention_f1']:.3f}, gate_acc={tm['combined_gate_accuracy']:.3f}, avg_k={tm['avg_k']:.2f}"
            )
        print(f"  Done in {time.perf_counter() - t0:.2f}s")

    write_csv(
        out_dir / "router_benchmark_summary.csv",
        all_summary_rows,
        fieldnames=[
            "benchmark",
            "eval_split",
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
    write_json(out_dir / "adaptive_calibration_report.json", all_adaptive_reports)
    print(f"\nSaved summary to {out_dir / 'router_benchmark_summary.csv'}")
    print(f"Saved adaptive report to {out_dir / 'adaptive_calibration_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
