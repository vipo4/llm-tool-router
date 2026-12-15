from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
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
    evaluate_conformal_policy,
    evaluate_largest_gap,
    select_conformal_shortlist,
)
from src.metrics import _is_no_tool, router_recall_summary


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Fixed-k, EMNLP'25 Largest-Gap, Heuristic Grid, and Split Conformal Prediction.")
    parser.add_argument("--data-dir", default="data/benchmark_v2")
    parser.add_argument("--results-dir", default="results/benchmark_v2")
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--export-alpha", type=float, default=0.10)
    args = parser.parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    res_dir = PROJECT_ROOT / args.results_dir

    splits = ["clean_n30", "hard_n30", "clean_n150", "ru_n30", "ru_hard_n30", "ru_n150"]
    comparison_rows: list[dict[str, Any]] = []
    conformal_curve_rows: list[dict[str, Any]] = []

    for split_name in splits:
        eval_path = data_dir / f"eval_{split_name}.jsonl"
        pred_path = res_dir / f"sota_predictions_{split_name}.jsonl"
        if not eval_path.exists() or not pred_path.exists():
            continue

        records = load_jsonl(eval_path)
        preds = load_jsonl(pred_path)
        dev_idx = [i for i, r in enumerate(records) if r.get("split") == "dev"]
        test_idx = [i for i, r in enumerate(records) if r.get("split") != "dev"]
        dev_recs = [records[i] for i in dev_idx]
        test_recs = [records[i] for i in test_idx]

        grouped: dict[tuple[str, str], dict[int, dict[str, Any]]] = defaultdict(dict)
        for p in preds:
            key = (str(p.get("catalog", "raw")), str(p["method"]))
            grouped[key][int(p["record_index"])] = p

        exported_llm_preds: list[dict[str, Any]] = []

        for (catalog_tag, method_name), by_idx in sorted(grouped.items()):
            # Focus gating/conformal comparison on calibrated rerankers + dense
            if not any(tag in method_name for tag in ("rerank", "listwise")):
                continue
            if len(by_idx) < len(records):
                continue

            dev_preds = [by_idx[i] for i in dev_idx]
            test_preds = [by_idx[i] for i in test_idx]

            # 1. Fixed-k=4 baseline
            r4 = router_recall_summary(test_recs, [p["predicted_tools"] for p in test_preds], k=4)
            comparison_rows.append(
                {
                    "benchmark": split_name,
                    "catalog": catalog_tag,
                    "router": method_name,
                    "policy": "fixed_k4",
                    "target_coverage": "",
                    "recall": f"{r4['recall']:.6f}",
                    "abstention_recall": "0.000000",
                    "abstention_f1": "0.000000",
                    "gate_accuracy": f"{r4['covered'] / len(test_recs):.6f}",
                    "avg_k": "4.000",
                    "avg_k_tool": "4.000",
                    "p_threshold": "",
                }
            )

            # 2. EMNLP 2025 Largest-Gap Adaptive-k (parameter-free)
            gap_m = evaluate_largest_gap(test_recs, test_preds, k_min=1, k_max=args.k_max, buffer=0)
            comparison_rows.append(
                {
                    "benchmark": split_name,
                    "catalog": catalog_tag,
                    "router": method_name,
                    "policy": "largest_gap_emnlp25",
                    "target_coverage": "",
                    "recall": f"{gap_m['recall']:.6f}",
                    "abstention_recall": f"{gap_m['abstention_recall']:.6f}",
                    "abstention_f1": f"{gap_m['abstention_f1']:.6f}",
                    "gate_accuracy": f"{gap_m['combined_gate_accuracy']:.6f}",
                    "avg_k": f"{gap_m['avg_k']:.3f}",
                    "avg_k_tool": f"{gap_m['avg_k_tool']:.3f}",
                    "p_threshold": "",
                }
            )

            # 3. Heuristic Grid Adaptive-k (calibrated on dev)
            h_pol, _ = calibrate_adaptive_policy(dev_recs, dev_preds, k_min=1, k_max=args.k_max)
            h_m = evaluate_adaptive_policy(test_recs, test_preds, h_pol)
            comparison_rows.append(
                {
                    "benchmark": split_name,
                    "catalog": catalog_tag,
                    "router": method_name,
                    "policy": "heuristic_grid",
                    "target_coverage": "",
                    "recall": f"{h_m['recall']:.6f}",
                    "abstention_recall": f"{h_m['abstention_recall']:.6f}",
                    "abstention_f1": f"{h_m['abstention_f1']:.6f}",
                    "gate_accuracy": f"{h_m['combined_gate_accuracy']:.6f}",
                    "avg_k": f"{h_m['avg_k']:.3f}",
                    "avg_k_tool": f"{h_m['avg_k_tool']:.3f}",
                    "p_threshold": f"{h_pol.tau_none:.4f}",
                }
            )

            # 4. Split Conformal Prediction curve across alpha
            curve = evaluate_conformal_curve(
                dev_recs,
                dev_preds,
                test_recs,
                test_preds,
                alphas=(0.05, 0.08, 0.10, 0.15, 0.20, 0.25),
                k_max=args.k_max,
            )
            for pt in curve:
                tm = pt["test_metrics"]
                pol = pt["policy"]
                conformal_curve_rows.append(
                    {
                        "benchmark": split_name,
                        "catalog": catalog_tag,
                        "router": method_name,
                        "alpha": pt["alpha"],
                        "target_coverage": pt["target_coverage"],
                        "empirical_recall": f"{tm['recall']:.6f}",
                        "abstention_recall": f"{tm['abstention_recall']:.6f}",
                        "abstention_precision": f"{tm['abstention_precision']:.6f}",
                        "abstention_f1": f"{tm['abstention_f1']:.6f}",
                        "gate_accuracy": f"{tm['combined_gate_accuracy']:.6f}",
                        "avg_k": f"{tm['avg_k']:.3f}",
                        "avg_k_tool": f"{tm['avg_k_tool']:.3f}",
                        "p_threshold": f"{pol['p_threshold']:.6f}",
                        "n_cal": pol["n_cal"],
                    }
                )
                if abs(pt["alpha"] - args.export_alpha) < 1e-6:
                    comparison_rows.append(
                        {
                            "benchmark": split_name,
                            "catalog": catalog_tag,
                            "router": method_name,
                            "policy": f"conformal_a{int(round(args.export_alpha*100)):02d}",
                            "target_coverage": f"{pt['target_coverage']:.2f}",
                            "recall": f"{tm['recall']:.6f}",
                            "abstention_recall": f"{tm['abstention_recall']:.6f}",
                            "abstention_f1": f"{tm['abstention_f1']:.6f}",
                            "gate_accuracy": f"{tm['combined_gate_accuracy']:.6f}",
                            "avg_k": f"{tm['avg_k']:.3f}",
                            "avg_k_tool": f"{tm['avg_k_tool']:.3f}",
                            "p_threshold": f"{pol['p_threshold']:.4f}",
                        }
                    )

            # Export conformal adaptive predictions for end-to-end LLM evaluation
            c_pol = calibrate_conformal_policy(dev_recs, dev_preds, alpha=args.export_alpha, k_max=args.k_max)
            for idx in range(len(records)):
                base_p = dict(by_idx[idx])
                sel, abstained = select_conformal_shortlist(
                    base_p["predicted_tools"], base_p["scores"], c_pol
                )
                base_p["method"] = f"{catalog_tag}__{method_name}__conformal"
                base_p["adaptive_tools"] = sel
                base_p["abstained"] = abstained
                base_p["conformal_alpha"] = args.export_alpha
                base_p["conformal_p_threshold"] = c_pol.p_threshold
                exported_llm_preds.append(base_p)

        if exported_llm_preds:
            write_jsonl(res_dir / f"conformal_predictions_{split_name}.jsonl", exported_llm_preds)

    write_csv(
        res_dir / "adaptive_policy_comparison.csv",
        comparison_rows,
        fieldnames=[
            "benchmark",
            "catalog",
            "router",
            "policy",
            "target_coverage",
            "recall",
            "abstention_recall",
            "abstention_f1",
            "gate_accuracy",
            "avg_k",
            "avg_k_tool",
            "p_threshold",
        ],
    )
    write_csv(
        res_dir / "conformal_risk_coverage.csv",
        conformal_curve_rows,
        fieldnames=[
            "benchmark",
            "catalog",
            "router",
            "alpha",
            "target_coverage",
            "empirical_recall",
            "abstention_recall",
            "abstention_precision",
            "abstention_f1",
            "gate_accuracy",
            "avg_k",
            "avg_k_tool",
            "p_threshold",
            "n_cal",
        ],
    )
    print(f"Saved {len(comparison_rows)} rows -> {res_dir / 'adaptive_policy_comparison.csv'}")
    print(f"Saved {len(conformal_curve_rows)} rows -> {res_dir / 'conformal_risk_coverage.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
