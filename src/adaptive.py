from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from src.metrics import _is_no_tool


@dataclass(frozen=True)
class AdaptivePolicy:
    """Calibrated thresholds for Heuristic Pre-LLM Abstention and Adaptive-k selection."""

    tau_none: float = 0.35
    gamma: float = 0.50
    tau_min: float = 0.15
    k_min: int = 1
    k_max: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AdaptivePolicy:
        return cls(
            tau_none=float(data["tau_none"]),
            gamma=float(data["gamma"]),
            tau_min=float(data["tau_min"]),
            k_min=int(data.get("k_min", 1)),
            k_max=int(data.get("k_max", 8)),
        )


@dataclass(frozen=True)
class ConformalPolicy:
    """Split Conformal Prediction threshold for finite-sample coverage guarantee 1 - alpha.

    A tool t is included in C_alpha(x) iff nonconformity score 1 - p(t|x) <= q_hat,
    equivalently p(t|x) >= p_threshold (= 1 - q_hat). When C_alpha(x) is empty,
    the router naturally abstains before calling the LLM without an extra threshold.
    """

    alpha: float
    q_hat: float
    p_threshold: float
    n_cal: int
    k_max: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_adaptive_shortlist(
    ranked_tools: list[str],
    scores: list[float],
    policy: AdaptivePolicy,
) -> tuple[list[str], bool]:
    """Select variable-length shortlist from calibrated scores (Heuristic Grid policy)."""
    if not ranked_tools or not scores:
        return [], True

    top1 = float(scores[0])
    if top1 < policy.tau_none:
        return [], True

    threshold = max(policy.tau_min, policy.gamma * top1)
    selected: list[str] = []
    limit = min(policy.k_max, len(ranked_tools), len(scores))
    for idx in range(limit):
        if idx < policy.k_min or float(scores[idx]) >= threshold:
            selected.append(ranked_tools[idx])
        else:
            break
    return selected, False


def select_largest_gap_shortlist(
    ranked_tools: list[str],
    scores: list[float],
    k_min: int = 1,
    k_max: int = 8,
    buffer: int = 0,
    tau_none: float | None = None,
) -> tuple[list[str], bool]:
    """Parameter-free Largest-Gap Adaptive-k (Taguchi et al., EMNLP 2025, arXiv:2506.08479).

    Finds the steepest drop between consecutive sorted relevance scores within ``k_max``
    and truncates the shortlist at that elbow (optionally with an abstention gate).
    """
    if not ranked_tools or not scores:
        return [], True

    if tau_none is not None and float(scores[0]) < tau_none:
        return [], True

    limit = min(k_max, len(ranked_tools), len(scores))
    if limit <= k_min:
        return ranked_tools[:limit], False

    best_cut = k_min
    best_gap = -math.inf
    for idx in range(k_min - 1, limit - 1):
        gap = float(scores[idx]) - float(scores[idx + 1])
        if gap > best_gap:
            best_gap = gap
            best_cut = idx + 1

    final_k = min(limit, best_cut + max(0, buffer))
    return ranked_tools[:final_k], False


def calibrate_conformal_policy(
    dev_records: list[dict[str, Any]],
    dev_predictions: list[dict[str, Any]],
    alpha: float = 0.10,
    k_max: int = 8,
) -> ConformalPolicy:
    """Compute exact finite-sample Split Conformal quantile q_hat on dev tool-required cases.

    Nonconformity score: s_i = 1 - p(t*_i | x_i), or 1.0 if t*_i is absent from top candidates.
    Finite-sample quantile level: ceil((n + 1) * (1 - alpha)) / n.
    Guarantee (under exchangeability): P(t* in C_alpha(x)) >= 1 - alpha.
    """
    nonconformity: list[float] = []
    for record, pred in zip(dev_records, dev_predictions):
        expected = record.get("expected_tool")
        if _is_no_tool(expected):
            continue
        ranked_tools = list(pred.get("predicted_tools") or [])[:k_max]
        scores = [float(s) for s in (pred.get("scores") or [])[:k_max]]
        expected_str = str(expected)
        if expected_str in ranked_tools:
            pos = ranked_tools.index(expected_str)
            p_true = scores[pos] if pos < len(scores) else 0.0
        else:
            p_true = 0.0
        nonconformity.append(1.0 - p_true)

    n = len(nonconformity)
    if n == 0:
        return ConformalPolicy(alpha=alpha, q_hat=1.0, p_threshold=0.0, n_cal=0, k_max=k_max)

    nonconformity.sort()
    rank = min(n, max(1, math.ceil((n + 1) * (1.0 - alpha))))
    q_hat = float(nonconformity[rank - 1])
    p_threshold = max(0.0, 1.0 - q_hat)
    return ConformalPolicy(
        alpha=alpha,
        q_hat=round(q_hat, 8),
        p_threshold=round(p_threshold, 8),
        n_cal=n,
        k_max=k_max,
    )


def select_conformal_shortlist(
    ranked_tools: list[str],
    scores: list[float],
    policy: ConformalPolicy,
) -> tuple[list[str], bool]:
    """Return conformal prediction set C_alpha(x); empty set triggers natural abstention."""
    if not ranked_tools or not scores:
        return [], True

    limit = min(policy.k_max, len(ranked_tools), len(scores))
    selected = [
        ranked_tools[i]
        for i in range(limit)
        if (1.0 - float(scores[i])) <= policy.q_hat + 1e-12
    ]
    return selected, (len(selected) == 0)


def _summarize_selections(
    records: list[dict[str, Any]],
    selections: list[tuple[list[str], bool]],
) -> dict[str, Any]:
    tool_total = 0
    tool_covered = 0
    tool_false_abstain = 0
    no_tool_total = 0
    no_tool_abstained = 0
    k_values: list[int] = []
    k_tool_only: list[int] = []

    for record, (selected, abstained) in zip(records, selections):
        k_values.append(len(selected))
        expected = record.get("expected_tool")
        if _is_no_tool(expected):
            no_tool_total += 1
            if abstained:
                no_tool_abstained += 1
        else:
            tool_total += 1
            k_tool_only.append(len(selected))
            if abstained:
                tool_false_abstain += 1
            if str(expected) in selected:
                tool_covered += 1

    recall = tool_covered / tool_total if tool_total else 0.0
    abstention_recall = no_tool_abstained / no_tool_total if no_tool_total else 0.0
    abstain_pred_total = no_tool_abstained + tool_false_abstain
    abstention_precision = (
        no_tool_abstained / abstain_pred_total if abstain_pred_total else 0.0
    )
    abstention_f1 = (
        (2 * abstention_precision * abstention_recall / (abstention_precision + abstention_recall))
        if (abstention_precision + abstention_recall) > 0
        else 0.0
    )
    total = tool_total + no_tool_total
    combined_gate_accuracy = (tool_covered + no_tool_abstained) / total if total else 0.0
    avg_k = sum(k_values) / len(k_values) if k_values else 0.0
    avg_k_tool = sum(k_tool_only) / len(k_tool_only) if k_tool_only else 0.0

    return {
        "recall": recall,
        "tool_covered": tool_covered,
        "tool_total": tool_total,
        "false_abstention_rate": tool_false_abstain / tool_total if tool_total else 0.0,
        "abstention_recall": abstention_recall,
        "abstention_precision": abstention_precision,
        "abstention_f1": abstention_f1,
        "no_tool_abstained": no_tool_abstained,
        "no_tool_total": no_tool_total,
        "combined_gate_accuracy": combined_gate_accuracy,
        "avg_k": avg_k,
        "avg_k_tool": avg_k_tool,
    }


def evaluate_adaptive_policy(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    policy: AdaptivePolicy,
) -> dict[str, Any]:
    selections = [
        select_adaptive_shortlist(
            list(pred.get("predicted_tools") or []),
            [float(s) for s in (pred.get("scores") or [])],
            policy,
        )
        for pred in predictions
    ]
    return _summarize_selections(records, selections)


def evaluate_largest_gap(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    k_min: int = 1,
    k_max: int = 8,
    buffer: int = 0,
    tau_none: float | None = None,
) -> dict[str, Any]:
    selections = [
        select_largest_gap_shortlist(
            list(pred.get("predicted_tools") or []),
            [float(s) for s in (pred.get("scores") or [])],
            k_min=k_min,
            k_max=k_max,
            buffer=buffer,
            tau_none=tau_none,
        )
        for pred in predictions
    ]
    return _summarize_selections(records, selections)


def evaluate_conformal_policy(
    records: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    policy: ConformalPolicy,
) -> dict[str, Any]:
    selections = [
        select_conformal_shortlist(
            list(pred.get("predicted_tools") or []),
            [float(s) for s in (pred.get("scores") or [])],
            policy,
        )
        for pred in predictions
    ]
    return _summarize_selections(records, selections)


def evaluate_conformal_curve(
    dev_records: list[dict[str, Any]],
    dev_predictions: list[dict[str, Any]],
    test_records: list[dict[str, Any]],
    test_predictions: list[dict[str, Any]],
    alphas: tuple[float, ...] = (0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30),
    k_max: int = 8,
) -> list[dict[str, Any]]:
    """Run Split Conformal calibration on dev and out-of-sample evaluation on test across alphas."""
    curve: list[dict[str, Any]] = []
    for alpha in alphas:
        policy = calibrate_conformal_policy(dev_records, dev_predictions, alpha=alpha, k_max=k_max)
        test_metrics = evaluate_conformal_policy(test_records, test_predictions, policy)
        curve.append(
            {
                "alpha": alpha,
                "target_coverage": round(1.0 - alpha, 4),
                "policy": policy.to_dict(),
                "test_metrics": test_metrics,
            }
        )
    return curve


def calibrate_adaptive_policy(
    dev_records: list[dict[str, Any]],
    dev_predictions: list[dict[str, Any]],
    k_min: int = 1,
    k_max: int = 8,
    min_recall_drop: float = 0.02,
    k_penalty: float = 0.015,
) -> tuple[AdaptivePolicy, dict[str, Any]]:
    """Calibrate Heuristic Grid (tau_none, gamma, tau_min) strictly on dev split."""
    ceiling_metrics = evaluate_adaptive_policy(
        dev_records,
        dev_predictions,
        AdaptivePolicy(tau_none=0.0, gamma=0.0, tau_min=0.0, k_min=k_max, k_max=k_max),
    )
    recall_floor = max(0.0, ceiling_metrics["recall"] - min_recall_drop)

    top1_scores = sorted({
        round(float((p.get("scores") or [0.0])[0]), 4)
        for p in dev_predictions
        if p.get("scores")
    })
    tau_none_grid = sorted(
        {0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8}
        | {round((a + b) / 2.0, 4) for a, b in zip(top1_scores, top1_scores[1:])}
    )
    gamma_grid = [0.15, 0.25, 0.35, 0.50, 0.65, 0.80, 0.90]
    tau_min_grid = [0.05, 0.10, 0.20, 0.30, 0.45]

    best_policy: AdaptivePolicy | None = None
    best_metrics: dict[str, Any] | None = None
    best_obj = -math.inf

    for tau_none in tau_none_grid:
        for gamma in gamma_grid:
            for tau_min in tau_min_grid:
                policy = AdaptivePolicy(
                    tau_none=tau_none,
                    gamma=gamma,
                    tau_min=tau_min,
                    k_min=k_min,
                    k_max=k_max,
                )
                metrics = evaluate_adaptive_policy(dev_records, dev_predictions, policy)
                if metrics["recall"] + 1e-9 < recall_floor:
                    continue
                objective = (
                    metrics["combined_gate_accuracy"]
                    - k_penalty * (metrics["avg_k"] / max(k_max, 1))
                )
                if objective > best_obj:
                    best_obj = objective
                    best_policy = policy
                    best_metrics = metrics

    if best_policy is None or best_metrics is None:
        best_policy = AdaptivePolicy(tau_none=0.1, gamma=0.2, tau_min=0.05, k_min=k_min, k_max=k_max)
        best_metrics = evaluate_adaptive_policy(dev_records, dev_predictions, best_policy)

    return best_policy, best_metrics


__all__ = [
    "AdaptivePolicy",
    "ConformalPolicy",
    "calibrate_adaptive_policy",
    "calibrate_conformal_policy",
    "evaluate_adaptive_policy",
    "evaluate_conformal_curve",
    "evaluate_conformal_policy",
    "evaluate_largest_gap",
    "select_adaptive_shortlist",
    "select_conformal_shortlist",
    "select_largest_gap_shortlist",
]
