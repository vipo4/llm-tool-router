from __future__ import annotations

import json
import math
import re
from typing import Any, Iterable


TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _is_no_tool(value: Any) -> bool:
    return str(value or "").strip().lower() in {"", "none", "null", "no_tool", "no-tool"}


def _prediction_names(prediction: Any) -> list[str]:
    if prediction is None:
        return []

    if isinstance(prediction, dict):
        for key in ("predicted_tools", "tools", "top_tools", "predictions"):
            if key in prediction:
                return _prediction_names(prediction[key])
        if "name" in prediction:
            return [str(prediction["name"])]
        if "tool" in prediction:
            return _prediction_names(prediction["tool"])
        if "tool_name" in prediction:
            return [str(prediction["tool_name"])]
        return []

    if isinstance(prediction, str):
        return [prediction]

    if isinstance(prediction, Iterable):
        names: list[str] = []
        for item in prediction:
            names.extend(_prediction_names(item))
        return names

    return [str(prediction)]


def router_recall_summary(
    records: list[dict[str, Any]], predictions: list[Any], k: int
) -> dict[str, Any]:
    covered = 0
    total = 0
    rr_sum = 0.0
    ndcg_sum = 0.0

    for index, record in enumerate(records):
        expected = record.get("expected_tool")
        if _is_no_tool(expected):
            continue

        total += 1
        prediction = predictions[index] if index < len(predictions) else []
        top_k = _prediction_names(prediction)[:k]
        expected_str = str(expected)
        if expected_str in top_k:
            covered += 1
            rank = top_k.index(expected_str) + 1
            rr_sum += 1.0 / rank
            ndcg_sum += 1.0 / math.log2(rank + 1)

    recall = covered / total if total else 0.0
    mrr = rr_sum / total if total else 0.0
    ndcg = ndcg_sum / total if total else 0.0
    return {
        "recall": recall,
        "mrr": mrr,
        "ndcg": ndcg,
        "covered": covered,
        "total": total,
    }


def router_recall_at_k(
    records: list[dict[str, Any]], predictions: list[Any], k: int
) -> float:
    """Recall@k over records where expected_tool is not 'none'."""
    return float(router_recall_summary(records, predictions, k)["recall"])


def router_mrr_at_k(
    records: list[dict[str, Any]], predictions: list[Any], k: int
) -> float:
    """Mean Reciprocal Rank@k over records where expected_tool is not 'none'."""
    return float(router_recall_summary(records, predictions, k)["mrr"])


def abstention_auroc(
    records: list[dict[str, Any]], top1_scores: list[float]
) -> float | None:
    """ROC AUC for separating tool-required (1) vs no-tool (0) queries by top-1 score."""
    positives: list[float] = []
    negatives: list[float] = []
    for index, record in enumerate(records):
        if index >= len(top1_scores):
            break
        score = float(top1_scores[index])
        if _is_no_tool(record.get("expected_tool")):
            negatives.append(score)
        else:
            positives.append(score)

    if not positives or not negatives:
        return None

    wins = 0.0
    for pos in positives:
        for neg in negatives:
            if pos > neg:
                wins += 1.0
            elif math.isclose(pos, neg):
                wins += 0.5
    return wins / (len(positives) * len(negatives))


def _text_for_token_estimate(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def estimate_tokens(value: Any, model: str = "gpt-4o-mini") -> int:
    text = _text_for_token_estimate(value)
    if not text:
        return 0

    try:
        import tiktoken

        try:
            encoding = tiktoken.encoding_for_model(model)
        except Exception:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
    except Exception:
        pieces = TOKEN_RE.findall(text)
        word_estimate = math.ceil(len(pieces) * 1.3)
        char_estimate = math.ceil(len(text) / 4)
        return max(1, word_estimate, char_estimate)


__all__ = [
    "abstention_auroc",
    "estimate_tokens",
    "router_mrr_at_k",
    "router_recall_at_k",
    "router_recall_summary",
]
