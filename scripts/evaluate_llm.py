from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import ModelConfig, call_model_for_tool


NONE_TOOL_VALUES = {"", "none", "null", "no_tool", "no-tool"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate LLM tool selection after router shortlist."
    )
    parser.add_argument("--eval", default="data/eval_pools.jsonl")
    parser.add_argument("--router-predictions", default=None)
    parser.add_argument("--mode", default="all_tools")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--use-adaptive-shortlist", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--out", default="results/tool_call_accuracy.csv")
    parser.add_argument("--details", default="results/llm_calls.jsonl")
    parser.add_argument("--tools", default="data/tools_catalog.json")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--temperature", type=float, default=0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-consecutive-errors", type=int, default=5)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--enable-thinking", action="store_true")
    args = parser.parse_args()

    out_path = _resolve_path(args.out)
    details_path = _resolve_path(args.details)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    details_path.parent.mkdir(parents=True, exist_ok=True)

    env_cfg = ModelConfig.from_env()
    config = ModelConfig(
        api_base_url=(args.base_url or env_cfg.api_base_url).rstrip("/"),
        api_key=args.api_key if args.api_key is not None else env_cfg.api_key,
        model_name=args.model or env_cfg.model_name,
        disable_thinking=False if args.enable_thinking else env_cfg.disable_thinking,
    )

    try:
        eval_path = _resolve_path(args.eval)
        records = load_eval_records(eval_path)
    except Exception as exc:
        write_details(details_path, [{"status": "error", "error": str(exc)}])
        write_summary(
            out_path,
            {
                "status": "error",
                "mode": args.mode,
                "k": args.k,
                "total": 0,
                "accuracy": "",
                "no_tool_accuracy": "",
                "argument_exact_accuracy": "",
                "avg_api_prompt_tokens": "",
                "avg_api_completion_tokens": "",
                "avg_latency_ms": "",
                "errors": 1,
                "note": str(exc),
            },
        )
        print(f"Evaluation was not run: {exc}")
        return 1

    if args.limit is not None:
        records = records[: args.limit]

    catalog_by_name = load_tool_catalog(_resolve_path(args.tools), eval_path)
    predictions: list[dict[str, Any]] = []
    if args.mode != "all_tools" and args.router_predictions:
        path = _resolve_path(args.router_predictions)
        if path.exists():
            predictions = load_jsonl(path)
        else:
            print(f"Router predictions not found: {path}")
    pred_index = build_prediction_index(predictions, args.mode)

    existing_by_index: dict[int, dict[str, Any]] = {}
    if args.resume and details_path.exists():
        for row in load_jsonl(details_path):
            if row.get("status") == "ok" and isinstance(row.get("index"), int):
                existing_by_index[row["index"]] = row

    details: list[dict[str, Any]] = []
    consecutive_errors = 0
    aborted_reason: str | None = None
    candidate_counts: list[int] = []
    totals: dict[str, int] = {
        "total": 0,
        "correct": 0,
        "no_tool_total": 0,
        "no_tool_correct": 0,
        "arg_total": 0,
        "arg_exact": 0,
        "errors": 0,
        "latency_ms": 0,
        "api_prompt_tokens": 0,
        "api_prompt_count": 0,
        "api_completion_tokens": 0,
        "api_completion_count": 0,
    }

    for index, record in enumerate(records):
        query = extract_query(record)
        expected_tool = normalize_tool_name(extract_expected_tool(record))
        expected_args = extract_expected_args(record)
        tools = select_tools(
            record,
            pred_index,
            args.mode,
            args.k,
            index,
            catalog_by_name,
            use_adaptive=args.use_adaptive_shortlist,
        )
        candidate_names = [tool_name(tool) for tool in tools]
        candidate_counts.append(len(candidate_names))
        expected_tool_schema = _lookup_tool_schema(expected_tool, tools, catalog_by_name)

        if index in existing_by_index:
            cached = existing_by_index[index]
            selected_tool = normalize_tool_name(cached.get("selected_tool"))
            selected_args = cached.get("selected_args") if isinstance(cached.get("selected_args"), dict) else {}
            call_mode = cached.get("call_mode", "cached")
            latency_ms = int(cached.get("latency_ms") or 0)
            prompt_tokens = cached.get("prompt_tokens")
            completion_tokens = cached.get("completion_tokens")
            if prompt_tokens is None and isinstance(cached.get("raw"), dict):
                usage = cached["raw"].get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get("completion_tokens")
            raw_payload = cached.get("raw")
            consecutive_errors = 0
        else:
            if aborted_reason is not None:
                result = {
                    "selected_tool": None,
                    "args": {},
                    "raw": {"error": aborted_reason},
                    "latency_ms": 0,
                    "mode": "skipped_after_endpoint_error",
                    "prompt_tokens": None,
                    "completion_tokens": None,
                }
            else:
                result = call_model_for_tool(
                    query=query,
                    tools=tools,
                    timeout=args.timeout,
                    temperature=args.temperature,
                    config=config,
                    max_retries=args.max_retries,
                )
                if looks_like_endpoint_error(result):
                    consecutive_errors += 1
                    if consecutive_errors >= args.max_consecutive_errors:
                        aborted_reason = (
                            f"Aborted after {consecutive_errors} consecutive endpoint errors: "
                            + json.dumps(result.get("raw", {}), ensure_ascii=False)
                        )
                else:
                    consecutive_errors = 0

            selected_tool = normalize_tool_name(result.get("selected_tool"))
            selected_args = result.get("args") if isinstance(result.get("args"), dict) else {}
            call_mode = result.get("mode")
            latency_ms = int(result.get("latency_ms") or 0)
            prompt_tokens = result.get("prompt_tokens")
            completion_tokens = result.get("completion_tokens")
            raw_payload = result.get("raw")

        tool_correct = selected_tool == expected_tool
        args_exact = None
        if expected_tool is not None and expected_args is not None:
            totals["arg_total"] += 1
            args_exact = tool_correct and arguments_match(
                selected_args,
                expected_args,
                tool_schema=expected_tool_schema,
            )
            if args_exact:
                totals["arg_exact"] += 1

        totals["total"] += 1
        totals["correct"] += int(tool_correct)
        totals["latency_ms"] += latency_ms
        if isinstance(prompt_tokens, (int, float)):
            totals["api_prompt_tokens"] += int(prompt_tokens)
            totals["api_prompt_count"] += 1
        if isinstance(completion_tokens, (int, float)):
            totals["api_completion_tokens"] += int(completion_tokens)
            totals["api_completion_count"] += 1
        if expected_tool is None:
            totals["no_tool_total"] += 1
            totals["no_tool_correct"] += int(selected_tool is None)
        if call_mode in {"error", "schema_error", "skipped_after_endpoint_error"}:
            totals["errors"] += 1

        details.append(
            {
                "status": "ok" if call_mode not in {"error", "schema_error", "skipped_after_endpoint_error"} else "error",
                "index": index,
                "id": record.get("id") or record.get("query_id") or record.get("example_id"),
                "query": query,
                "mode": args.mode,
                "k": len(candidate_names) if args.mode == "all_tools" else args.k,
                "num_candidate_tools": len(candidate_names),
                "expected_tool": expected_tool,
                "expected_args": expected_args,
                "candidate_tools": candidate_names,
                "selected_tool": selected_tool,
                "selected_args": selected_args,
                "tool_correct": tool_correct,
                "args_exact": args_exact,
                "latency_ms": latency_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "call_mode": call_mode,
                "raw": raw_payload,
            }
        )

    effective_k: Any = (
        round(sum(candidate_counts) / len(candidate_counts), 2)
        if (args.mode == "all_tools" or args.use_adaptive_shortlist) and candidate_counts
        else args.k
    )
    write_details(details_path, details)
    summary = make_summary(args.mode, effective_k, totals, note=aborted_reason or "")
    write_summary(out_path, summary)
    print(f"Wrote summary: {out_path}")
    print(f"Wrote details: {details_path}")
    return 0


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _lookup_tool_schema(
    target_name: str | None,
    tools: list[dict[str, Any]],
    catalog_by_name: dict[str, dict[str, Any]],
) -> dict[str, Any] | None:
    if not target_name:
        return None
    for tool in tools:
        if tool_name(tool) == target_name:
            schema = tool.get("input_schema") or tool.get("parameters")
            if isinstance(schema, dict):
                return schema
    cat_tool = catalog_by_name.get(target_name)
    if isinstance(cat_tool, dict):
        schema = cat_tool.get("input_schema") or cat_tool.get("parameters")
        if isinstance(schema, dict):
            return schema
    return None


def load_eval_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Eval file not found: {path}")

    records: list[dict[str, Any]] = []
    for row in load_jsonl(path):
        nested = row.get("queries") or row.get("examples") or row.get("items")
        if isinstance(nested, list):
            parent_tools = first_list_value(
                row,
                ("tools", "tool_pool", "candidate_tools", "available_tools", "all_tools"),
            )
            for item in nested:
                if not isinstance(item, dict):
                    continue
                merged = dict(item)
                merged.setdefault("pool_id", row.get("id") or row.get("pool_id"))
                if parent_tools and not extract_tools(merged):
                    merged["tools"] = parent_tools
                records.append(merged)
        else:
            records.append(row)
    return records


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                value = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {exc}") from exc
            if isinstance(value, dict):
                rows.append(value)
    return rows


def build_prediction_index(
    predictions: list[dict[str, Any]], mode: str
) -> dict[str, dict[Any, dict[str, Any]]]:
    by_index: dict[int, dict[str, Any]] = {}
    by_id: dict[str, dict[str, Any]] = {}
    by_query: dict[str, dict[str, Any]] = {}

    for prediction in predictions:
        method = prediction.get("method") or prediction.get("mode") or prediction.get("router")
        if method is not None and str(method) != mode:
            continue

        if isinstance(prediction.get("record_index"), int):
            by_index[prediction["record_index"]] = prediction
        for key in ("id", "query_id", "example_id", "eval_id"):
            val = prediction.get(key)
            if val is not None:
                by_id[str(val)] = prediction
        query = prediction.get("query")
        if isinstance(query, str) and query and query not in by_query:
            by_query[query] = prediction

    return {"by_index": by_index, "by_id": by_id, "by_query": by_query}


def select_tools(
    record: dict[str, Any],
    pred_index: dict[str, dict[Any, dict[str, Any]]],
    mode: str,
    k: int,
    index: int,
    catalog_by_name: dict[str, dict[str, Any]],
    use_adaptive: bool = False,
) -> list[dict[str, Any]]:
    all_tools = extract_tools(record, catalog_by_name)
    if mode == "all_tools":
        return all_tools

    prediction = find_prediction_fast(record, pred_index, index)
    if use_adaptive and prediction is not None and isinstance(prediction.get("adaptive_tools"), list):
        return resolve_tools(prediction["adaptive_tools"], all_tools, catalog_by_name)

    predicted = extract_predicted_tools(prediction, mode) if prediction else []
    tools = resolve_tools(predicted, all_tools, catalog_by_name)
    if k <= 0:
        return []
    return tools[:k]


def find_prediction_fast(
    record: dict[str, Any],
    pred_index: dict[str, dict[Any, dict[str, Any]]],
    index: int,
) -> dict[str, Any] | None:
    if index in pred_index["by_index"]:
        return pred_index["by_index"][index]
    for key in ("id", "query_id", "example_id", "pool_id"):
        val = record.get(key)
        if val is not None and str(val) in pred_index["by_id"]:
            return pred_index["by_id"][str(val)]
    query = extract_query(record)
    if query and query in pred_index["by_query"]:
        return pred_index["by_query"][query]
    return None


def extract_tools(
    record: dict[str, Any],
    catalog_by_name: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    tools = first_list_value(
        record,
        ("tools", "tool_pool", "candidate_tools", "available_tools", "all_tools"),
    )
    if not tools:
        return []
    catalog_by_name = catalog_by_name or {}
    normalized: list[dict[str, Any]] = []
    for tool in tools:
        if isinstance(tool, dict):
            normalized.append(tool)
        elif isinstance(tool, str):
            normalized.append(
                catalog_by_name.get(tool)
                or {"name": tool, "description": "", "parameters": {}}
            )
    return normalized


def extract_predicted_tools(
    prediction: dict[str, Any],
    mode: str,
) -> list[Any]:
    nested = prediction.get("predictions") or prediction.get("methods")
    if isinstance(nested, dict) and isinstance(nested.get(mode), list):
        return nested[mode]

    for key in (
        mode,
        f"{mode}_tools",
        f"{mode}_top_tools",
        "predicted_tools",
        "top_tools",
        "tools",
        "tool_names",
        "top_k",
    ):
        value = prediction.get(key)
        if isinstance(value, list):
            return value
    return []


def resolve_tools(
    predicted: list[Any],
    all_tools: list[dict[str, Any]],
    catalog_by_name: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    by_name = {tool_name(tool): tool for tool in all_tools if tool_name(tool)}
    resolved: list[dict[str, Any]] = []
    for item in predicted:
        if isinstance(item, dict):
            name = tool_name(item) or item.get("tool") or item.get("tool_name")
            if item.get("description") or item.get("parameters") or item.get("input_schema"):
                resolved.append(item)
            elif name in by_name:
                resolved.append(by_name[name])
            elif name in catalog_by_name:
                resolved.append(catalog_by_name[name])
            elif name:
                resolved.append({"name": name, "description": "", "parameters": {}})
        elif isinstance(item, str):
            if item in by_name:
                resolved.append(by_name[item])
            elif item in catalog_by_name:
                resolved.append(catalog_by_name[item])
            else:
                resolved.append({"name": item, "description": "", "parameters": {}})
    return resolved


def load_tool_catalog(
    explicit_path: Path | None,
    eval_path: Path,
) -> dict[str, dict[str, Any]]:
    candidates = [
        explicit_path,
        eval_path.parent / "tools_catalog.json",
        eval_path.parent / "tools.json",
        PROJECT_ROOT / "data" / "tools_catalog.json",
        PROJECT_ROOT / "data" / "tools.json",
    ]
    for path in candidates:
        if path is None or not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, list):
            continue
        catalog = {
            tool_name(tool): tool
            for tool in payload
            if isinstance(tool, dict) and tool_name(tool)
        }
        if catalog:
            return catalog
    return {}


def extract_query(record: dict[str, Any]) -> str:
    for key in ("query", "user_query", "input", "prompt"):
        value = record.get(key)
        if value is not None:
            return str(value)
    return ""


def extract_expected_tool(record: dict[str, Any]) -> Any:
    for key in ("expected_tool", "target_tool", "gold_tool", "label"):
        if key in record:
            return record[key]
    return None


def extract_expected_args(record: dict[str, Any]) -> dict[str, Any] | None:
    for key in ("expected_args", "target_args", "gold_args", "args"):
        if key not in record:
            continue
        value = record[key]
        if value is None:
            return None
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None
    return None


def normalize_tool_name(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in NONE_TOOL_VALUES:
        return None
    return text


def tool_name(tool: dict[str, Any]) -> str:
    function = tool.get("function")
    if isinstance(function, dict) and function.get("name"):
        return str(function["name"])
    for key in ("name", "tool_name"):
        if tool.get(key):
            return str(tool[key])
    return ""


def first_list_value(record: dict[str, Any], keys: tuple[str, ...]) -> list[Any]:
    for key in keys:
        value = record.get(key)
        if isinstance(value, list):
            return value
    return []


def _schema_props(schema: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    props = schema.get("properties")
    return props if isinstance(props, dict) else {}


def _is_array_schema(prop_schema: Any) -> bool:
    if not isinstance(prop_schema, dict):
        return False
    raw_type = str(prop_schema.get("type") or "").strip().lower()
    return raw_type in {"array", "arraylist", "list", "tuple"}


def arguments_match(
    selected: dict[str, Any],
    expected: dict[str, Any],
    tool_schema: dict[str, Any] | None = None,
) -> bool:
    """Recursive BFCL-aware argument matcher.

    Handles nested dicts with BFCL alternative lists (e.g. ``{"method": ["GET"]}``),
    numeric ``int == float`` equivalence inside nested lists/dicts, and array-typed
    parameters without misinterpreting them as scalar alternatives.
    """
    if not isinstance(selected, dict) or not isinstance(expected, dict):
        return False

    unexpected_keys = {
        key for key in (set(selected) - set(expected)) if not is_optional_empty(selected.get(key))
    }
    if unexpected_keys:
        return False

    props = _schema_props(tool_schema)
    for key, expected_value in expected.items():
        prop_schema = props.get(key)
        alternatives = expected_value if isinstance(expected_value, list) else [expected_value]
        if key not in selected:
            if any(is_optional_empty(value) for value in alternatives):
                continue
            return False

        selected_value = selected[key]
        if not _match_expected_field(selected_value, expected_value, prop_schema):
            return False

    return True


def _match_expected_field(
    selected_value: Any,
    expected_value: Any,
    prop_schema: Any = None,
) -> bool:
    if isinstance(expected_value, dict):
        nested_schema = prop_schema if isinstance(prop_schema, dict) else None
        return isinstance(selected_value, dict) and arguments_match(
            selected_value, expected_value, tool_schema=nested_schema
        )

    if isinstance(expected_value, list):
        # Direct list match: handles schema type=array (e.g. ["fileWatchQueue"]) and 2D arrays (e.g. [[10,15],[20,25]]).
        if isinstance(selected_value, list):
            if _is_array_schema(prop_schema) or any(isinstance(item, list) for item in expected_value):
                if values_equal(selected_value, expected_value):
                    return True
            elif values_equal(selected_value, expected_value):
                return True

        # BFCL alternative list: any alternative matches (including nested dicts or inner lists).
        for alternative in expected_value:
            if _match_single_alternative(selected_value, alternative, prop_schema):
                return True
        return False

    return values_equal(selected_value, expected_value)


def _match_single_alternative(
    selected_value: Any,
    alternative: Any,
    prop_schema: Any = None,
) -> bool:
    if isinstance(alternative, dict) and isinstance(selected_value, dict):
        nested_schema = prop_schema if isinstance(prop_schema, dict) else None
        return arguments_match(selected_value, alternative, tool_schema=nested_schema)
    return values_equal(selected_value, alternative)


def values_equal(left: Any, right: Any) -> bool:
    if is_optional_empty(left) and is_optional_empty(right):
        return True
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return False
        return all(values_equal(l_item, r_item) for l_item, r_item in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        if set(left.keys()) != set(right.keys()):
            return False
        return all(values_equal(left[k], right[k]) for k in left)
    return normalized_scalar(left) == normalized_scalar(right)


def normalized_scalar(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def is_optional_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def looks_like_endpoint_error(result: dict[str, Any]) -> bool:
    if result.get("mode") != "error":
        return False
    text = json.dumps(result.get("raw", {}), ensure_ascii=False).lower()
    markers = (
        "connection",
        "connect",
        "timeout",
        "timed out",
        "refused",
        "unreachable",
        "no route",
        "name resolution",
        "max retries",
    )
    return any(marker in text for marker in markers)


def make_summary(
    mode: str,
    k: int,
    totals: dict[str, int],
    note: str = "",
) -> dict[str, Any]:
    total = totals["total"]
    no_tool_total = totals["no_tool_total"]
    arg_total = totals["arg_total"]
    return {
        "status": "ok" if not note else "partial",
        "mode": mode,
        "k": k,
        "total": total,
        "accuracy": safe_ratio(totals["correct"], total),
        "no_tool_accuracy": safe_ratio(totals["no_tool_correct"], no_tool_total),
        "argument_exact_accuracy": safe_ratio(totals["arg_exact"], arg_total),
        "avg_api_prompt_tokens": safe_ratio(totals["api_prompt_tokens"], totals["api_prompt_count"]),
        "avg_api_completion_tokens": safe_ratio(
            totals["api_completion_tokens"], totals["api_completion_count"]
        ),
        "avg_latency_ms": safe_ratio(totals["latency_ms"], total),
        "errors": totals["errors"],
        "note": note,
    }


def safe_ratio(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return ""
    return f"{numerator / denominator:.6f}"


def write_details(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_summary(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "status",
        "mode",
        "k",
        "total",
        "accuracy",
        "no_tool_accuracy",
        "argument_exact_accuracy",
        "avg_api_prompt_tokens",
        "avg_api_completion_tokens",
        "avg_latency_ms",
        "errors",
        "note",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
