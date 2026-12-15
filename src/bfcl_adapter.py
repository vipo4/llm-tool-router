"""Utilities for adapting BFCL-like records to router benchmark data.

The module accepts records with several common field-name variants and emits:
- a normalized tool catalog;
- evaluation pools with one expected tool plus sampled distractors.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import random
import re
from collections.abc import Iterable, Mapping
from typing import Any


LOGGER = logging.getLogger(__name__)

NONE_TOOL = "none"

QUERY_FIELDS = ("question", "query", "prompt", "instruction", "user_query", "messages")
TOOL_FIELDS = (
    "function",
    "functions",
    "tools",
    "tool",
    "available_functions",
    "function_list",
    "api_list",
)
EXPECTED_FIELDS = (
    "ground_truth",
    "answer",
    "expected_tool",
    "expected",
    "target",
    "tool_call",
    "tool_calls",
    "golden",
)
CATEGORY_FIELDS = ("category", "type", "subset", "split", "test_category", "sub_category")

NONE_MARKERS = {
    "",
    "none",
    "null",
    "nil",
    "n/a",
    "na",
    "no_tool",
    "no tool",
    "no_function",
    "no function",
    "no_call",
    "no call",
    "irrelevant",
    "irrelevance",
    "not_applicable",
}

HF_DATASET_CANDIDATES = (
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
    "gorilla-llm/BFCL_v3",
    "gorilla-llm/BFCL_v2",
    "gorilla-llm/BFCL",
)

GITHUB_RAW_BASE = (
    "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/"
    "berkeley-function-call-leaderboard/bfcl_eval/data"
)
GITHUB_BFCL_FILES = (
    "BFCL_v4_simple_python.json",
    "BFCL_v4_simple_java.json",
    "BFCL_v4_simple_javascript.json",
    "BFCL_v4_irrelevance.json",
)


class RecordFormatError(ValueError):
    """Raised when a BFCL-like record cannot be normalized."""


def prepare_bfcl_data(
    limit: int = 150,
    pool_size: int = 30,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load BFCL data when possible, otherwise use a marked synthetic fallback."""

    active_logger = logger or LOGGER
    try:
        records = load_bfcl_records(limit=limit, seed=seed, logger=active_logger)
        cases = normalize_records(records, logger=active_logger)
        tools = build_tool_catalog(cases)
        eval_pools = build_eval_pools(cases, tools, pool_size=pool_size, seed=seed)
        if not eval_pools:
            raise RecordFormatError("No normalized evaluation pools were produced.")
        return tools, eval_pools
    except Exception as exc:
        active_logger.warning("Falling back to synthetic BFCL-like sample: %s", exc)

    records = synthetic_fallback_records()
    cases = normalize_records(records[:limit], logger=active_logger)
    tools = build_tool_catalog(cases)
    eval_pools = build_eval_pools(cases, tools, pool_size=pool_size, seed=seed)
    return tools, eval_pools


def load_bfcl_records(
    limit: int = 150,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Try to load BFCL records from official sources."""

    active_logger = logger or LOGGER

    try:
        records = load_bfcl_records_from_github(limit=limit, seed=seed, logger=active_logger)
        if records:
            return records
    except Exception as exc:
        active_logger.info("Could not load BFCL from GitHub raw files: %s", exc)

    return load_bfcl_records_from_huggingface(limit=limit, logger=active_logger)


def load_bfcl_records_from_github(
    limit: int = 150,
    seed: int = 42,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Load BFCL v4 JSONL files from the official Gorilla GitHub repository."""

    active_logger = logger or LOGGER
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("Python package 'requests' is not installed.") from exc

    if limit < 1:
        return []

    per_file = max(1, limit // len(GITHUB_BFCL_FILES))
    remainder = limit % len(GITHUB_BFCL_FILES)
    records: list[dict[str, Any]] = []

    for file_index, file_name in enumerate(GITHUB_BFCL_FILES):
        target_for_file = per_file + (1 if file_index < remainder else 0)
        data_url = f"{GITHUB_RAW_BASE}/{file_name}"
        answer_url = f"{GITHUB_RAW_BASE}/possible_answer/{file_name}"

        data_rows = _fetch_jsonl_url(requests, data_url)
        answer_rows = _fetch_jsonl_url(requests, answer_url, allow_missing=True)
        answers_by_id = {
            str(row.get("id")): row.get("ground_truth")
            for row in answer_rows
            if isinstance(row, Mapping) and row.get("id") is not None
        }

        rng = random.Random(seed + file_index)
        shuffled_rows = list(data_rows)
        rng.shuffle(shuffled_rows)

        category = file_name.removesuffix(".json").replace("BFCL_v4_", "")
        used = 0
        for row in shuffled_rows:
            if not isinstance(row, Mapping):
                continue
            record = dict(row)
            record_id = str(record.get("id") or "")
            if record_id in answers_by_id:
                record["ground_truth"] = answers_by_id[record_id]
            record["_source"] = f"bfcl_github:{file_name}"
            record["_category"] = category
            records.append(record)
            used += 1
            if used >= target_for_file or len(records) >= limit:
                break

        active_logger.info("Loaded %d records from %s", used, file_name)
        if len(records) >= limit:
            break

    if not records:
        raise RuntimeError("No BFCL records loaded from GitHub raw files.")

    active_logger.info("Loaded %d BFCL records from official GitHub raw files", len(records))
    return records[:limit]


def load_bfcl_records_from_huggingface(
    limit: int = 150,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Try to load BFCL records via HuggingFace datasets."""

    active_logger = logger or LOGGER
    try:
        from datasets import get_dataset_config_names, load_dataset
    except ImportError as exc:
        raise RuntimeError("Python package 'datasets' is not installed.") from exc

    last_error: Exception | None = None

    for dataset_name in HF_DATASET_CANDIDATES:
        configs: list[str | None] = [None]
        try:
            configs.extend(get_dataset_config_names(dataset_name))
        except Exception as exc:
            active_logger.info("Could not list configs for %s: %s", dataset_name, exc)
            last_error = exc

        seen_configs: set[str | None] = set()
        for config in configs:
            if config in seen_configs:
                continue
            seen_configs.add(config)

            try:
                dataset = _load_dataset(load_dataset, dataset_name, config)
                records = _records_from_dataset(dataset, limit=limit)
                if records:
                    source = f"bfcl_hf:{dataset_name}" + (f":{config}" if config else "")
                    for record in records:
                        record.setdefault("_source", source)
                        record.setdefault("_category", config or "unknown")
                    active_logger.info("Loaded %d BFCL records from %s", len(records), source)
                    return records
            except Exception as exc:
                active_logger.info("Could not load %s config=%s: %s", dataset_name, config, exc)
                last_error = exc

    raise RuntimeError(f"Could not load BFCL from HuggingFace. Last error: {last_error}")


def _fetch_jsonl_url(
    requests_module: Any,
    url: str,
    allow_missing: bool = False,
) -> list[dict[str, Any]]:
    response = requests_module.get(url, timeout=30)
    if allow_missing and response.status_code == 404:
        return []
    response.raise_for_status()

    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(response.text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSONL at {url}:{line_number}: {exc}") from exc
        if isinstance(row, dict):
            rows.append(row)
    return rows


def normalize_records(
    records: Iterable[Mapping[str, Any]],
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Normalize raw BFCL-like records and skip individually malformed rows."""

    active_logger = logger or LOGGER
    cases: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, record in enumerate(records):
        try:
            cases.append(normalize_case(record, fallback_id=f"case_{idx:05d}"))
        except RecordFormatError as exc:
            message = f"record {idx}: {exc}"
            errors.append(message)
            if len(errors) <= 5:
                active_logger.warning("Skipping BFCL-like %s", message)

    if not cases:
        hint = (
            "Expected fields like question/query/prompt, function/functions/tools, "
            "and ground_truth/answer/expected_tool."
        )
        detail = "; ".join(errors[:3])
        raise RecordFormatError(f"No records could be normalized. {hint} {detail}")

    return cases


def normalize_case(record: Mapping[str, Any], fallback_id: str) -> dict[str, Any]:
    """Normalize one BFCL-like record to the internal case format."""

    if not isinstance(record, Mapping):
        raise RecordFormatError(f"record is {type(record).__name__}, expected object")

    source = str(record.get("_source") or record.get("source") or "bfcl_hf")
    category = _extract_category(record)
    record_id = str(record.get("id") or record.get("case_id") or record.get("idx") or fallback_id)

    query_raw = _first_present(record, QUERY_FIELDS)
    query = _extract_text(query_raw)
    if not query:
        raise RecordFormatError(f"{record_id}: missing query field {QUERY_FIELDS}")

    tools_raw = _first_present(record, TOOL_FIELDS)
    tools = normalize_tools(tools_raw, source=source, category=category)
    if not tools:
        raise RecordFormatError(f"{record_id}: missing or empty tools field {TOOL_FIELDS}")

    expected_key, expected_raw = _first_present_item(record, EXPECTED_FIELDS)
    if expected_key is None and not _is_none_marker(category):
        raise RecordFormatError(f"{record_id}: missing expected field {EXPECTED_FIELDS}")
    expected_tool, expected_args = extract_expected_tool(expected_raw, category=category)
    expected_tool = _match_tool_name(expected_tool, [tool["name"] for tool in tools])

    if expected_tool != NONE_TOOL and not expected_tool:
        raise RecordFormatError(f"{record_id}: missing expected tool in {EXPECTED_FIELDS}")

    return {
        "id": record_id,
        "query": query,
        "tools": tools,
        "expected_tool": expected_tool,
        "expected_args": expected_args,
        "source": source,
        "category": category,
    }


def normalize_tools(raw_tools: Any, source: str, category: str) -> list[dict[str, Any]]:
    """Normalize a function/tool list from BFCL/OpenAI-like schemas."""

    parsed = _parse_literal(raw_tools)
    if parsed is None:
        return []
    if isinstance(parsed, Mapping):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []

    normalized: list[dict[str, Any]] = []
    for raw_tool in parsed:
        tool = normalize_tool(raw_tool, source=source, category=category)
        if tool:
            normalized.append(tool)
    return normalized


def normalize_tool(raw_tool: Any, source: str, category: str) -> dict[str, Any] | None:
    """Normalize one tool schema to name/description/input_schema/category/source."""

    parsed = _parse_literal(raw_tool)
    if not isinstance(parsed, Mapping):
        return None

    tool_body = parsed.get("function") if isinstance(parsed.get("function"), Mapping) else parsed
    if not isinstance(tool_body, Mapping):
        return None

    name = _first_present(
        tool_body,
        ("name", "function_name", "tool_name", "api_name", "operation_id"),
    )
    if name is None:
        return None

    description = _first_present(tool_body, ("description", "desc", "summary", "doc", "documentation"))
    schema = _first_present(tool_body, ("parameters", "input_schema", "schema", "args", "arguments"))
    schema = _normalize_schema(schema)

    original_name = str(name).strip()
    safe_name = sanitize_tool_name(original_name)

    return {
        "name": safe_name,
        "original_name": original_name,
        "description": str(description or "").strip(),
        "input_schema": schema,
        "category": str(_first_present(tool_body, CATEGORY_FIELDS) or category or "unknown"),
        "source": source,
    }


def extract_expected_tool(raw_expected: Any, category: str = "unknown") -> tuple[str, dict[str, Any]]:
    """Extract the expected tool name and arguments from common answer formats."""

    parsed = _parse_literal(raw_expected)

    if _looks_like_none_case(parsed, category):
        return NONE_TOOL, {}

    if isinstance(parsed, list):
        if not parsed:
            return NONE_TOOL, {}
        return extract_expected_tool(parsed[0], category=category)

    if isinstance(parsed, str):
        stripped = parsed.strip()
        if _is_none_marker(stripped):
            return NONE_TOOL, {}
        call_match = re.match(r"^([A-Za-z_][\w.-]*)\s*\((.*)\)\s*$", stripped, re.DOTALL)
        if call_match:
            return call_match.group(1), _parse_args_string(call_match.group(2))
        return stripped, {}

    if isinstance(parsed, Mapping):
        if _looks_like_none_case(parsed, category):
            return NONE_TOOL, {}

        for key in ("name", "function", "tool", "tool_name", "function_name", "api_name"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                args = _first_present(parsed, ("arguments", "args", "parameters", "inputs", "kwargs"))
                return value.strip(), _normalize_args(args)

        if "tool_call" in parsed or "tool_calls" in parsed:
            return extract_expected_tool(parsed.get("tool_call") or parsed.get("tool_calls"), category=category)

        if len(parsed) == 1:
            only_name, only_args = next(iter(parsed.items()))
            if isinstance(only_name, str) and not _is_none_marker(only_name):
                return only_name.strip(), _normalize_args(only_args)

    raise RecordFormatError("could not extract expected tool from answer/ground_truth")


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "function",
    "get", "in", "into", "is", "it", "of", "on", "or", "returns", "return",
    "that", "the", "this", "to", "tool", "use", "using", "value", "with",
}


def _tool_signature(tool: Mapping[str, Any]) -> str:
    """Deterministic signature over parameter keys and description to detect name collisions."""
    schema = tool.get("input_schema") or tool.get("parameters") or {}
    props = schema.get("properties", {}) if isinstance(schema, Mapping) else {}
    param_keys = sorted(str(k) for k in props.keys()) if isinstance(props, Mapping) else []
    desc = " ".join(str(tool.get("description") or "").strip().lower().split())
    payload = json.dumps({"params": param_keys, "desc": desc}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _content_tokens(text: str) -> set[str]:
    spaced = re.sub(r"[_\-./]+", " ", str(text))
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", spaced)
    tokens = re.findall(r"[A-Za-z0-9А-Яа-яЁё]+", spaced.lower())
    return {tok for tok in tokens if len(tok) > 1 and tok not in _STOPWORDS}


def _tool_tokens(tool: Mapping[str, Any]) -> set[str]:
    parts = [str(tool.get("name") or ""), str(tool.get("description") or "")]
    schema = tool.get("input_schema") or tool.get("parameters") or {}
    if isinstance(schema, Mapping) and isinstance(schema.get("properties"), Mapping):
        parts.extend(str(k) for k in schema["properties"].keys())
    return _content_tokens(" ".join(parts))


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def build_tool_catalog(cases: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Create a de-duplicated tool catalog, disambiguating name collisions with differing schemas.

    When two cases define tools with the same name but different parameter schemas/descriptions,
    the second variant receives a deterministic ``__v2`` (etc.) suffix and the originating case's
    ``tools`` and ``expected_tool`` are updated in-place so schemas are never silently overwritten.
    """
    catalog: dict[str, dict[str, Any]] = {}
    name_sig_to_resolved: dict[tuple[str, str], str] = {}
    name_counts: dict[str, int] = {}

    for case in cases:
        case_tools = case.get("tools", [])
        renamed_in_case: dict[str, str] = {}

        for tool in case_tools:
            raw_name = str(tool.get("name", "")).strip()
            if not raw_name or raw_name == NONE_TOOL:
                continue

            sig = _tool_signature(tool)
            pair = (raw_name, sig)
            if pair in name_sig_to_resolved:
                resolved_name = name_sig_to_resolved[pair]
            else:
                count = name_counts.get(raw_name, 0) + 1
                name_counts[raw_name] = count
                resolved_name = raw_name if count == 1 else f"{raw_name}__v{count}"
                while resolved_name in catalog:
                    count += 1
                    name_counts[raw_name] = count
                    resolved_name = f"{raw_name}__v{count}"

                entry = dict(tool)
                entry["name"] = resolved_name
                catalog[resolved_name] = entry
                name_sig_to_resolved[pair] = resolved_name

            if resolved_name != raw_name:
                if isinstance(tool, dict):
                    tool["name"] = resolved_name
                renamed_in_case[raw_name] = resolved_name

        if isinstance(case, dict) and renamed_in_case:
            expected = str(case.get("expected_tool") or "")
            if expected in renamed_in_case:
                case["expected_tool"] = renamed_in_case[expected]

    return list(catalog.values())


def build_eval_pools(
    cases: Iterable[Mapping[str, Any]],
    tools: list[Mapping[str, Any]],
    pool_size: int = 30,
    seed: int = 42,
    clone_jaccard_threshold: float = 0.65,
    irrelevance_overlap_threshold: float = 0.35,
    deduplicate_queries: bool = True,
) -> list[dict[str, Any]]:
    """Generate clean candidate pools of fixed size for each normalized case.

    Guards against three dataset-construction pitfalls:
    1. Exact duplicate queries across cases.
    2. Semantic/functional clone tools colliding with the expected tool in the same pool.
    3. Relevant tools accidentally sampled into ``irrelevance`` (no-tool) pools.
    """
    if pool_size < 1:
        raise ValueError("pool_size must be positive")

    tool_by_name: dict[str, Mapping[str, Any]] = {}
    for tool in tools:
        name = str(tool.get("name", "")).strip()
        if name and name not in tool_by_name:
            tool_by_name[name] = tool

    all_names = list(tool_by_name.keys())
    if len(all_names) < pool_size:
        raise ValueError(
            f"Need at least {pool_size} unique tools to build pools, got {len(all_names)}."
        )

    tool_token_map = {name: _tool_tokens(tool) for name, tool in tool_by_name.items()}
    rng = random.Random(seed)
    seen_queries: set[str] = set()
    pools: list[dict[str, Any]] = []

    for case in cases:
        query_text = str(case.get("query") or "")
        normalized_query = re.sub(r"\s+", " ", query_text.strip().lower())
        if deduplicate_queries and normalized_query in seen_queries:
            LOGGER.info("Skipping duplicate query in %s", case.get("id"))
            continue
        seen_queries.add(normalized_query)

        expected_tool = str(case["expected_tool"])
        if expected_tool == NONE_TOOL:
            query_tokens = _content_tokens(query_text)
            # Keep original BFCL irrelevant tool(s) first, then fill with low-overlap distractors.
            original_names = [
                str(t.get("name", "")).strip()
                for t in case.get("tools", [])
                if isinstance(t, Mapping) and str(t.get("name", "")).strip() in tool_by_name
            ]
            seed_tools = list(dict.fromkeys(original_names))[:pool_size]
            remaining_needed = pool_size - len(seed_tools)
            seed_set = set(seed_tools)

            safe_distractors: list[str] = []
            fallback_distractors: list[str] = []
            for name in all_names:
                if name in seed_set:
                    continue
                t_tokens = tool_token_map[name]
                overlap = (
                    len(query_tokens & t_tokens) / len(query_tokens)
                    if query_tokens
                    else 0.0
                )
                if overlap < irrelevance_overlap_threshold:
                    safe_distractors.append(name)
                else:
                    fallback_distractors.append(name)

            if len(safe_distractors) >= remaining_needed:
                sampled = rng.sample(safe_distractors, remaining_needed)
            else:
                extra = rng.sample(fallback_distractors, remaining_needed - len(safe_distractors))
                sampled = safe_distractors + extra

            candidate_tools = seed_tools + sampled
            rng.shuffle(candidate_tools)
        else:
            expected_tool = _match_tool_name(expected_tool, all_names)
            if expected_tool not in tool_by_name:
                LOGGER.warning("Skipping %s: expected tool %s is not in catalog", case["id"], expected_tool)
                continue

            expected_tokens = tool_token_map[expected_tool]
            non_clone_distractors: list[str] = []
            clone_distractors: list[str] = []
            for name in all_names:
                if name == expected_tool:
                    continue
                if _jaccard(expected_tokens, tool_token_map[name]) >= clone_jaccard_threshold:
                    clone_distractors.append(name)
                else:
                    non_clone_distractors.append(name)

            needed = pool_size - 1
            if len(non_clone_distractors) >= needed:
                candidate_tools = rng.sample(non_clone_distractors, needed)
            else:
                extra = rng.sample(clone_distractors, needed - len(non_clone_distractors))
                candidate_tools = non_clone_distractors + extra
            candidate_tools.insert(rng.randrange(pool_size), expected_tool)

        if len(candidate_tools) != pool_size or len(candidate_tools) != len(set(candidate_tools)):
            raise AssertionError(f"bad candidate pool for {case['id']}")
        if expected_tool != NONE_TOOL and expected_tool not in candidate_tools:
            raise AssertionError(f"expected tool missing from candidate pool for {case['id']}")

        pools.append(
            {
                "id": case["id"],
                "query": query_text,
                "candidate_tools": candidate_tools,
                "expected_tool": expected_tool,
                "expected_args": case.get("expected_args", {}),
                "source": case.get("source", "unknown"),
                "category": case.get("category", "unknown"),
            }
        )

    return pools


def synthetic_fallback_records() -> list[dict[str, Any]]:
    """Return 15 BFCL-like rows backed by a 35-tool synthetic catalog."""

    tools = _synthetic_tools()
    cases = [
        {
            "id": "synthetic_001",
            "question": "What is the weather in Boston right now?",
            "function": tools,
            "ground_truth": {"name": "weather_current", "arguments": {"city": "Boston"}},
            "category": "weather",
        },
        {
            "id": "synthetic_002",
            "query": "Find flights from SFO to JFK on July 10.",
            "tools": tools,
            "answer": {"tool_name": "flight_search", "args": {"from_airport": "SFO", "to_airport": "JFK", "date": "July 10"}},
            "category": "travel",
        },
        {
            "id": "synthetic_003",
            "prompt": "Convert 120 US dollars to euros.",
            "functions": tools,
            "expected_tool": "currency_convert",
            "category": "finance",
        },
        {
            "id": "synthetic_004",
            "question": "Schedule a dentist appointment for next Tuesday at 9 AM.",
            "function": tools,
            "ground_truth": {"function": "calendar_create_event", "arguments": {"title": "Dentist appointment", "time": "next Tuesday 9 AM"}},
            "category": "calendar",
        },
        {
            "id": "synthetic_005",
            "query": "Track package 1Z999AA10123456784.",
            "tools": tools,
            "answer": "package_track(tracking_number='1Z999AA10123456784')",
            "category": "logistics",
        },
        {
            "id": "synthetic_006",
            "question": "Explain why the sky looks blue in simple words.",
            "function": tools,
            "ground_truth": "none",
            "category": "irrelevance",
        },
        {
            "id": "synthetic_007",
            "question": "Translate 'good morning' into Spanish.",
            "function": tools,
            "ground_truth": {"name": "translate_text", "arguments": {"text": "good morning", "target_language": "Spanish"}},
            "category": "language",
        },
        {
            "id": "synthetic_008",
            "query": "Create a refund ticket for order A-1024.",
            "tools": tools,
            "answer": {"name": "refund_order", "arguments": {"order_id": "A-1024"}},
            "category": "support",
        },
        {
            "id": "synthetic_009",
            "prompt": "What is 18 percent of 2450?",
            "functions": tools,
            "ground_truth": {"calculator": {"expression": "2450 * 0.18"}},
            "category": "math",
        },
        {
            "id": "synthetic_010",
            "question": "Search my email for messages from Alice about invoices.",
            "function": tools,
            "ground_truth": {"name": "email_search", "arguments": {"sender": "Alice", "query": "invoices"}},
            "category": "email",
        },
        {
            "id": "synthetic_011",
            "query": "Remind me to submit the report tomorrow at 4 PM.",
            "tools": tools,
            "answer": {"tool": "reminder_create", "args": {"text": "submit the report", "time": "tomorrow 4 PM"}},
            "category": "productivity",
        },
        {
            "id": "synthetic_012",
            "question": "Who wrote Pride and Prejudice?",
            "function": tools,
            "ground_truth": [],
            "category": "irrelevance",
        },
        {
            "id": "synthetic_013",
            "query": "Find a route from 5th Avenue to Central Park by walking.",
            "tools": tools,
            "answer": {"name": "map_route", "arguments": {"origin": "5th Avenue", "destination": "Central Park", "mode": "walking"}},
            "category": "maps",
        },
        {
            "id": "synthetic_014",
            "prompt": "Look up the current price for AAPL.",
            "functions": tools,
            "ground_truth": {"name": "stock_quote", "arguments": {"symbol": "AAPL"}},
            "category": "finance",
        },
        {
            "id": "synthetic_015",
            "question": "Add milk and eggs to my todo list.",
            "function": tools,
            "ground_truth": {"name": "todo_add", "arguments": {"items": ["milk", "eggs"]}},
            "category": "productivity",
        },
    ]

    for case in cases:
        case["source"] = "synthetic_fallback"
        case["_source"] = "synthetic_fallback"
    return cases


def _records_from_dataset(dataset: Any, limit: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    if isinstance(dataset, Mapping):
        iterables = dataset.values()
    else:
        iterables = [dataset]

    for split_data in iterables:
        for row in split_data:
            if isinstance(row, Mapping):
                records.append(dict(row))
            if len(records) >= limit:
                return records
    return records


def _load_dataset(load_dataset: Any, dataset_name: str, config: str | None) -> Any:
    args = (dataset_name, config) if config else (dataset_name,)
    try:
        return load_dataset(*args, streaming=True)
    except Exception:
        return load_dataset(*args)


def _extract_category(record: Mapping[str, Any]) -> str:
    category = _first_present(record, CATEGORY_FIELDS) or record.get("_category")
    if category:
        return str(category)
    return "unknown"


def _first_present(mapping: Mapping[str, Any], fields: Iterable[str]) -> Any:
    _, value = _first_present_item(mapping, fields)
    return value


def _first_present_item(mapping: Mapping[str, Any], fields: Iterable[str]) -> tuple[str | None, Any]:
    lower_to_key = {str(key).lower(): key for key in mapping.keys()}
    for field in fields:
        key = lower_to_key.get(field.lower())
        if key is not None and mapping[key] is not None:
            return str(key), mapping[key]
    return None, None


def _parse_literal(value: Any) -> Any:
    if not isinstance(value, str):
        return value

    stripped = value.strip()
    if not stripped:
        return stripped

    if stripped[0] not in "{[\"'":
        return value

    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            return value


def _extract_text(value: Any) -> str:
    parsed = _parse_literal(value)
    if parsed is None:
        return ""
    if isinstance(parsed, str):
        return parsed.strip()
    if isinstance(parsed, Mapping):
        for field in ("content", "text", "query", "question", "prompt"):
            text = parsed.get(field)
            if text:
                return _extract_text(text)
        return ""
    if isinstance(parsed, list):
        parts = [_extract_text(item) for item in parsed]
        return "\n".join(part for part in parts if part).strip()
    return str(parsed).strip()


def _normalize_schema(schema: Any) -> dict[str, Any]:
    parsed = _parse_literal(schema)
    if parsed is None:
        return {"type": "object", "properties": {}}
    if isinstance(parsed, Mapping):
        return dict(parsed)
    if isinstance(parsed, list):
        properties = {}
        required = []
        for item in parsed:
            if not isinstance(item, Mapping):
                continue
            name = item.get("name") or item.get("parameter") or item.get("field")
            if not name:
                continue
            properties[str(name)] = {
                "type": str(item.get("type") or "string"),
                "description": str(item.get("description") or ""),
            }
            if item.get("required"):
                required.append(str(name))
        return {"type": "object", "properties": properties, "required": required}
    return {"type": "object", "properties": {}}


def _normalize_args(args: Any) -> dict[str, Any]:
    parsed = _parse_literal(args)
    if isinstance(parsed, Mapping):
        return dict(parsed)
    return {}


def _parse_args_string(args_string: str) -> dict[str, Any]:
    stripped = args_string.strip()
    if not stripped:
        return {}

    parsed = _parse_literal("{" + stripped + "}")
    if isinstance(parsed, Mapping):
        return dict(parsed)

    result: dict[str, Any] = {}
    for match in re.finditer(r"([A-Za-z_]\w*)\s*=\s*('([^']*)'|\"([^\"]*)\"|([^,]+))", stripped):
        key = match.group(1)
        value = match.group(3) or match.group(4) or match.group(5)
        result[key] = value.strip()
    return result


def _looks_like_none_case(value: Any, category: str) -> bool:
    if _is_none_marker(category):
        return True
    if value is None:
        return True
    if isinstance(value, str):
        return _is_none_marker(value)
    if isinstance(value, list):
        return not value
    if isinstance(value, Mapping):
        marker = _first_present(value, ("name", "function", "tool", "tool_name", "function_name"))
        return marker is not None and _is_none_marker(str(marker))
    return False


def _is_none_marker(value: str) -> bool:
    normalized = value.strip().lower()
    return (
        normalized in NONE_MARKERS
        or "irrelevance" in normalized
        or "irrelevant" in normalized
        or "no_tool" in normalized
        or "no tool" in normalized
        or "no_function" in normalized
        or "no function" in normalized
    )


def _match_tool_name(expected_tool: str, tool_names: list[str]) -> str:
    if not expected_tool:
        return ""
    if _is_none_marker(expected_tool):
        return NONE_TOOL
    if expected_tool in tool_names:
        return expected_tool

    expected_lower = expected_tool.lower()
    for name in tool_names:
        if name.lower() == expected_lower:
            return name
    expected_safe = sanitize_tool_name(expected_tool).lower()
    for name in tool_names:
        if sanitize_tool_name(name).lower() == expected_safe:
            return name
    return expected_tool


def sanitize_tool_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(name).strip())
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe or "unnamed_tool"


def _synthetic_tools() -> list[dict[str, Any]]:
    raw_tools = [
        ("weather_current", "Get current weather for a city.", {"city": "string"}),
        ("weather_forecast", "Get a weather forecast for a city and date.", {"city": "string", "date": "string"}),
        ("flight_search", "Search flights between airports on a date.", {"from_airport": "string", "to_airport": "string", "date": "string"}),
        ("hotel_search", "Search hotels in a city for travel dates.", {"city": "string", "check_in": "string", "check_out": "string"}),
        ("restaurant_reservation", "Reserve a restaurant table.", {"restaurant": "string", "time": "string", "party_size": "integer"}),
        ("calendar_create_event", "Create a calendar event.", {"title": "string", "time": "string"}),
        ("calendar_find_free_time", "Find free calendar slots.", {"date": "string", "duration_minutes": "integer"}),
        ("email_send", "Send an email message.", {"to": "string", "subject": "string", "body": "string"}),
        ("email_search", "Search email messages.", {"query": "string", "sender": "string"}),
        ("calculator", "Evaluate a mathematical expression.", {"expression": "string"}),
        ("unit_converter", "Convert values between units.", {"value": "number", "from_unit": "string", "to_unit": "string"}),
        ("currency_convert", "Convert money between currencies.", {"amount": "number", "from_currency": "string", "to_currency": "string"}),
        ("stock_quote", "Get the current stock quote for a symbol.", {"symbol": "string"}),
        ("package_track", "Track a package by tracking number.", {"tracking_number": "string"}),
        ("map_route", "Find a route between two places.", {"origin": "string", "destination": "string", "mode": "string"}),
        ("geocode_address", "Convert an address into coordinates.", {"address": "string"}),
        ("web_search", "Search the web for general information.", {"query": "string"}),
        ("news_search", "Search recent news articles.", {"query": "string"}),
        ("translate_text", "Translate text into another language.", {"text": "string", "target_language": "string"}),
        ("summarize_text", "Summarize long text.", {"text": "string"}),
        ("grammar_check", "Check text for grammar issues.", {"text": "string"}),
        ("file_search", "Search local files by query.", {"query": "string"}),
        ("database_query", "Run a read-only database query.", {"sql": "string"}),
        ("create_ticket", "Create a support ticket.", {"title": "string", "description": "string"}),
        ("refund_order", "Start a refund workflow for an order.", {"order_id": "string"}),
        ("product_search", "Search products in a catalog.", {"query": "string"}),
        ("inventory_check", "Check inventory for a product.", {"sku": "string"}),
        ("crm_lookup", "Look up a customer in CRM.", {"customer": "string"}),
        ("invoice_create", "Create an invoice.", {"customer": "string", "amount": "number"}),
        ("reminder_create", "Create a reminder.", {"text": "string", "time": "string"}),
        ("timer_set", "Set a timer.", {"duration": "string"}),
        ("music_play", "Play music by artist or title.", {"query": "string"}),
        ("recipe_search", "Search recipes by ingredients.", {"ingredients": "array"}),
        ("todo_add", "Add items to a todo list.", {"items": "array"}),
        ("contact_lookup", "Find contact details.", {"name": "string"}),
    ]

    tools = []
    for name, description, schema in raw_tools:
        tools.append(
            {
                "name": name,
                "description": description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        key: {"type": value, "description": ""}
                        for key, value in schema.items()
                    },
                },
            }
        )
    return tools
