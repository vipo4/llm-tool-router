from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

_CLIENT_CACHE: dict[tuple[str, str, float], Any] = {}

_SCHEMA_TYPE_MAP = {
    "dict": "object",
    "object": "object",
    "hashmap": "object",
    "map": "object",
    "string": "string",
    "str": "string",
    "integer": "integer",
    "int": "integer",
    "long": "integer",
    "number": "number",
    "float": "number",
    "double": "number",
    "boolean": "boolean",
    "bool": "boolean",
    "array": "array",
    "arraylist": "array",
    "list": "array",
    "tuple": "array",
}


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    path = env_path or (PROJECT_ROOT / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ModelConfig:
    api_base_url: str = "http://localhost:8000/v1"
    api_key: str = "not-needed"
    model_name: str = "Qwen/Qwen3.6-35B-A3B-FP8"
    disable_thinking: bool = True

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> ModelConfig:
        load_dotenv(env_path)
        return cls(
            api_base_url=os.environ.get("LLM_BASE_URL", cls.api_base_url).strip().rstrip("/"),
            api_key=os.environ.get("LLM_API_KEY", cls.api_key).strip(),
            model_name=os.environ.get("LLM_MODEL", cls.model_name).strip(),
            disable_thinking=_env_bool("LLM_DISABLE_THINKING", cls.disable_thinking),
        )


def default_config() -> ModelConfig:
    return ModelConfig.from_env()


def tool_to_openai_schema(tool: dict[str, Any]) -> dict[str, Any]:
    """Convert a local tool object into a valid OpenAI function tool schema."""
    if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
        function = dict(tool["function"])
        function.setdefault("description", "")
        function["parameters"] = _ensure_json_schema(function.get("parameters", {}))
        return {"type": "function", "function": function}

    name = tool.get("name") or tool.get("tool_name")
    if not name:
        raise ValueError(f"Tool has no name: {tool!r}")

    parameters = (
        tool.get("parameters")
        or tool.get("input_schema")
        or tool.get("schema")
        or tool.get("args_schema")
        or {}
    )
    return {
        "type": "function",
        "function": {
            "name": str(name),
            "description": str(tool.get("description") or ""),
            "parameters": _ensure_json_schema(parameters),
        },
    }


def call_model_for_tool(
    query: str,
    tools: list[dict[str, Any]],
    timeout: float,
    temperature: float = 0,
    config: ModelConfig | None = None,
    max_retries: int = 2,
    retry_backoff: float = 1.0,
) -> dict[str, Any]:
    """Ask the configured LLM to select a tool and return a normalized result dict."""
    config = config or default_config()
    started = time.perf_counter()

    if not tools:
        return {
            "selected_tool": None,
            "args": {},
            "raw": {"note": "No tools were provided to the model."},
            "latency_ms": 0,
            "mode": "no_tools",
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }

    try:
        openai_tools = [tool_to_openai_schema(tool) for tool in tools]
    except Exception as exc:
        return _error_result(started, exc, mode="schema_error")

    native_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            raw = _chat_completion(
                config=config,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a tool selector. Use exactly one tool only when "
                            "the user request requires it. Otherwise answer without a tool."
                        ),
                    },
                    {"role": "user", "content": query},
                ],
                tools=openai_tools,
                tool_choice="auto",
                timeout=timeout,
                temperature=temperature,
            )
            selected_tool, args = _parse_native_tool_call(raw)
            prompt_tokens, completion_tokens = _extract_usage_tokens(raw)
            return {
                "selected_tool": selected_tool,
                "args": args,
                "raw": raw,
                "latency_ms": _elapsed_ms(started),
                "mode": "native_tools",
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            }
        except Exception as exc:
            native_exc = exc
            if attempt < max_retries and _is_transient_error(exc):
                time.sleep(retry_backoff * (2**attempt))
                continue
            break

    try:
        raw = _json_selector_call(
            config=config,
            query=query,
            tools=openai_tools,
            timeout=timeout,
            temperature=temperature,
        )
        selected_tool, args = _parse_json_selector(raw)
        prompt_tokens, completion_tokens = _extract_usage_tokens(raw)
        return {
            "selected_tool": selected_tool,
            "args": args,
            "raw": {
                "native_error": str(native_exc),
                "fallback_response": raw,
            },
            "latency_ms": _elapsed_ms(started),
            "mode": "json_fallback",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
    except Exception as fallback_exc:
        return {
            "selected_tool": None,
            "args": {},
            "raw": {
                "native_error": str(native_exc),
                "fallback_error": str(fallback_exc),
            },
            "latency_ms": _elapsed_ms(started),
            "mode": "error",
            "prompt_tokens": None,
            "completion_tokens": None,
        }


def _normalize_schema_node(node: Any) -> dict[str, Any]:
    """Recursively normalize BFCL/Python/Java/JS types into valid JSON Schema."""
    if not isinstance(node, dict):
        return _field_to_schema(node)

    normalized: dict[str, Any] = {}
    for key, value in node.items():
        if key == "type":
            if isinstance(value, str):
                mapped = _SCHEMA_TYPE_MAP.get(value.strip().lower())
                if mapped is not None:
                    normalized["type"] = mapped
                # Omit invalid types like "any" so JSON Schema allows any value.
            elif isinstance(value, list):
                mapped_list = [
                    _SCHEMA_TYPE_MAP[item.strip().lower()]
                    for item in value
                    if isinstance(item, str) and item.strip().lower() in _SCHEMA_TYPE_MAP
                ]
                if mapped_list:
                    normalized["type"] = mapped_list[0] if len(mapped_list) == 1 else mapped_list
        elif key == "properties" and isinstance(value, dict):
            normalized["properties"] = {
                str(prop_name): _normalize_schema_node(prop_schema)
                for prop_name, prop_schema in value.items()
            }
        elif key == "items":
            if isinstance(value, dict):
                normalized["items"] = _normalize_schema_node(value)
            elif isinstance(value, list):
                normalized["items"] = [_normalize_schema_node(item) for item in value]
            else:
                normalized["items"] = _field_to_schema(value)
        elif key == "required" and isinstance(value, list):
            normalized["required"] = [str(item) for item in value]
        else:
            normalized[key] = value

    if "properties" in normalized and "type" not in normalized:
        normalized["type"] = "object"
    if normalized.get("type") == "object" and "properties" not in normalized:
        normalized["properties"] = {}
    if normalized.get("type") == "array" and "items" not in normalized:
        normalized["items"] = {}

    return normalized


def _ensure_json_schema(schema: Any) -> dict[str, Any]:
    if not schema or not isinstance(schema, dict):
        return {"type": "object", "properties": {}}

    raw_type = str(schema.get("type") or "").strip().lower()
    if raw_type in {"object", "dict", "hashmap", "map"} or "properties" in schema:
        normalized = _normalize_schema_node(schema)
        normalized["type"] = "object"
        normalized.setdefault("properties", {})
        return normalized

    properties: dict[str, Any] = {}
    required: list[str] = []
    for key, value in schema.items():
        if key == "required" and isinstance(value, list):
            required = [str(item) for item in value]
            continue
        properties[str(key)] = _normalize_schema_node(value)

    result: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        result["required"] = required
    return result


def _field_to_schema(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return _normalize_schema_node(value)

    if isinstance(value, str):
        mapped = _SCHEMA_TYPE_MAP.get(value.strip().lower())
        if mapped is not None:
            return {"type": mapped}
        return {"type": "string", "description": value}

    return {"type": "string"}


def _get_openai_client(config: ModelConfig, timeout: float) -> Any | None:
    try:
        from openai import OpenAI
    except ImportError:
        return None

    cache_key = (config.api_base_url, config.api_key, float(timeout))
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        client = OpenAI(
            api_key=config.api_key,
            base_url=config.api_base_url,
            timeout=timeout,
            max_retries=0,
        )
        _CLIENT_CACHE[cache_key] = client
    return client


def _chat_completion(
    config: ModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: str | None,
    timeout: float,
    temperature: float,
) -> dict[str, Any]:
    client = _get_openai_client(config, timeout)
    if client is None:
        return _chat_completion_raw(
            config=config,
            messages=messages,
            tools=tools,
            tool_choice=tool_choice,
            timeout=timeout,
            temperature=temperature,
        )

    kwargs: dict[str, Any] = {
        "model": config.model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if tools is not None:
        kwargs["tools"] = tools
    if tool_choice is not None:
        kwargs["tool_choice"] = tool_choice
    if config.disable_thinking:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    response = client.chat.completions.create(**kwargs)
    if hasattr(response, "model_dump"):
        return response.model_dump()
    if hasattr(response, "to_dict"):
        return response.to_dict()
    return json.loads(response.model_dump_json())


def _chat_completion_raw(
    config: ModelConfig,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tool_choice: str | None,
    timeout: float,
    temperature: float,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": config.model_name,
        "messages": messages,
        "temperature": temperature,
    }
    if tools is not None:
        payload["tools"] = tools
    if tool_choice is not None:
        payload["tool_choice"] = tool_choice
    if config.disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=f"{config.api_base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {error_body}") from exc

    return json.loads(response_body)


def _json_selector_call(
    config: ModelConfig,
    query: str,
    tools: list[dict[str, Any]],
    timeout: float,
    temperature: float,
) -> dict[str, Any]:
    compact_tools = [
        {
            "name": tool["function"]["name"],
            "description": tool["function"].get("description", ""),
            "parameters": tool["function"].get("parameters", {}),
        }
        for tool in tools
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "Select the best tool for the user query from the provided list. "
                "Return only valid JSON with keys selected_tool and arguments. "
                "Use null for selected_tool when no tool should be called."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"query": query, "tools": compact_tools},
                ensure_ascii=False,
            ),
        },
    ]
    return _chat_completion(
        config=config,
        messages=messages,
        tools=None,
        tool_choice=None,
        timeout=timeout,
        temperature=temperature,
    )


def _parse_native_tool_call(raw: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    message = _first_message(raw)
    tool_calls = message.get("tool_calls") or []
    if not tool_calls:
        return None, {}

    function = tool_calls[0].get("function") or {}
    selected_tool = function.get("name")
    args = _loads_object(function.get("arguments") or "{}")
    return selected_tool, args


def _parse_json_selector(raw: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    message = _first_message(raw)
    content = message.get("content") or ""
    payload = _extract_json_object(content)
    selected_tool = (
        payload.get("selected_tool")
        or payload.get("tool")
        or payload.get("name")
        or payload.get("function")
    )
    if _is_none_tool(selected_tool):
        selected_tool = None

    args = payload.get("arguments", payload.get("args", {}))
    if not isinstance(args, dict):
        args = {}
    return selected_tool, args


def _extract_usage_tokens(raw: dict[str, Any]) -> tuple[int | None, int | None]:
    if not isinstance(raw, dict):
        return None, None
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        return None, None
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    return (
        int(prompt) if isinstance(prompt, (int, float)) else None,
        int(completion) if isinstance(completion, (int, float)) else None,
    )


def _is_transient_error(exc: Exception) -> bool:
    text = str(exc).lower()
    markers = ("timeout", "timed out", "connection", "502", "503", "504", "429", "reset by peer")
    return any(marker in text for marker in markers)


def _first_message(raw: dict[str, Any]) -> dict[str, Any]:
    choices = raw.get("choices") or []
    if not choices:
        raise ValueError("Model response has no choices.")
    message = choices[0].get("message")
    if not isinstance(message, dict):
        raise ValueError("Model response choice has no message.")
    return message


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)

    try:
        return _loads_object(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
        if not match:
            raise
        return _loads_object(match.group(0))


def _loads_object(value: str) -> dict[str, Any]:
    loaded = json.loads(value)
    if not isinstance(loaded, dict):
        raise ValueError("Expected a JSON object.")
    return loaded


def _is_none_tool(value: Any) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in {"", "none", "null", "no_tool", "no-tool"}


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _error_result(started: float, exc: Exception, mode: str) -> dict[str, Any]:
    return {
        "selected_tool": None,
        "args": {},
        "raw": {"error": str(exc)},
        "latency_ms": _elapsed_ms(started),
        "mode": mode,
        "prompt_tokens": None,
        "completion_tokens": None,
    }
