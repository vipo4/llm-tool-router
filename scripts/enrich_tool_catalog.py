from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import ModelConfig, _chat_completion
from src.routers import tool_to_text


LOGGER = logging.getLogger(__name__)


def _enrich_one_tool(
    tool: dict[str, Any],
    config: ModelConfig,
    timeout: float = 30.0,
) -> tuple[str, dict[str, Any]]:
    """Offline Doc2Query + EasyTool enrichment using ONLY the tool schema (no eval data!)."""
    tool_card = tool_to_text(tool)
    sys_prompt = (
        "You enrich API tool descriptions for retrieval indexing (Doc2Query + EasyTool). "
        "Given ONLY the tool specification below, return a strict JSON object with keys:\n"
        "- 'when_to_use': 1 concise sentence in English describing when to call this tool and its scope.\n"
        "- 'examples_en': list of 3 diverse natural user requests in English (do NOT include the exact function name).\n"
        "- 'examples_ru': list of 3 diverse natural user requests in Russian (do NOT include the English function name).\n"
        "Return ONLY valid JSON, no markdown fences or extra text."
    )
    raw = _chat_completion(
        config=config,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": tool_card},
        ],
        tools=None,
        tool_choice=None,
        timeout=timeout,
        temperature=0.2,
    )
    content = str(raw["choices"][0]["message"].get("content") or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    parsed = json.loads(match.group(0) if match else content)

    when_to_use = str(parsed.get("when_to_use") or "").strip()
    en_ex = [str(x).strip() for x in (parsed.get("examples_en") or []) if str(x).strip()][:3]
    ru_ex = [str(x).strip() for x in (parsed.get("examples_ru") or []) if str(x).strip()][:3]
    if not en_ex and not ru_ex:
        raise ValueError(f"Empty enrichment for {tool['name']}")

    return str(tool["name"]), {
        "when_to_use": when_to_use,
        "examples_en": en_ex,
        "examples_ru": ru_ex,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline Doc2Query + EasyTool catalog enrichment (strictly catalog-only).")
    parser.add_argument("--catalog", default="data/benchmark_v2/tools_catalog.json")
    parser.add_argument("--out-en", default="data/benchmark_v2/tools_catalog_enriched_en.json")
    parser.add_argument("--out-bilingual", default="data/benchmark_v2/tools_catalog_enriched_bilingual.json")
    parser.add_argument("--cache", default="data/benchmark_v2/enrichment_cache.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    catalog_path = PROJECT_ROOT / args.catalog
    cache_path = PROJECT_ROOT / args.cache
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))

    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))

    pending = [t for t in catalog if str(t["name"]) not in cached]
    LOGGER.info("Catalog enrichment: %d total, %d cached, %d pending", len(catalog), len(cached), len(pending))

    if pending:
        cfg = ModelConfig.from_env()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_enrich_one_tool, t, cfg): t["name"] for t in pending}
            for fut in concurrent.futures.as_completed(futures):
                tname = futures[fut]
                try:
                    name, info = fut.result()
                    cached[name] = info
                except Exception as exc:
                    LOGGER.warning("Enrichment failed for %s: %s", tname, exc)

        cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")

    enriched_en: list[dict[str, Any]] = []
    enriched_bi: list[dict[str, Any]] = []
    for tool in catalog:
        info = cached.get(str(tool["name"]), {})
        when = info.get("when_to_use") or ""
        desc = str(tool.get("description") or "").strip()
        merged_desc = f"{desc} {when}".strip() if when and when.lower() not in desc.lower() else desc

        t_en = dict(tool)
        t_en["description"] = merged_desc
        t_en["examples"] = list(info.get("examples_en") or [])
        enriched_en.append(t_en)

        t_bi = dict(tool)
        t_bi["description"] = merged_desc
        t_bi["examples"] = list(info.get("examples_en") or []) + list(info.get("examples_ru") or [])
        enriched_bi.append(t_bi)

    (PROJECT_ROOT / args.out_en).write_text(json.dumps(enriched_en, ensure_ascii=False, indent=2), encoding="utf-8")
    (PROJECT_ROOT / args.out_bilingual).write_text(json.dumps(enriched_bi, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Enriched {len(cached)}/{len(catalog)} tools -> {args.out_en}, {args.out_bilingual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
