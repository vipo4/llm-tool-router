"""Prepare BFCL-derived tool catalog and candidate-pool eval data."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.bfcl_adapter import prepare_bfcl_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=150, help="Maximum number of BFCL-like cases.")
    parser.add_argument("--pool-size", type=int, default=30, help="Candidate tools per eval case.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for distractor sampling.")
    parser.add_argument("--out-tools", default="data/tools_catalog.json", help="Output JSON tool catalog path.")
    parser.add_argument("--out-eval", default="data/eval_pools.jsonl", help="Output JSONL eval pool path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    tools, eval_pools = prepare_bfcl_data(
        limit=args.limit,
        pool_size=args.pool_size,
        seed=args.seed,
        logger=logging.getLogger("bfcl_prepare"),
    )

    out_tools = Path(args.out_tools)
    out_eval = Path(args.out_eval)
    out_tools.parent.mkdir(parents=True, exist_ok=True)
    out_eval.parent.mkdir(parents=True, exist_ok=True)

    with out_tools.open("w", encoding="utf-8") as file:
        json.dump(tools, file, ensure_ascii=False, indent=2)
        file.write("\n")

    with out_eval.open("w", encoding="utf-8") as file:
        for row in eval_pools:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    sources = sorted({row["source"] for row in eval_pools})
    print(
        f"Wrote {len(tools)} tools to {out_tools} and "
        f"{len(eval_pools)} eval rows to {out_eval}. Sources: {', '.join(sources)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
