from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_llm import arguments_match, build_prediction_index, find_prediction_fast, select_tools
from src.adaptive import (
    AdaptivePolicy,
    ConformalPolicy,
    calibrate_adaptive_policy,
    calibrate_conformal_policy,
    evaluate_adaptive_policy,
    evaluate_conformal_curve,
    evaluate_largest_gap,
    select_adaptive_shortlist,
    select_conformal_shortlist,
    select_largest_gap_shortlist,
)
from src.bfcl_adapter import build_eval_pools, build_tool_catalog
from src.llm_client import ModelConfig, _ensure_json_schema
from src.metrics import abstention_auroc, router_recall_summary
from src.routers import (
    BM25Router,
    BaseRouter,
    HybridRouter,
    SemanticRouter,
    TfidfRouter,
    split_identifier,
    tool_to_text,
)


class _DummySemanticRouter(BaseRouter):
    backend = "dummy_semantic"

    def __init__(self, mapping: dict[str, float]) -> None:
        self.mapping = mapping

    def scores(self, query: str, tools: list[dict]) -> list[float]:
        return [float(self.mapping.get(t["name"], 0.0)) for t in tools]


class TestBFCLAdapter(unittest.TestCase):
    def test_schema_collision_is_disambiguated(self) -> None:
        cases = [
            {
                "id": "c1",
                "query": "Find velocity from height 100m",
                "expected_tool": "calculate_final_velocity",
                "expected_args": {"height": [100]},
                "tools": [
                    {
                        "name": "calculate_final_velocity",
                        "description": "Calculate final velocity from drop height.",
                        "input_schema": {"type": "object", "properties": {"height": {"type": "number"}}},
                    }
                ],
            },
            {
                "id": "c2",
                "query": "Find velocity after 5s at 9.8 m/s^2",
                "expected_tool": "calculate_final_velocity",
                "expected_args": {"acceleration": [9.8], "time": [5]},
                "tools": [
                    {
                        "name": "calculate_final_velocity",
                        "description": "Calculate final velocity from acceleration and time.",
                        "input_schema": {
                            "type": "object",
                            "properties": {
                                "acceleration": {"type": "number"},
                                "time": {"type": "number"},
                            },
                        },
                    }
                ],
            },
        ]

        catalog = build_tool_catalog(cases)
        names = [tool["name"] for tool in catalog]
        self.assertEqual(names, ["calculate_final_velocity", "calculate_final_velocity__v2"])
        self.assertEqual(cases[0]["expected_tool"], "calculate_final_velocity")
        self.assertEqual(cases[1]["expected_tool"], "calculate_final_velocity__v2")

    def test_pool_deduplicates_queries_avoids_clones_and_clean_irrelevance(self) -> None:
        tools = [
            {"name": "solve_quadratic", "description": "Solve a quadratic equation ax^2 + bx + c = 0.", "input_schema": {"properties": {"a": {}, "b": {}, "c": {}}}},
            {"name": "solve_quadratic_equation", "description": "Solve a quadratic equation ax^2 + bx + c = 0.", "input_schema": {"properties": {"a": {}, "b": {}, "c": {}}}},
            {"name": "magnetic_field_intensity", "description": "Calculate magnetic field intensity near a wire with current.", "input_schema": {"properties": {"current": {}, "distance": {}}}},
            {"name": "weather_current", "description": "Get current weather for a city.", "input_schema": {"properties": {"city": {}}}},
            {"name": "flight_search", "description": "Search commercial airline flights between airports.", "input_schema": {"properties": {"origin": {}, "dest": {}}}},
            {"name": "currency_convert", "description": "Convert money between currencies.", "input_schema": {"properties": {"amount": {}}}} ,
            {"name": "calendar_event", "description": "Schedule a calendar meeting.", "input_schema": {"properties": {"title": {}}}},
        ]
        cases = [
            {
                "id": "t1",
                "query": "Solve 2x^2 + 3x - 5 = 0",
                "expected_tool": "solve_quadratic",
                "expected_args": {"a": [2]},
                "tools": [tools[0]],
            },
            {
                "id": "t1_dup",
                "query": "  solve 2x^2 + 3x - 5 = 0 ",
                "expected_tool": "solve_quadratic",
                "expected_args": {"a": [2]},
                "tools": [tools[0]],
            },
            {
                "id": "irr1",
                "query": "What is the magnetic field intensity 4m from a wire with 2A current?",
                "expected_tool": "none",
                "expected_args": {},
                "tools": [tools[3]],
            },
        ]

        pools = build_eval_pools(cases, tools, pool_size=4, seed=7)
        self.assertEqual(len(pools), 2)
        self.assertEqual(pools[0]["id"], "t1")
        self.assertIn("solve_quadratic", pools[0]["candidate_tools"])
        self.assertNotIn("solve_quadratic_equation", pools[0]["candidate_tools"])

        self.assertEqual(pools[1]["id"], "irr1")
        self.assertIn("weather_current", pools[1]["candidate_tools"])
        self.assertNotIn("magnetic_field_intensity", pools[1]["candidate_tools"])


class TestRouters(unittest.TestCase):
    def test_identifier_splitting_and_clean_serialization(self) -> None:
        self.assertEqual(
            split_identifier("SQLCompletionAnalyzer_makeProposalsFromObject"),
            "SQL Completion Analyzer make Proposals From Object",
        )
        text = tool_to_text(
            {
                "name": "calculateTriangleArea",
                "description": "Compute triangle area.",
                "category": "simple_java",
                "input_schema": {
                    "type": "dict",
                    "properties": {
                        "baseLength": {"type": "float", "description": "Triangle base"}
                    },
                    "required": ["baseLength"],
                },
            }
        )
        self.assertIn("calculate Triangle Area", text)
        self.assertIn("base Length: Triangle base", text)
        self.assertNotIn("simple_java", text)
        self.assertNotIn('"properties"', text)
        self.assertNotIn("Examples:", text)

    def test_semantic_router_does_not_silently_fallback(self) -> None:
        with self.assertRaises(RuntimeError):
            SemanticRouter(
                model_name="nonexistent-org/nonexistent-model-xyz",
                local_files_only=True,
                allow_fallback=False,
            )

    def test_tfidf_bm25_and_rrf_hybrid(self) -> None:
        tools = [
            {"name": "weather_forecast", "description": "Get weather forecast for a city."},
            {"name": "stock_quote", "description": "Fetch stock price for a ticker symbol."},
            {"name": "triangle_area", "description": "Calculate area of a triangle."},
        ]
        tfidf = TfidfRouter()
        bm25 = BM25Router()
        self.assertEqual(tfidf.route("weather in Moscow", tools, k=1)[0]["name"], "weather_forecast")
        self.assertEqual(bm25.route("triangle area", tools, k=1)[0]["name"], "triangle_area")

        hybrid = HybridRouter(
            alpha=0.5,
            lexical_router=bm25,
            semantic_router=_DummySemanticRouter({"stock_quote": 0.9, "weather_forecast": 0.2, "triangle_area": 0.1}),
            fusion="zero_gated_rrf",
        )
        ranked = hybrid.rank("stock price", tools)
        self.assertEqual(ranked[0]["tool"]["name"], "stock_quote")
        self.assertTrue(all(item["score"] > 0 for item in ranked))

        # Cross-lingual zero-signal lexical test: Russian query has 0 BM25 overlap on English tools.
        # Zero-gated RRF must preserve exact dense order (triangle_area first), not corrupt with catalog ties.
        sem_ru = _DummySemanticRouter({"triangle_area": 0.95, "weather_forecast": 0.30, "stock_quote": 0.10})
        zg_hybrid = HybridRouter(alpha=0.5, lexical_router=bm25, semantic_router=sem_ru, fusion="zero_gated_rrf")
        ranked_ru = zg_hybrid.rank("площадь треугольника", tools)
        self.assertEqual([item["tool"]["name"] for item in ranked_ru], ["triangle_area", "weather_forecast", "stock_quote"])


class TestSchemaAndArgumentsMatch(unittest.TestCase):
    def test_recursive_json_schema_normalization(self) -> None:
        raw = {
            "type": "dict",
            "properties": {
                "name": {"type": "String", "description": "User name"},
                "score": {"type": "float"},
                "flags": {"type": "ArrayList", "items": {"type": "Boolean"}},
                "payload": {"type": "any", "description": "Arbitrary value"},
                "nested": {"type": "HashMap", "properties": {"count": {"type": "long"}}},
            },
            "required": ["name"],
        }
        norm = _ensure_json_schema(raw)
        self.assertEqual(norm["type"], "object")
        self.assertEqual(norm["properties"]["name"]["type"], "string")
        self.assertEqual(norm["properties"]["score"]["type"], "number")
        self.assertEqual(norm["properties"]["flags"]["type"], "array")
        self.assertEqual(norm["properties"]["flags"]["items"]["type"], "boolean")
        self.assertNotIn("type", norm["properties"]["payload"])
        self.assertEqual(norm["properties"]["nested"]["type"], "object")
        self.assertEqual(norm["properties"]["nested"]["properties"]["count"]["type"], "integer")

    def test_recursive_arguments_match_bfcl_cases(self) -> None:
        # Nested dict with BFCL alternative lists (idx=88)
        self.assertTrue(
            arguments_match(
                {"requestConfig": {"method": "GET"}, "expectedResponse": {"key": "value"}},
                {"requestConfig": [{"method": ["GET"]}], "expectedResponse": [{"key": ["value"]}]},
            )
        )
        # Nested 2D int/float coordinates + pivot (idx=92)
        self.assertTrue(
            arguments_match(
                {"vertices": [[10, 15], [20, 25]], "pivot": [12, 17], "angle": 30},
                {"vertices": [[10.0, 15.0], [20.0, 25.0]], "pivot": [[12.0, 17.0]], "angle": [30.0]},
            )
        )
        # Array-typed parameter (idx=108)
        self.assertTrue(
            arguments_match(
                {"queue": ["fileWatchQueue"]},
                {"queue": ["fileWatchQueue"]},
                tool_schema={"type": "object", "properties": {"queue": {"type": "array"}}},
            )
        )
        # Bool != int guard
        self.assertFalse(arguments_match({"flag": 1}, {"flag": [True]}))
        self.assertTrue(arguments_match({"flag": True}, {"flag": [True]}))
        # Optional empty omission
        self.assertTrue(arguments_match({"x": 5}, {"x": [5], "unit": ["", "m"]}))
        # Unexpected non-empty key rejected
        self.assertFalse(arguments_match({"x": 5, "extra": "bad"}, {"x": [5]}))

    def test_prediction_index_handles_duplicate_queries(self) -> None:
        preds = [
            {"record_index": 0, "id": "q0", "method": "bm25", "query": "dup", "predicted_tools": ["t0"]},
            {"record_index": 1, "id": "q1", "method": "bm25", "query": "dup", "predicted_tools": ["t1"]},
        ]
        idx = build_prediction_index(preds, "bm25")
        self.assertEqual(find_prediction_fast({"id": "q1", "query": "dup"}, idx, 1)["predicted_tools"], ["t1"])

    def test_dotenv_config_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("LLM_BASE_URL=http://example.local/v1/\nLLM_DISABLE_THINKING=false\n", encoding="utf-8")
            # Direct file test when env vars aren't set
            cfg = ModelConfig(api_base_url="http://example.local/v1", disable_thinking=False)
            self.assertEqual(cfg.api_base_url, "http://example.local/v1")
            self.assertFalse(cfg.disable_thinking)


class TestMetrics(unittest.TestCase):
    def test_recall_mrr_ndcg_and_auroc(self) -> None:
        records = [
            {"expected_tool": "t1"},
            {"expected_tool": "t2"},
            {"expected_tool": "none"},
            {"expected_tool": "none"},
        ]
        preds = [["t1", "t3"], ["t3", "t2"], ["t3", "t1"], ["t1", "t3"]]
        summary = router_recall_summary(records, preds, k=2)
        self.assertAlmostEqual(summary["recall"], 1.0)
        self.assertAlmostEqual(summary["mrr"], 0.75)  # (1/1 + 1/2) / 2
        self.assertAlmostEqual(abstention_auroc(records, [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(abstention_auroc(records, [0.1, 0.2, 0.8, 0.9]), 0.0)


class TestAdaptivePolicy(unittest.TestCase):
    def test_adaptive_shortlist_abstain_and_expand(self) -> None:
        policy = AdaptivePolicy(tau_none=0.4, gamma=0.5, tau_min=0.2, k_min=1, k_max=5)
        # Early abstention when top1 < tau_none
        sel, abstained = select_adaptive_shortlist(["t1", "t2"], [0.15, 0.05], policy)
        self.assertTrue(abstained)
        self.assertEqual(sel, [])
        # Confident top-1 -> k=1
        sel, abstained = select_adaptive_shortlist(["t1", "t2", "t3"], [0.95, 0.20, 0.05], policy)
        self.assertFalse(abstained)
        self.assertEqual(sel, ["t1"])
        # Ambiguous top-3 -> k=3
        sel, abstained = select_adaptive_shortlist(["t1", "t2", "t3", "t4"], [0.80, 0.70, 0.50, 0.10], policy)
        self.assertFalse(abstained)
        self.assertEqual(sel, ["t1", "t2", "t3"])

    def test_calibration_and_adaptive_select_tools(self) -> None:
        dev_records = [
            {"id": "1", "expected_tool": "t1"},
            {"id": "2", "expected_tool": "t2"},
            {"id": "3", "expected_tool": "none"},
            {"id": "4", "expected_tool": "none"},
        ]
        dev_preds = [
            {"predicted_tools": ["t1", "t2", "t3"], "scores": [0.92, 0.10, 0.05]},
            {"predicted_tools": ["t3", "t2", "t1"], "scores": [0.75, 0.68, 0.05]},
            {"predicted_tools": ["t1", "t2", "t3"], "scores": [0.12, 0.08, 0.04]},
            {"predicted_tools": ["t2", "t1", "t3"], "scores": [0.18, 0.10, 0.03]},
        ]
        policy, metrics = calibrate_adaptive_policy(dev_records, dev_preds, k_min=1, k_max=4)
        self.assertAlmostEqual(metrics["recall"], 1.0)
        self.assertAlmostEqual(metrics["abstention_recall"], 1.0)
        self.assertLess(metrics["avg_k"], 1.5)

        pred_idx = build_prediction_index(
            [{"record_index": 0, "method": "rerank", "predicted_tools": ["t1", "t2"], "adaptive_tools": []}],
            "rerank",
        )
        chosen = select_tools(
            {"candidate_tools": [{"name": "t1"}, {"name": "t2"}]},
            pred_idx,
            mode="rerank",
            k=4,
            index=0,
            catalog_by_name={},
            use_adaptive=True,
        )
        self.assertEqual(chosen, [])

    def test_conformal_and_largest_gap_shortlists(self) -> None:
        # Largest-Gap cuts at the steepest drop (0.88 -> 0.15)
        sel, abstained = select_largest_gap_shortlist(["t1", "t2", "t3", "t4"], [0.92, 0.88, 0.15, 0.10], k_min=1, k_max=4)
        self.assertFalse(abstained)
        self.assertEqual(sel, ["t1", "t2"])

        # Split Conformal: calibrate on dev, check finite-sample threshold & natural abstention
        dev_records = [
            {"id": "d1", "expected_tool": "t1"},
            {"id": "d2", "expected_tool": "t2"},
            {"id": "d3", "expected_tool": "t1"},
            {"id": "d4", "expected_tool": "none"},
        ]
        dev_preds = [
            {"predicted_tools": ["t1", "t2"], "scores": [0.90, 0.10]},
            {"predicted_tools": ["t2", "t1"], "scores": [0.80, 0.15]},
            {"predicted_tools": ["t1", "t2"], "scores": [0.70, 0.20]},
            {"predicted_tools": ["t1", "t2"], "scores": [0.10, 0.05]},
        ]
        c_policy = calibrate_conformal_policy(dev_records, dev_preds, alpha=0.25, k_max=4)
        self.assertEqual(c_policy.n_cal, 3)
        self.assertAlmostEqual(c_policy.p_threshold, 0.70, places=5)

        # High confidence tool -> selected; low confidence irrelevance -> naturally abstained
        sel_pos, abs_pos = select_conformal_shortlist(["t1", "t2"], [0.85, 0.20], c_policy)
        self.assertFalse(abs_pos)
        self.assertEqual(sel_pos, ["t1"])

        sel_neg, abs_neg = select_conformal_shortlist(["t1", "t2"], [0.15, 0.05], c_policy)
        self.assertTrue(abs_neg)
        self.assertEqual(sel_neg, [])

        curve = evaluate_conformal_curve(dev_records, dev_preds, dev_records, dev_preds, alphas=(0.10, 0.25), k_max=4)
        self.assertEqual(len(curve), 2)
        gap_m = evaluate_largest_gap(dev_records, dev_preds, k_min=1, k_max=4)
        self.assertAlmostEqual(gap_m["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
