"""Offline tests: no API key and no network needed.  Run:  python -m unittest -v"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import prompts  # noqa: E402
import run  # noqa: E402


class FakeBackend:
    """Stands in for GeminiBackend; returns a valid answer for the requested schema."""

    def __init__(self, fail_with=None):
        self.calls = []
        self.fail_with = fail_with

    def config_summary(self):
        return {"model": "fake-model", "thinking_level": "low"}

    def generate(self, prompt, schema):
        self.calls.append(prompt)
        if self.fail_with:
            raise self.fail_with
        answer = {k: f"text for {k}." for k in schema["properties"]}
        answer["conflict_type"] = "contradictory_results"
        answer["explanation"] = "First sentence. Second sentence."
        return run.GenResult(text=json.dumps(answer), finish_reason="STOP", usage={"total_token_count": 1})


class PromptTests(unittest.TestCase):
    def test_abstract_files_exist_and_not_empty(self):
        for pair in run.PAIRS:
            a, b = run.load_abstracts(pair)
            self.assertGreater(len(a.split()), 50, pair)
            self.assertGreater(len(b.split()), 50, pair)

    def test_identical_abstract_text_across_strategies(self):
        for pair in run.PAIRS:
            a, b = run.load_abstracts(pair)
            block = prompts.papers_block(a, b)
            for strategy in prompts.STRATEGIES:
                self.assertIn(block, run.build_prompt(pair, strategy))
        self.assertEqual(run.check_prompts_consistent(run.PAIRS, prompts.STRATEGIES), [])

    def test_all_six_labels_defined_in_both_prompts(self):
        for strategy in prompts.STRATEGIES:
            text = run.build_prompt("pair1", strategy)
            for label in prompts.CONFLICT_TYPES:
                self.assertIn(label, text)
        self.assertEqual(len(prompts.CONFLICT_TYPES), 6)

    def test_prompts_do_not_leak_gold_labels_or_titles(self):
        for pair in run.PAIRS:
            gold = json.loads((ROOT / "gold" / f"{pair}.json").read_text(encoding="utf-8"))
            for strategy in prompts.STRATEGIES:
                text = run.build_prompt(pair, strategy)
                self.assertNotIn(gold["conflicting_claim"], text)
                self.assertNotIn(gold["explanation"], text)
                self.assertNotIn(gold["paper_a"]["title"], text)

    def test_schema_matches_expected_keys(self):
        for strategy in prompts.STRATEGIES:
            schema = prompts.response_schema(strategy)
            self.assertEqual(tuple(schema["properties"]), prompts.OUTPUT_KEYS[strategy])
            self.assertEqual(set(schema["properties"]["conflict_type"]["enum"]), set(prompts.CONFLICT_TYPES))


class GoldTests(unittest.TestCase):
    def test_gold_files_have_required_fields(self):
        required = {"pair_id", "domain", "paper_a", "paper_b", "conflicting_claim",
                    "conflict_type", "evidence_a", "evidence_b", "explanation"}
        for pair in run.PAIRS:
            gold = json.loads((ROOT / "gold" / f"{pair}.json").read_text(encoding="utf-8"))
            self.assertEqual(required - set(gold), set(), pair)
            self.assertIn(gold["conflict_type"], prompts.CONFLICT_TYPES)
            for side in ("paper_a", "paper_b"):
                self.assertEqual({"title", "authors", "year", "doi_or_url"} - set(gold[side]), set())


class ParsingTests(unittest.TestCase):
    def test_parse_plain_fenced_and_wrapped_json(self):
        self.assertEqual(run.parse_json('{"a": 1}'), {"a": 1})
        self.assertEqual(run.parse_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(run.parse_json('Here you go: {"a": 1} thanks'), {"a": 1})
        with self.assertRaises(ValueError):
            run.parse_json("")

    def test_validate_flags_bad_label_and_missing_key(self):
        good = {"conflicting_claim": "x", "conflict_type": "replication_failure",
                "explanation": "One. Two."}
        self.assertEqual(run.validate_output("zero_shot", good), ([], []))
        bad = dict(good, conflict_type="Contradictory results")
        errors, _ = run.validate_output("zero_shot", bad)
        self.assertTrue(any("not one of the six" in e for e in errors))
        errors, _ = run.validate_output("structured", good)  # scaffold keys missing
        self.assertTrue(any("paper_a_claim" in e for e in errors))

    def test_sentence_counter_ignores_et_al(self):
        self.assertEqual(run.count_sentences("Shojaee et al. report a collapse. Lawsen disagrees."), 2)
        self.assertEqual(run.count_sentences("One. Two. Three. Four. Five."), 5)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        patches = [
            mock.patch.object(run, "OUTPUT_DIR", self.tmp / "outputs"),
            mock.patch.object(run, "RENDERED_DIR", self.tmp / "rendered"),
            mock.patch.object(run, "EVAL_DIR", self.tmp / "evaluation"),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_full_run_writes_six_valid_outputs_then_skips(self):
        backend = FakeBackend()
        code = run.main(["--sleep", "0"], backend_factory=lambda: backend)
        self.assertEqual(code, 0)
        self.assertEqual(len(backend.calls), 6)
        files = sorted(p.name for p in (self.tmp / "outputs").glob("pair*_*.json"))
        self.assertEqual(files, sorted(f"{p}_{s}.json" for p in run.PAIRS for s in prompts.STRATEGIES))
        rec = json.loads((self.tmp / "outputs" / "pair1_structured.json").read_text())
        for key in prompts.REQUIRED_KEYS:
            self.assertIn(key, rec)
        self.assertTrue(rec["valid"])
        self.assertEqual(set(rec["scaffold"]), set(prompts.SCAFFOLD_KEYS))
        # same abstracts hash for both strategies of a pair
        z = json.loads((self.tmp / "outputs" / "pair1_zero_shot.json").read_text())
        self.assertEqual(z["meta"]["abstracts_block_sha256"], rec["meta"]["abstracts_block_sha256"])
        self.assertTrue((self.tmp / "outputs" / "summary_auto.csv").is_file())
        self.assertTrue((self.tmp / "evaluation" / "evaluation.csv").is_file())
        # second run does not call the model again
        again = FakeBackend()
        run.main(["--sleep", "0"], backend_factory=lambda: again)
        self.assertEqual(again.calls, [])

    def test_fails_fast_on_client_error(self):
        backend = FakeBackend(fail_with=run.ApiProblem(404, "models/x is not found"))
        code = run.main(["--sleep", "0"], backend_factory=lambda: backend)
        self.assertEqual(code, 1)
        self.assertEqual(len(backend.calls), 1)  # did not burn the remaining requests
        self.assertEqual(list((self.tmp / "outputs").glob("pair*_*.json")), [])

    def test_dry_run_makes_no_calls_and_needs_no_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            code = run.main(["--dry-run"])
        self.assertEqual(code, 0)
        self.assertEqual(len(list((self.tmp / "rendered").glob("*.txt"))), 6)


class RealBackendConfigTests(unittest.TestCase):
    """Builds the real google-genai request config but stubs the network call."""

    def test_config_contains_expected_fields(self):
        try:
            import google.genai  # noqa: F401
        except ImportError:
            self.skipTest("google-genai not installed")
        captured = {}

        class Models:
            def generate_content(self, model, contents, config):
                captured.update(model=model, config=config)
                raise RuntimeError("stop before network")

        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-not-real"}):
            backend = run.GeminiBackend("gemini-3.5-flash-lite", "low", True, None, 1234)
        backend.client = mock.Mock(models=Models())
        with self.assertRaises(RuntimeError):
            backend.generate("hello", prompts.response_schema("zero_shot"))
        cfg = captured["config"]
        self.assertEqual(captured["model"], "gemini-3.5-flash-lite")
        self.assertEqual(cfg.response_mime_type, "application/json")
        self.assertEqual(cfg.max_output_tokens, 1234)
        self.assertIsNone(cfg.temperature)
        self.assertEqual(cfg.thinking_config.thinking_level.name, "LOW")
        self.assertIn("conflict_type", cfg.response_json_schema["properties"])


if __name__ == "__main__":
    unittest.main()
