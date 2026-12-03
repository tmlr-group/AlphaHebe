"""Deterministic continuity tests without importing historical providers."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "campaign_driver", Path(__file__).with_name("runner.py")
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class ContinuationTests(unittest.TestCase):
    def test_saved_generation_is_rejudged_without_regeneration(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            calls = []

            def solve(source, feedback, execution):
                calls.append(execution)
                return {"source": "valid"}

            def unavailable(source):
                raise ConnectionError("temporary official judge failure")

            with self.assertRaises(ConnectionError):
                driver.rounds(
                    root, binding={}, original="seed", slots=1, solve=solve, judge=unavailable
                )
            rows, best = driver.rounds(
                root,
                binding={},
                original="seed",
                slots=1,
                solve=solve,
                judge=lambda _: {"reward": 7, "feedback": {"raw_metric": 7}},
            )
            self.assertEqual(len(calls), 1)
            self.assertEqual(rows[0]["attempts_used"], 1)
            self.assertEqual(best["source"], "valid")

    def test_best_crosses_blocks_without_becoming_a_fresh_score(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = {
                "source": "best",
                "round": 1,
                "verdict": {"reward": 10, "feedback": {"raw_metric": 10}},
            }
            driver.save(root / "measurement-00/public.json", {"best": prior})
            inputs = []

            def solve(source, feedback, execution):
                inputs.append((source, feedback))
                return {"source": "worse"}

            rows, best = driver.rounds(
                root / "measurement-01",
                binding={},
                original="seed",
                slots=3,
                solve=solve,
                judge=lambda _: {"reward": 2, "feedback": {"raw_metric": 2}},
            )
            self.assertEqual([i[0] for i in inputs], ["best"] * 3)
            self.assertEqual(best["verdict"]["reward"], 2)
            self.assertEqual(len(rows), 3)
            inputs.clear()
            driver.rounds(
                root / "measurement-01",
                binding={},
                original="seed",
                slots=3,
                solve=solve,
                judge=lambda _: self.fail("Paid score must not be repeated"),
            )
            self.assertEqual(inputs, [])

    def test_retry_exhaustion_preserves_gaps_and_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []

            def solve(source, feedback, execution):
                calls.append(execution)
                return {"source": None if len(calls) <= 3 else "valid"}

            rows, best = driver.rounds(
                Path(directory),
                binding={},
                original="seed",
                slots=2,
                retries=2,
                solve=solve,
                judge=lambda _: {"reward": 7, "feedback": {"raw_metric": 7}},
            )
            self.assertEqual(len(calls), 4)
            self.assertEqual(len(set(calls)), 4)
            self.assertIsNone(rows[0]["reward"])
            self.assertTrue(rows[0]["feedback"]["retry_exhausted"])
            self.assertEqual(rows[1]["reward"], 7)
            self.assertEqual(best["source"], "valid")

    def test_original_policy_and_frozen_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = {"source": "best", "round": 1, "verdict": {"reward": 10, "feedback": {}}}
            driver.save(root / "measurement-00/public.json", {"best": prior})
            block = root / "measurement-01"
            self.assertIsNone(driver.block_start(block, "original", "seed"))
            with self.assertRaises(ValueError):
                driver.block_start(block, "best", "seed")

    def test_resume_keeps_the_dispatched_start(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = {"source": "best", "round": 1, "verdict": {"reward": 10, "feedback": {}}}
            driver.save(root / "measurement-00/public.json", {"best": prior})
            block = root / "measurement-01"
            self.assertEqual(driver.block_start(block, "best", "seed"), prior)
            driver.save(root / "measurement-02/public.json", {"best": prior | {"source": "future"}})
            self.assertEqual(driver.block_start(block, "best", "seed"), prior)


if __name__ == "__main__":
    unittest.main()
