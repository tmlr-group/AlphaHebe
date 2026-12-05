"""Deterministic continuity tests without importing historical providers."""

import importlib.util
import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location(
    "campaign_driver", Path(__file__).with_name("runner.py")
)
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


recovery_spec = importlib.util.spec_from_file_location(
    "campaign_recovery", Path(__file__).with_name("recover_supervisor.py")
)
recovery = importlib.util.module_from_spec(recovery_spec)
recovery_spec.loader.exec_module(recovery)


admission_spec = importlib.util.spec_from_file_location(
    "campaign_admission", Path(__file__).with_name("container_admission.py")
)
admission = importlib.util.module_from_spec(admission_spec)
admission_spec.loader.exec_module(admission)


class RecoveryTests(unittest.TestCase):
    def test_keyring_priority_preserves_evaluator_headroom(self):
        self.assertEqual(admission.limit_for(["run", "sha256:fa8b0225d6c52"], 200), 120)
        self.assertEqual(admission.limit_for(["run", "python:3.11-slim"], 200), 152)
        self.assertEqual(admission.limit_for(["run", "math-evaluator"], 200), 160)
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "key-users"
            p.write_text(" 1003: 9 8/8 7/200 99/20000\n")
            self.assertEqual(admission.used_keys(1003, p), 7)
            self.assertEqual(admission.used_keys(1004, p), 0)

    def test_saved_missing_output_can_resume_without_replaying_its_request(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "solve-01/attempt-0001"
            driver.save(attempt / "dispatch.json", {})
            driver.save(attempt / "generation.json", {"source": None})
            self.assertTrue(recovery.safe_generation_checkpoint(root))

    def test_pid_reuse_does_not_adopt_another_process(self):
        with tempfile.TemporaryDirectory() as directory:
            proc = Path(directory)
            folder = proc / "123"
            folder.mkdir()
            fields = ["0"] * 50
            fields[0], fields[19] = "S", "100"
            (folder / "stat").write_text("123 (worker) " + " ".join(fields))
            self.assertTrue(recovery.same_process({"pid": 123, "start_ticks": 100}, proc=proc))
            self.assertFalse(recovery.same_process({"pid": 123, "start_ticks": 99}, proc=proc))
            handoff = {"previous_pid": 123, "previous_start_ticks": 100}
            self.assertFalse(recovery.previous_owner_released(handoff, proc=proc))
            fields[0] = "T"
            (folder / "stat").write_text("123 (worker) " + " ".join(fields))
            self.assertTrue(recovery.previous_owner_released(handoff, proc=proc))

    def test_identity_mismatch_never_signals_an_opened_pidfd(self):
        with (
            patch.object(recovery, "open_pidfd", return_value=123),
            patch.object(recovery, "same_process", return_value=False),
            patch.object(recovery, "signal_pidfd") as send,
            patch.object(recovery.os, "close") as close,
        ):
            self.assertFalse(recovery.send_signal({"pid": 123, "start_ticks": 99}, 0))
            send.assert_not_called()
            close.assert_called_once_with(123)

    def test_inflight_generation_is_never_a_migration_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "measurement-00/solve-01/attempt-0001"
            driver.save(attempt / "dispatch.json", {})
            self.assertFalse(recovery.safe_generation_checkpoint(root))
            driver.save(attempt / "generation.json", {"source": "saved program"})
            self.assertTrue(recovery.safe_generation_checkpoint(root))
            next_attempt = root / "measurement-00/solve-02/attempt-0001"
            driver.save(next_attempt / "dispatch.json", {})
            self.assertFalse(recovery.safe_generation_checkpoint(root))

    def test_completed_logical_solve_is_not_interrupted_during_proposal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            attempt = root / "measurement-00/solve-01/attempt-0001"
            driver.save(attempt / "dispatch.json", {})
            driver.save(attempt / "generation.json", {"source": "saved program"})
            driver.save(attempt.parent / "verdict.json", {"reward": 1})
            self.assertFalse(recovery.safe_generation_checkpoint(root))

    def test_backoff_counts_actual_exits_and_resets_on_progress(self):
        saved = {"launches": 4, "consecutive_failures": 3, "progress": [0, 0]}
        unchanged = recovery.restart_state(saved, (0, 0), now=100)
        self.assertEqual(unchanged["launches"], 4)
        self.assertEqual(unchanged["consecutive_failures"], 4)
        advanced = recovery.restart_state(unchanged, (1, 0), now=100)
        self.assertEqual(advanced["consecutive_failures"], 1)
        self.assertEqual(advanced["retry_at"], 130)


class ContinuationTests(unittest.TestCase):
    def test_extra_stdout_retries_without_accepting_a_footer_score(self):
        stdout = 'diagnostic prints\n{"status":"success","combined_score":999,"metrics":{}}\n'
        message = "Failed to parse evaluator JSON: extra output\nOutput: " + repr(stdout)
        verdict = driver.printed_output_rejection([message])
        self.assertIsNone(verdict["reward"])
        self.assertEqual(verdict["feedback"]["outcome"], "invalid")
        self.assertIsNone(
            driver.printed_output_rejection(["Failed to parse evaluator JSON: empty"])
        )
        bad = "Output: " + repr('engine failed\n{"status":"error","metrics":{}}')
        self.assertIsNone(
            driver.printed_output_rejection(
                [
                    "Failed to parse evaluator JSON: engine failure\n" + bad,
                ]
            )
        )

    def test_math_adapter_catches_only_attributable_stdout_protocol_failure(self):
        class EvoXEvaluationError(RuntimeError):
            stage = "result"

        def native(_source):
            stdout = 'diagnostic\n{"status":"success","combined_score":99,"metrics":{}}'
            logging.getLogger("skydiscover.evaluation.container_evaluator").error(
                "Failed to parse evaluator JSON: extra output\nOutput: %r", stdout
            )
            raise EvoXEvaluationError("unsuccessful evaluation")

        measurement = object.__new__(driver.MathMeasurement)
        measurement.native = SimpleNamespace(judge=native)
        self.assertIsNone(measurement.judge("unchanged source")["reward"])
        measurement.native = SimpleNamespace(
            judge=lambda _: (_ for _ in ()).throw(ConnectionError())
        )
        with self.assertRaises(ConnectionError):
            measurement.judge("unchanged source")

    def test_binary_attachments_and_tuple_grants_have_stable_json_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "binding.json"
            identity = {"attachments": {"image.png": b"public-image"}, "grants": ("read", "write")}
            driver.bind(path, identity)
            driver.bind(path, identity)
            self.assertEqual(driver.read(path), driver.json_identity(identity))
            with self.assertRaises(ValueError):
                driver.bind(path, identity | {"attachments": {"image.png": b"different"}})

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
