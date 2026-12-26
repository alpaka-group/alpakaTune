#!/usr/bin/env python3
#
# Copyright 2026 Tim Hanel
# SPDX-License-Identifier: MPL-2.0
#

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import run


class ParseArgumentsTest(unittest.TestCase):
    def test_examples_selects_only_requested_benchmarks(self) -> None:
        arguments = run.parse_args(["--examples", "scan", "vectorAdd"])
        self.assertEqual(arguments.examples, ("scan", "vectorAdd"))

    def test_examples_normalizes_aliases_and_duplicates(self) -> None:
        arguments = run.parse_args(
            ["--examples", "greyScale", "matrixMultiplication", "matrixMultiplication"]
        )
        self.assertEqual(arguments.examples, ("grayScale", "matrixMultiplication"))

    def test_exclude_examples_filters_the_default_selection(self) -> None:
        arguments = run.parse_args(["--exclude-examples", "nBody", "grayScale"])
        self.assertNotIn("nBody", arguments.examples)
        self.assertNotIn("grayScale", arguments.examples)
        self.assertIn("vectorAdd", arguments.examples)

    def test_exclusions_are_applied_after_inclusions(self) -> None:
        arguments = run.parse_args(
            [
                "--examples",
                "scan",
                "vectorAdd",
                "--exclude-examples",
                "scan",
            ]
        )
        self.assertEqual(arguments.examples, ("vectorAdd",))

    def test_empty_selection_is_rejected(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            run.parse_args(
                ["--examples", "scan", "--exclude-examples", "scan"]
            )
        self.assertIn("the example selection is empty", stderr.getvalue())

    def test_default_run_keeps_safety_limits_and_all_strategies(self) -> None:
        arguments = run.parse_args(["--examples", "vectorAdd"])
        self.assertEqual(arguments.strategies, run.STRATEGIES)
        self.assertEqual(
            arguments.maximum_executions, run.DEFAULT_MAXIMUM_EXECUTIONS
        )
        self.assertEqual(
            arguments.maximum_retired_configurations,
            run.DEFAULT_MAXIMUM_RETIRED_CONFIGURATIONS,
        )

    def test_full_coverage_is_bounded_exhaustive(self) -> None:
        arguments = run.parse_args(
            ["--examples", "heatEquation2D", "nBody", "--full-coverage"]
        )
        self.assertEqual(arguments.strategies, ("exhaustive",))
        self.assertEqual(
            arguments.maximum_executions,
            run.FULL_COVERAGE_MAXIMUM_EXECUTIONS,
        )
        self.assertIsNone(arguments.maximum_retired_configurations)

    def test_full_coverage_rejects_search_strategies(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            run.parse_args(
                [
                    "--examples",
                    "vectorAdd",
                    "--full-coverage",
                    "--strategies",
                    "random",
                ]
            )
        self.assertIn("only supports --strategies exhaustive", stderr.getvalue())

    def test_full_coverage_accepts_an_explicit_execution_horizon(self) -> None:
        arguments = run.parse_args(
            [
                "--examples",
                "vectorAdd",
                "--full-coverage",
                "--maximum-executions",
                "4000",
            ]
        )
        self.assertEqual(arguments.maximum_executions, 4000)

    def test_full_coverage_rejects_retired_configuration_limit(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            run.parse_args(
                [
                    "--examples",
                    "vectorAdd",
                    "--full-coverage",
                    "--maximum-retired-configurations",
                    "4000",
                ]
            )
        self.assertIn(
            "cannot be combined with --maximum-retired-configurations",
            stderr.getvalue(),
        )

    def test_terminal_mode_is_available_for_bounded_comparisons(self) -> None:
        arguments = run.parse_args(
            ["--examples", "heatEquation2D", "nBody", "--tune-until-terminal"]
        )
        self.assertTrue(arguments.tune_until_terminal)
        self.assertEqual(
            run.benchmark_example_arguments(
                "heatEquation2D",
                full_coverage=False,
                tune_until_terminal=True,
            ),
            ("--tune-until-terminal",),
        )
        self.assertEqual(
            run.benchmark_example_arguments(
                "vectorAdd", full_coverage=False, tune_until_terminal=True
            ),
            (),
        )

    def test_terminal_mode_cannot_be_combined_with_full_coverage(self) -> None:
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            run.parse_args(
                [
                    "--examples",
                    "heatEquation2D",
                    "--tune-until-terminal",
                    "--full-coverage",
                ]
            )
        self.assertIn("cannot be combined with --full-coverage", stderr.getvalue())


class FullCoverageConfigurationTest(unittest.TestCase):
    def test_full_coverage_uses_fixed_measurements_and_explicit_horizon(
        self,
    ) -> None:
        base = {
            "schema_version": 1,
            "tuning": {
                "strategy": "random",
                "runs_per_candidate": 20,
                "minimum_runs_per_candidate": 1,
                "mann_whitney_early_stop": True,
                "horizon": 40_000,
                "horizon_offset_with_active_history": 0.8,
                "maximum_executions": 4000,
                "maximum_retired_configurations": 2000,
            },
            "queue": {
                "disable": True,
                "warmup_runs": 9,
                "max_consecutive_runs": 10,
            },
            "persistence": {"file": "old.json"},
        }
        generated = run.benchmark_configuration(
            base,
            "exhaustive",
            Path("complete-history.json"),
            250_000,
            None,
            True,
        )

        self.assertEqual(generated["tuning"]["strategy"], "exhaustive")
        self.assertEqual(generated["tuning"]["selection"], "fixed")
        for key, value in run.FULL_COVERAGE_TUNING.items():
            self.assertEqual(generated["tuning"][key], value)
        for key, value in run.FULL_COVERAGE_QUEUE.items():
            self.assertEqual(generated["queue"][key], value)
        self.assertEqual(
            generated["tuning"]["maximum_executions"],
            250_000,
        )
        self.assertNotIn("maximum_retired_configurations", generated["tuning"])
        self.assertNotIn("horizon", generated["tuning"])
        self.assertNotIn(
            "horizon_offset_with_active_history", generated["tuning"]
        )
        self.assertEqual(
            generated["complete_history"]["file"], "complete-history.json"
        )
        self.assertEqual(
            generated["history"], {"read": False, "write": False}
        )
        self.assertNotIn("persistence", generated)
        self.assertIn("maximum_executions", base["tuning"])
        self.assertIn("horizon", base["tuning"])

    def test_resume_requires_a_verified_full_coverage_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "complete-history.json").write_text(
                "{}", encoding="utf-8"
            )
            (directory / "run.json").write_text(
                json.dumps({"status": "completed", "full_coverage_verified": False}),
                encoding="utf-8",
            )
            self.assertTrue(run.successful_run(directory))
            self.assertFalse(run.successful_run(directory, require_full_coverage=True))
            self.assertFalse(run.successful_run(directory, require_terminal_reason=True))


class HistoryInspectionTest(unittest.TestCase):
    def inspect(self, context: dict) -> dict:
        with tempfile.TemporaryDirectory() as temporary:
            history = Path(temporary) / "history.json"
            history.write_text(
                json.dumps({"schema_version": 9, "contexts": {"abc": context}}),
                encoding="utf-8",
            )
            return run.inspect_history(history)

    @staticmethod
    def context(reason: str, retired: int, rejected: list[bool]) -> dict:
        return {
            "candidate_count": len(rejected),
            "retired_configuration_count": retired,
            "rejected_candidates": rejected,
            "completion_reason": reason,
            "metadata": {"kernel": "ExampleKernel"},
        }

    def test_complete_history_accounts_for_measured_and_rejected_candidates(self) -> None:
        diagnostics = self.inspect(
            self.context("all_configurations", 3, [False, True, False, False])
        )
        self.assertTrue(diagnostics["valid"])
        self.assertTrue(diagnostics["all_contexts_complete"])
        self.assertTrue(diagnostics["all_contexts_terminal"])
        self.assertEqual(diagnostics["messages"], [])
        self.assertEqual(diagnostics["contexts"][0]["legal_candidate_count"], 3)
        self.assertEqual(diagnostics["contexts"][0]["coverage"], 1.0)

    def test_adaptive_search_completion_does_not_lock_selection(self) -> None:
        context = self.context("maximum_executions", 2, [False, False, False])
        context["metadata"].update(exploration="online", selection="adaptive")
        context["exploration_complete"] = True
        diagnostics = self.inspect(context)
        self.assertTrue(diagnostics["valid"])
        self.assertTrue(diagnostics["contexts"][0]["exploration_complete"])
        self.assertFalse(diagnostics["all_contexts_terminal"])

    def test_non_terminal_history_is_rejected_by_terminal_mode(self) -> None:
        diagnostics = self.inspect(
            self.context("none", 1, [False, False, False])
        )
        self.assertTrue(diagnostics["valid"])
        self.assertFalse(diagnostics["all_contexts_terminal"])

    def test_execution_cap_explains_partial_exhaustive_coverage(self) -> None:
        diagnostics = self.inspect(
            self.context("maximum_executions", 2, [False, False, False, False])
        )
        self.assertFalse(diagnostics["all_contexts_complete"])
        message = diagnostics["messages"][0]
        self.assertIn("2/4 legal candidates (50.0%)", message)
        self.assertIn("warm-ups and repeated measurements", message)
        self.assertIn("does not indicate skipped exhaustive candidates", message)

    def test_process_exit_before_completion_is_not_full_coverage(self) -> None:
        diagnostics = self.inspect(
            self.context("none", 3, [False, False, False, False])
        )
        self.assertFalse(diagnostics["all_contexts_complete"])
        self.assertIn("exited before tuning completed", diagnostics["messages"][0])

    def test_generated_pool_coverage_requires_a_domain_exhaustion_proof(self) -> None:
        context = self.context("candidate_budget", 3, [False, False, False])
        context["candidate_space"] = {"domain_exhausted": False,
                                      "declared_combination_count": None, "distinct_measured_count": 3}
        diagnostics = self.inspect(context)
        self.assertTrue(diagnostics["all_contexts_terminal"])
        self.assertFalse(diagnostics["all_contexts_complete"])
        self.assertEqual(diagnostics["contexts"][0]["registered_pool_coverage"], 1.0)
        context["completion_reason"] = "all_configurations"
        self.assertFalse(self.inspect(context)["valid"])
        context["candidate_space"]["domain_exhausted"] = True
        self.assertTrue(self.inspect(context)["all_contexts_complete"])

    def test_adaptive_visits_do_not_increase_distinct_pool_coverage(self) -> None:
        context = self.context("none", 20, [False, False, False])
        context["candidate_space"] = {"domain_exhausted": False,
                                      "declared_combination_count": 100, "distinct_measured_count": 3}
        diagnostics = self.inspect(context)
        self.assertEqual(diagnostics["contexts"][0]["registered_pool_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
