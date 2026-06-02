import unittest

from scripts.evaluate_rollout_gate import aggregate_summaries, evaluate_gate


class EvaluateRolloutGateTest(unittest.TestCase):
    def test_aggregate_summaries_averages_rate_and_count_metrics(self):
        summaries = [
            {
                "records": 50,
                "mean_binary_reward_per_turn": 0.90,
                "mean_output_evidence_coverage": 0.50,
                "repeat_only_turns": 20,
                "late_repeat_only_turns": 10,
                "no_evidence_turns": 2,
                "late_no_evidence_turns": 1,
            },
            {
                "records": 50,
                "mean_binary_reward_per_turn": 0.88,
                "mean_output_evidence_coverage": 0.54,
                "repeat_only_turns": 24,
                "late_repeat_only_turns": 12,
                "no_evidence_turns": 4,
                "late_no_evidence_turns": 3,
            },
        ]

        aggregate = aggregate_summaries(summaries)

        self.assertEqual(aggregate["runs"], 2)
        self.assertAlmostEqual(aggregate["mean_binary_reward_per_turn"], 0.89)
        self.assertAlmostEqual(aggregate["mean_output_evidence_coverage"], 0.52)
        self.assertAlmostEqual(aggregate["repeat_only_turns"], 22.0)
        self.assertAlmostEqual(aggregate["late_no_evidence_turns"], 2.0)

    def test_evaluate_gate_passes_when_candidate_matches_or_improves_baseline(self):
        baseline = {
            "mean_binary_reward_per_turn": 0.884,
            "mean_output_evidence_coverage": 0.49,
            "repeat_only_turns": 27,
            "late_repeat_only_turns": 20,
            "no_evidence_turns": 2,
            "late_no_evidence_turns": 2,
        }
        candidate = {
            "runs": 2,
            "mean_binary_reward_per_turn": 0.890,
            "mean_output_evidence_coverage": 0.51,
            "repeat_only_turns": 26,
            "late_repeat_only_turns": 18,
            "no_evidence_turns": 2,
            "late_no_evidence_turns": 2,
        }

        report = evaluate_gate(candidate, baseline)

        self.assertTrue(report["passed"])
        self.assertEqual(report["failed_checks"], [])

    def test_evaluate_gate_fails_on_no_evidence_regression(self):
        baseline = {
            "mean_binary_reward_per_turn": 0.884,
            "mean_output_evidence_coverage": 0.49,
            "repeat_only_turns": 27,
            "late_repeat_only_turns": 20,
            "no_evidence_turns": 2,
            "late_no_evidence_turns": 2,
        }
        candidate = {
            "runs": 2,
            "mean_binary_reward_per_turn": 0.890,
            "mean_output_evidence_coverage": 0.51,
            "repeat_only_turns": 26,
            "late_repeat_only_turns": 18,
            "no_evidence_turns": 3,
            "late_no_evidence_turns": 2,
        }

        report = evaluate_gate(candidate, baseline)

        self.assertFalse(report["passed"])
        self.assertEqual(report["failed_checks"], ["no_evidence_turns"])
        self.assertEqual(report["checks"]["no_evidence_turns"]["direction"], "<=")


if __name__ == "__main__":
    unittest.main()
