import unittest
from pathlib import Path

from scripts.run_auto_serial_training import (
    build_format_command,
    build_rollout_command,
    build_train_command,
    checkpoint_for_iteration,
    is_metric_improved,
    rollout_file_for_iteration,
    summary_file_for_iteration,
    verl_file_for_iteration,
)


class RunAutoSerialTrainingTest(unittest.TestCase):
    def test_paths_are_iteration_numbered(self):
        self.assertEqual(checkpoint_for_iteration(Path("checkpoints/auto"), 3), Path("checkpoints/auto/iter_003"))
        self.assertEqual(rollout_file_for_iteration(Path("data/auto/train"), 2), Path("data/auto/train/iter_002.jsonl"))
        self.assertEqual(verl_file_for_iteration(Path("data/auto/verl"), 2), Path("data/auto/verl/iter_002.jsonl"))
        self.assertEqual(
            summary_file_for_iteration(Path("data/auto/summaries"), "dev", 4),
            Path("data/auto/summaries/dev_iter_004.summary.json"),
        )

    def test_rollout_and_train_commands_encode_on_policy_iteration_flow(self):
        rollout = build_rollout_command(
            input_path=Path("data/ppo_train.stratified.askable.jsonl"),
            output_dir=Path("data/auto/train_rollouts"),
            iteration=1,
            model_path=Path("checkpoints/auto/iter_001"),
            oracle_model_path=Path("models/Qwen2.5-72B-Instruct"),
            max_turns=5,
            reward_mode="shaped",
            reward_evidence_scope="all",
            policy_state_mode="covered-evidence-v4b",
            seed=123,
            limit=None,
            resume=True,
            policy_temperature=0.7,
            policy_top_p=0.9,
            oracle_temperature=0.0,
            oracle_top_p=0.9,
            oracle_max_memory_json=None,
        )
        train = build_train_command(
            verl_path=Path("data/auto/verl/iter_001.jsonl"),
            model_path=Path("checkpoints/auto/iter_001"),
            output_dir=Path("checkpoints/auto/iter_002"),
            batch_size=1,
            epochs=1,
            learning_rate=5e-9,
            clip_range=0.2,
            kl_coef=0.02,
            advantage_mode="centered",
            device="cuda:0",
            torch_dtype="bfloat16",
            gradient_checkpointing=True,
            shuffle_seed=456,
            limit_rows=None,
            min_reward_score=None,
            max_reward_score=None,
            require_clean_new_evidence=False,
            max_new_evidence_count=None,
        )
        dev_rollout = build_rollout_command(
            input_path=Path("data/ppo_dev.stratified.askable.jsonl"),
            output_dir=Path("data/auto/dev_rollouts"),
            iteration=2,
            model_path=Path("checkpoints/auto/iter_002"),
            oracle_model_path=Path("models/Qwen2.5-72B-Instruct"),
            max_turns=5,
            reward_mode="shaped",
            reward_evidence_scope="all",
            policy_state_mode="covered-evidence-v4b",
            seed=789,
            limit=None,
            resume=True,
            policy_temperature=0.7,
            policy_top_p=0.9,
            oracle_temperature=0.0,
            oracle_top_p=0.9,
            oracle_max_memory_json=None,
        )
        joined = "\n".join(" ".join(command) for command in [rollout, train, dev_rollout])

        self.assertIn("--input data/ppo_train.stratified.askable.jsonl", joined)
        self.assertIn("--model-path checkpoints/auto/iter_001", " ".join(rollout))
        self.assertIn("--output-dir checkpoints/auto/iter_002", " ".join(train))
        self.assertIn("--input data/ppo_dev.stratified.askable.jsonl", joined)
        self.assertIn("--model-path checkpoints/auto/iter_002", " ".join(dev_rollout))
        self.assertIn("--policy-state-mode covered-evidence-v4b", joined)
        self.assertIn("--advantage-mode centered", joined)
        self.assertIn("--shuffle-seed 456", joined)
        self.assertIn("--resume", joined)

    def test_format_command_outputs_jsonl_training_rows(self):
        command = build_format_command(Path("data/auto/train_rollouts/iter_000.jsonl"), Path("data/auto/verl/iter_000.jsonl"))
        self.assertIn("scripts/format_verl_dataset.py", command)
        self.assertIn("data/auto/train_rollouts/iter_000.jsonl", command)
        self.assertIn("data/auto/verl/iter_000.jsonl", command)

    def test_is_metric_improved_handles_higher_and_lower_metrics(self):
        self.assertTrue(is_metric_improved(0.91, 0.90, "mean_binary_reward_per_turn", 0.0))
        self.assertFalse(is_metric_improved(0.90, 0.90, "mean_binary_reward_per_turn", 0.0))
        self.assertFalse(is_metric_improved(0.905, 0.90, "mean_binary_reward_per_turn", 0.01))
        self.assertTrue(is_metric_improved(9.0, 10.0, "repeat_only_turns", 0.0))
        self.assertFalse(is_metric_improved(11.0, 10.0, "repeat_only_turns", 0.0))


if __name__ == "__main__":
    unittest.main()
