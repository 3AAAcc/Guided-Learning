import tempfile
import unittest
from pathlib import Path

from scripts.run_serial_training import build_iteration_commands, checkpoint_for_iteration, rollout_file_for_iteration, verl_file_for_iteration


class RunSerialTrainingTest(unittest.TestCase):
    def test_paths_are_iteration_numbered(self):
        self.assertEqual(rollout_file_for_iteration(Path("data/rollouts"), 3), Path("data/rollouts/iter_003.jsonl"))
        self.assertEqual(verl_file_for_iteration(Path("data/verl"), 3), Path("data/verl/iter_003_train.parquet"))
        self.assertEqual(checkpoint_for_iteration(Path("checkpoints/pig"), 4), Path("checkpoints/pig/iter_004"))

    def test_build_iteration_commands_uses_previous_checkpoint_for_rollout_and_next_for_update(self):
        commands = build_iteration_commands(
            iteration=1,
            input_path=Path("data/ppo_train.jsonl"),
            rollout_dir=Path("data/rollouts"),
            verl_dir=Path("data/verl"),
            checkpoint_root=Path("checkpoints/pig"),
            initial_model_path=Path("models/Qwen2.5-7B-Instruct"),
            oracle_model_path=Path("models/Qwen2.5-72B-Instruct"),
            limit=8,
            max_turns=5,
            reward_mode="shaped",
            policy_state_mode="none",
            reward_evidence_scope="all",
            allow_stop=False,
            min_stop_turn=5,
            train_batch_size=1,
            train_epochs=1,
            learning_rate=1e-6,
            clip_range=0.2,
            kl_coef=0.02,
            train_advantage_mode="normalized",
            train_min_reward_score=None,
            train_max_reward_score=None,
            device="cuda:0",
            torch_dtype="bfloat16",
            gradient_checkpointing=True,
            resume=True,
        )

        joined = "\n".join(" ".join(command) for command in commands)
        self.assertIn("--iteration 1", joined)
        self.assertIn("--model-path checkpoints/pig/iter_001", joined)
        self.assertIn("--output-dir checkpoints/pig/iter_002", joined)
        self.assertIn("--output data/verl/iter_001_train.parquet", joined)
        self.assertIn("--reward-mode shaped", joined)
        self.assertIn("--policy-state-mode none", joined)
        self.assertIn("--reward-evidence-scope all", joined)
        self.assertIn("--advantage-mode normalized", joined)
        self.assertIn("--resume", joined)

    def test_build_iteration_commands_can_override_current_model_for_branch_start(self):
        commands = build_iteration_commands(
            iteration=5,
            input_path=Path("data/ppo_train.jsonl"),
            rollout_dir=Path("data/rollouts_shaped_256"),
            verl_dir=Path("data/verl_shaped_256"),
            checkpoint_root=Path("checkpoints/pig_qwen7b_shaped_256"),
            initial_model_path=Path("models/Qwen2.5-7B-Instruct"),
            oracle_model_path=Path("models/Qwen2.5-72B-Instruct"),
            limit=256,
            max_turns=5,
            reward_mode="shaped",
            policy_state_mode="covered-evidence",
            reward_evidence_scope="profile",
            allow_stop=True,
            min_stop_turn=5,
            train_batch_size=1,
            train_epochs=1,
            learning_rate=2e-7,
            clip_range=0.2,
            kl_coef=0.02,
            train_advantage_mode="raw",
            train_min_reward_score=1.0,
            train_max_reward_score=None,
            device="cuda:0",
            torch_dtype="bfloat16",
            gradient_checkpointing=True,
            resume=True,
            current_model_path=Path("checkpoints/pig_qwen7b_serial/iter_005"),
        )

        joined = "\n".join(" ".join(command) for command in commands)
        self.assertIn("--iteration 5", joined)
        self.assertIn("--model-path checkpoints/pig_qwen7b_serial/iter_005", joined)
        self.assertIn("--output-dir checkpoints/pig_qwen7b_shaped_256/iter_006", joined)
        self.assertIn("--output data/verl_shaped_256/iter_005_train.parquet", joined)
        self.assertIn("--policy-state-mode covered-evidence", joined)
        self.assertIn("--reward-evidence-scope profile", joined)
        self.assertIn("--allow-stop", joined)
        self.assertIn("--min-stop-turn 5", joined)
        self.assertIn("--advantage-mode raw", joined)
        self.assertIn("--min-reward-score 1.0", joined)


if __name__ == "__main__":
    unittest.main()
