import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.generate_rollout_batch import generate_rollout_batch, load_existing_ids, make_output_path, parse_max_memory_json, set_generation_seed, write_checkpointed_trajectory


class GenerateRolloutBatchTest(unittest.TestCase):
    def test_make_output_path_uses_iteration_number(self):
        path = make_output_path(Path("data/rollouts"), iteration=3)

        self.assertEqual(path, Path("data/rollouts/iter_003.jsonl"))

    def test_write_checkpointed_trajectory_appends_jsonl_and_loads_existing_ids(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "iter_000.jsonl"
            write_checkpointed_trajectory(output, {"id": "edu_000001", "reward_sum": 1})
            write_checkpointed_trajectory(output, {"id": "edu_000002", "reward_sum": 2})

            self.assertEqual(load_existing_ids(output), {"edu_000001", "edu_000002"})
            self.assertEqual(len(output.read_text(encoding="utf-8").strip().splitlines()), 2)

    def test_load_existing_ids_returns_empty_set_for_missing_file(self):
        self.assertEqual(load_existing_ids(Path("/tmp/does_not_exist_rollout.jsonl")), set())

    def test_set_generation_seed_makes_python_random_deterministic(self):
        set_generation_seed(123)
        first = random.random()
        set_generation_seed(123)
        second = random.random()

        self.assertEqual(first, second)

    def test_generate_rollout_batch_records_generation_seed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_path = root / "input.jsonl"
            input_path.write_text(
                json.dumps(
                    {
                        "id": "edu_1",
                        "visible": {"objective": "学英语", "user_input": "怎么学？"},
                        "evidence_items": [
                            {"index": 0, "kind": "profile_field", "key": "learning_goal", "text": "通过考试"}
                        ],
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            args = SimpleNamespace(
                input=input_path,
                limit=1,
                output_dir=root / "rollouts",
                iteration=3,
                resume=False,
                policy="mock",
                model_path=Path("models/Qwen2.5-7B-Instruct"),
                device_map="auto",
                policy_max_new_tokens=96,
                policy_temperature=0.7,
                policy_top_p=0.9,
                oracle="echo",
                api_config=Path("config/api_config.json"),
                retries=2,
                oracle_model_path=Path("models/Qwen2.5-72B-Instruct"),
                oracle_device_map="auto",
                oracle_max_new_tokens=192,
                oracle_temperature=0.0,
                oracle_top_p=0.9,
                oracle_max_memory_json=None,
                max_turns=1,
                reward_mode="shaped-v2",
                reward_evidence_scope="all",
                policy_state_mode="none",
                allow_stop=False,
                min_stop_turn=5,
                seed=20260529,
            )

            output = generate_rollout_batch(args)
            record = json.loads(output.read_text(encoding="utf-8").strip())

            self.assertEqual(record["generation_seed"], 20260529)


    def test_parse_max_memory_json_converts_numeric_device_keys(self):
        parsed = parse_max_memory_json('{"0": "120GiB", "1": "120GiB", "2": "0GiB", "cpu": "64GiB"}')

        self.assertEqual(parsed, {0: "120GiB", 1: "120GiB", 2: "0GiB", "cpu": "64GiB"})

    def test_parse_max_memory_json_rejects_non_object_json(self):
        with self.assertRaises(ValueError):
            parse_max_memory_json('["120GiB"]')


if __name__ == "__main__":
    unittest.main()
