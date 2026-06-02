import unittest

from scripts.rollout_qwen_episode import MockPolicy, QwenPolicy, is_stop_action, rollout_episode


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token_id = 9

    def __call__(self, text, return_tensors=None):
        self.last_text = text
        return FakeInputs({"input_ids": [[1, 2, 3]]})

    def decode(self, tokens, skip_special_tokens=True):
        return "请问你每周能投入多少学习时间？\n不要输出最终方案。"


class FakeModel:
    device = "cpu"

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return [[1, 2, 3, 4, 5]]


def sample_env():
    return {
        "id": "edu_000001",
        "split": "dev",
        "visible": {
            "objective": "为学习者制定个性化 Python 入门学习计划。",
            "user_input": "我想学 Python，但不知道怎么开始。",
        },
        "hidden": {
            "profile": "大一学生；有一点 C 语言基础；每周 6 小时。",
            "output_spec": "输出应包含阶段性学习目标。",
        },
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "learner_background", "text": "大一学生"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "有一点 C 语言基础"},
            {"index": 2, "kind": "profile_field", "key": "time_budget", "text": "每周 6 小时"},
            {"index": 3, "kind": "output_requirement", "key": "requirement_0", "text": "包含阶段性学习目标"},
        ],
        "turn_budget": 5,
    }


class RolloutEpisodeTest(unittest.TestCase):
    def test_rollout_episode_records_policy_questions_oracle_answers_and_rewards(self):
        policy = MockPolicy([
            "你是什么身份？",
            "你有什么编程基础？",
            "你每周能学多久？",
        ])

        def fake_oracle(env, question, history):
            if "身份" in question:
                return {"answer": "我是大一学生。", "evidence_indices": [0]}
            if "编程基础" in question:
                return {"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}
            return {"answer": "每周 6 小时。", "evidence_indices": [2]}

        trajectory = rollout_episode(sample_env(), policy=policy, oracle_fn=fake_oracle, max_turns=3)

        self.assertEqual(trajectory["id"], "edu_000001")
        self.assertEqual(len(trajectory["turns"]), 3)
        self.assertEqual([turn["reward"] for turn in trajectory["turns"]], [1, 1, 1])
        self.assertEqual(trajectory["reward_sum"], 3)
        self.assertEqual(trajectory["covered_evidence_indices"], [0, 1, 2])
        self.assertIn("已有对话", trajectory["turns"][1]["prompt"])
        self.assertIn("我是大一学生", trajectory["turns"][1]["prompt"])

    def test_rollout_episode_repeated_evidence_gets_zero_second_reward(self):
        policy = MockPolicy(["你的基础是什么？", "再说说你的基础？"])

        def fake_oracle(env, question, history):
            return {"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(sample_env(), policy=policy, oracle_fn=fake_oracle, max_turns=2)

        self.assertEqual([turn["reward"] for turn in trajectory["turns"]], [1, 0])
        self.assertEqual(trajectory["reward_sum"], 1)
        self.assertEqual(trajectory["covered_evidence_indices"], [1])

    def test_rollout_episode_shaped_reward_penalizes_repeated_evidence(self):
        policy = MockPolicy(["你的基础是什么？", "再说说你的基础？"])

        def fake_oracle(env, question, history):
            return {"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(sample_env(), policy=policy, oracle_fn=fake_oracle, max_turns=2, reward_mode="shaped")

        self.assertEqual([turn["binary_reward"] for turn in trajectory["turns"]], [1, 0])
        self.assertEqual([turn["reward"] for turn in trajectory["turns"]], [1.0, -0.2])
        self.assertAlmostEqual(trajectory["reward_sum"], 0.8)
        self.assertEqual(trajectory["binary_reward_sum"], 1)
        self.assertEqual(trajectory["reward_mode"], "shaped")


    def test_rollout_episode_can_add_covered_evidence_state_to_later_prompts(self):
        captured_prompts = []

        class CapturingPolicy(MockPolicy):
            def generate_question(self, prompt, history, env):
                captured_prompts.append(prompt)
                return super().generate_question(prompt, history, env)

        policy = CapturingPolicy(["你每周能学多久？", "你有什么编程基础？"])

        def fake_oracle(env, question, history):
            if "多久" in question:
                return {"answer": "每周 6 小时。", "evidence_indices": [2]}
            return {"answer": "有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(
            sample_env(),
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=2,
            policy_state_mode="covered-evidence",
        )

        self.assertEqual(trajectory["policy_state_mode"], "covered-evidence")
        self.assertIn("已覆盖信息槽：无", captured_prompts[0])
        self.assertIn("通用类别", captured_prompts[0])
        self.assertIn("已覆盖信息槽：可投入时间", captured_prompts[1])
        self.assertNotIn("尚未覆盖信息槽：学习者背景/身份、已有基础", captured_prompts[1])


    def test_rollout_episode_accepts_covered_evidence_v2_state_mode(self):
        captured_prompts = []

        class CapturingPolicy(MockPolicy):
            def generate_question(self, prompt, history, env):
                captured_prompts.append(prompt)
                return super().generate_question(prompt, history, env)

        policy = CapturingPolicy(["你每周能学多久？", "你有什么编程基础？"])

        def fake_oracle(env, question, history):
            if "多久" in question:
                return {"answer": "每周 6 小时。", "evidence_indices": [2]}
            return {"answer": "有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(
            sample_env(),
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=2,
            policy_state_mode="covered-evidence-v2",
        )

        self.assertEqual(trajectory["policy_state_mode"], "covered-evidence-v2")
        self.assertIn("最终方案内容/成果形式/评估方式", captured_prompts[1])
        suggestion_line = next(line for line in captured_prompts[1].splitlines() if line.startswith("可优先考虑仍未明确"))
        self.assertNotIn("可投入时间", suggestion_line)


    def test_rollout_episode_accepts_covered_evidence_v3_state_mode(self):
        env = sample_env()
        env["evidence_items"] = [
            *env["evidence_items"][:3],
            {"index": 3, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
        ]
        captured_prompts = []

        class CapturingPolicy(MockPolicy):
            def generate_question(self, prompt, history, env):
                captured_prompts.append(prompt)
                return super().generate_question(prompt, history, env)

        policy = CapturingPolicy(["你每周能学多久？", "你有什么编程基础？"])

        def fake_oracle(env, question, history):
            if "多久" in question:
                return {"answer": "每周 6 小时。", "evidence_indices": [2]}
            return {"answer": "有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(
            env,
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=2,
            policy_state_mode="covered-evidence-v3",
        )

        self.assertEqual(trajectory["policy_state_mode"], "covered-evidence-v3")
        self.assertIn("仍未覆盖的输出偏好类别：输出形式", captured_prompts[1])
        self.assertNotIn("希望用表格呈现", captured_prompts[1])


    def test_rollout_episode_accepts_covered_evidence_v4_state_mode(self):
        env = sample_env()
        env["evidence_items"] = [
            *env["evidence_items"][:3],
            {"index": 3, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格。"},
        ]
        policy = MockPolicy(["你希望最终方案采用什么输出形式？"])

        def fake_oracle(env, question, history):
            return {"answer": "希望用表格。", "evidence_indices": [3]}

        trajectory = rollout_episode(
            env,
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=1,
            reward_mode="shaped",
            policy_state_mode="covered-evidence-v4",
        )

        self.assertEqual(trajectory["policy_state_mode"], "covered-evidence-v4")
        self.assertEqual(trajectory["turn_count"], 1)

    def test_rollout_episode_accepts_covered_evidence_v4b_state_mode(self):
        env = sample_env()
        env["evidence_items"] = [
            *env["evidence_items"][:3],
            {"index": 3, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格。"},
        ]
        captured_prompts = []

        class CapturingPolicy(MockPolicy):
            def generate_question(self, prompt, history, env):
                captured_prompts.append(prompt)
                return super().generate_question(prompt, history, env)

        policy = CapturingPolicy(["你希望最终方案采用什么输出形式？"])

        def fake_oracle(env, question, history):
            return {"answer": "希望用表格。", "evidence_indices": [3]}

        trajectory = rollout_episode(
            env,
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=1,
            reward_mode="shaped",
            policy_state_mode="covered-evidence-v4b",
        )

        self.assertEqual(trajectory["policy_state_mode"], "covered-evidence-v4b")
        self.assertIn("不是学习材料媒介", captured_prompts[0])

    def test_rollout_episode_profile_reward_scope_filters_output_requirement(self):
        policy = MockPolicy(["你希望最终方案包含哪些内容？", "你的基础是什么？"])

        def fake_oracle(env, question, history):
            if "最终方案" in question:
                return {"answer": "希望包含阶段性学习目标。", "evidence_indices": [3]}
            return {"answer": "我有一点 C 语言基础。", "evidence_indices": [1]}

        trajectory = rollout_episode(
            sample_env(),
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=2,
            reward_mode="shaped",
            reward_evidence_scope="profile",
        )

        self.assertEqual(trajectory["reward_evidence_scope"], "profile")
        self.assertEqual(trajectory["turns"][0]["raw_evidence_indices"], [3])
        self.assertEqual(trajectory["turns"][0]["evidence_indices"], [])
        self.assertEqual(trajectory["turns"][0]["reward"], -0.5)
        self.assertEqual(trajectory["turns"][1]["raw_evidence_indices"], [1])
        self.assertEqual(trajectory["turns"][1]["evidence_indices"], [1])
        self.assertEqual(trajectory["binary_reward_sum"], 1)
        self.assertEqual(trajectory["total_evidence_count"], 3)
        self.assertAlmostEqual(trajectory["unique_evidence_coverage"], 1 / 3)
        self.assertAlmostEqual(trajectory["profile_evidence_coverage"], 1 / 3)
        self.assertAlmostEqual(trajectory["output_evidence_coverage"], 1.0)


    def test_is_stop_action_accepts_only_short_stop_markers(self):
        self.assertTrue(is_stop_action("停止提问"))
        self.assertTrue(is_stop_action("STOP"))
        self.assertTrue(is_stop_action("不再提问"))
        self.assertFalse(is_stop_action("你是否希望停止当前课程学习？"))

    def test_rollout_episode_stops_by_policy_without_calling_oracle(self):
        policy = MockPolicy(["你每周能学多久？", "你有什么基础？", "你喜欢什么方式？", "停止提问"])
        oracle_calls = []

        def fake_oracle(env, question, history):
            oracle_calls.append(question)
            if "多久" in question:
                return {"answer": "每周 6 小时。", "evidence_indices": [2]}
            if "基础" in question:
                return {"answer": "有一点 C 语言基础。", "evidence_indices": [1]}
            return {"answer": "喜欢项目实践。", "evidence_indices": []}

        trajectory = rollout_episode(
            sample_env(),
            policy=policy,
            oracle_fn=fake_oracle,
            max_turns=5,
            reward_mode="shaped",
            allow_stop=True,
            min_stop_turn=4,
        )

        self.assertTrue(trajectory["stopped_by_policy"])
        self.assertEqual(trajectory["stop_turn"], 4)
        self.assertEqual(trajectory["stop_text"], "停止提问")
        self.assertEqual(len(trajectory["turns"]), 3)
        self.assertEqual(len(oracle_calls), 3)
        self.assertTrue(trajectory["stopped_early"])

    def test_rollout_episode_stops_when_policy_returns_blank_question(self):
        policy = MockPolicy(["你是什么身份？", ""])

        def fake_oracle(env, question, history):
            return {"answer": "我是大一学生。", "evidence_indices": [0]}

        trajectory = rollout_episode(sample_env(), policy=policy, oracle_fn=fake_oracle, max_turns=5)

        self.assertEqual(len(trajectory["turns"]), 1)
        self.assertTrue(trajectory["stopped_early"])

    def test_qwen_policy_generates_single_clean_question_with_fake_model(self):
        tokenizer = FakeTokenizer()
        model = FakeModel()
        policy = QwenPolicy(model=model, tokenizer=tokenizer, max_new_tokens=16)

        question = policy.generate_question("prompt text", history=[], env=sample_env())

        self.assertEqual(question, "请问你每周能投入多少学习时间？")
        self.assertIn("prompt text", tokenizer.last_text)
        self.assertEqual(model.kwargs["max_new_tokens"], 16)


if __name__ == "__main__":
    unittest.main()
