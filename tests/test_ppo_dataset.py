import unittest

from scripts.build_ppo_dataset import (
    build_policy_prompt,
    build_ppo_record,
    build_ppo_records,
    format_evidence_slot_state,
    format_stop_instruction,
    evidence_slot_label,
)


def sample_task():
    return {
        "id": "edu_000001",
        "task_type": "skill_learning",
        "domain": "programming",
        "difficulty": "beginner",
        "o": "为学习者制定个性化 Python 入门学习计划。",
        "i": "我想学 Python，但不知道怎么开始。",
        "p": "大一学生；有一点 C 语言基础；每周 6 小时。",
        "s": "输出应包含阶段性学习目标、每周学习安排。",
        "profile_fields": {
            "learner_background": "大一学生",
            "prior_knowledge": "有一点 C 语言基础",
            "time_budget": "每周 6 小时",
        },
        "output_requirements": ["包含阶段性学习目标", "包含每周学习安排"],
        "metadata": {"language": "zh", "source": "synthetic", "split": "train"},
    }


class PpoDatasetTest(unittest.TestCase):
    def test_policy_prompt_contains_visible_context_and_not_hidden_evidence(self):
        prompt = build_policy_prompt(sample_task()["o"], sample_task()["i"], history=[])

        self.assertIn("为学习者制定个性化 Python 入门学习计划", prompt)
        self.assertIn("我想学 Python", prompt)
        self.assertIn("只提出一个", prompt)
        self.assertIn("不要追问用户已经回答过的内容", prompt)
        self.assertIn("尚未覆盖", prompt)
        self.assertNotIn("大一学生", prompt)
        self.assertNotIn("有一点 C 语言基础", prompt)
        self.assertNotIn("阶段性学习目标", prompt)

    def test_policy_prompt_includes_dialogue_history_without_hidden_source_labels(self):
        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=[{"question": "你每周能学多久？", "answer": "每周 6 小时。"}],
        )

        self.assertIn("你每周能学多久？", prompt)
        self.assertIn("每周 6 小时", prompt)
        self.assertNotIn("evidence", prompt.lower())


    def test_policy_prompt_can_include_covered_evidence_slot_state_without_hidden_values(self):
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "time_budget", "text": "每周 6 小时"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "有一点 C 语言基础"},
        ]

        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=[{"question": "你每周能学多久？", "answer": "每周 6 小时。"}],
            evidence_items=evidence_items,
            covered_evidence_indices={0},
        )

        self.assertIn("已覆盖信息槽：可投入时间", prompt)
        self.assertIn("可优先考虑仍未明确的通用类别", prompt)
        self.assertIn("避开已覆盖信息槽", prompt)
        self.assertNotIn("尚未覆盖信息槽：已有基础", prompt)
        self.assertNotIn("有一点 C 语言基础", prompt)

    def test_format_evidence_slot_state_deduplicates_labels(self):
        state = format_evidence_slot_state(
            [
                {"index": 0, "kind": "profile_field", "key": "time_budget", "text": "每天1小时"},
                {"index": 1, "kind": "profile_field", "key": "time_budget", "text": "周末2小时"},
                {"index": 2, "kind": "output_requirement", "key": "requirement_0", "text": "包含计划"},
            ],
            covered_evidence_indices={0, 1},
        )

        self.assertIn("已覆盖信息槽：可投入时间", state)
        self.assertIn("输出偏好", state)
        self.assertNotIn("尚未覆盖信息槽：输出要求1", state)


    def test_format_evidence_slot_state_v2_removes_covered_labels_from_suggestions(self):
        state = format_evidence_slot_state(
            [
                {"index": 0, "kind": "profile_field", "key": "time_budget", "text": "每天1小时"},
                {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "零基础"},
                {"index": 2, "kind": "profile_field", "key": "learning_goal", "text": "通过考试"},
            ],
            covered_evidence_indices={0, 1},
            state_mode="covered-evidence-v2",
        )

        self.assertIn("已覆盖信息槽：可投入时间、已有基础", state)
        suggestion_line = next(line for line in state.splitlines() if line.startswith("可优先考虑仍未明确"))
        self.assertNotIn("可投入时间", suggestion_line)
        self.assertNotIn("已有基础", suggestion_line)
        self.assertIn("学习目标", suggestion_line)
        self.assertIn("最终方案内容/成果形式/评估方式", suggestion_line)

    def test_policy_prompt_v2_adds_late_turn_low_value_guard(self):
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "time_budget", "text": "每天1小时"},
            {"index": 1, "kind": "profile_field", "key": "learning_preference", "text": "App"},
        ]
        history = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
            {"question": "q3", "answer": "a3"},
        ]

        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=history,
            evidence_items=evidence_items,
            covered_evidence_indices={0, 1},
            state_mode="covered-evidence-v2",
        )

        self.assertIn("不要转向低价值的资源、社群或泛兴趣问题", prompt)

    def test_policy_prompt_v3_lists_uncovered_output_preference_labels_without_hidden_values(self):
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "time_budget", "text": "每天1小时"},
            {"index": 1, "kind": "profile_field", "key": "prior_knowledge", "text": "零基础"},
            {"index": 2, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
            {"index": 3, "kind": "askable_output_preference", "key": "evaluation_preference", "text": "希望包含自测标准。"},
        ]

        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=[
                {"question": "你每天能学多久？", "answer": "每天1小时。"},
                {"question": "你有没有基础？", "answer": "零基础。"},
                {"question": "q3", "answer": "a3"},
            ],
            evidence_items=evidence_items,
            covered_evidence_indices={0, 1},
            state_mode="covered-evidence-v3",
        )

        self.assertIn("仍未覆盖的输出偏好类别：输出形式、评价/自测标准", prompt)
        self.assertIn("不要转向低价值的资源、社群或泛兴趣问题", prompt)
        self.assertNotIn("希望包含自测标准", prompt)

    def test_policy_prompt_v4_lists_covered_and_uncovered_output_preferences(self):
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "learning_goal", "text": "想找工作"},
            {"index": 1, "kind": "profile_field", "key": "learning_preference", "text": "偏好视频学习"},
            {"index": 2, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
            {"index": 3, "kind": "askable_output_preference", "key": "evaluation_preference", "text": "希望包含自测标准。"},
            {"index": 4, "kind": "askable_output_preference", "key": "plan_granularity", "text": "希望按周拆解。"},
        ]

        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=[
                {"question": "你的目标是什么？", "answer": "想找工作。"},
                {"question": "你偏好怎么学？", "answer": "偏好视频学习。"},
                {"question": "输出形式希望怎样？", "answer": "希望用表格呈现。"},
            ],
            evidence_items=evidence_items,
            covered_evidence_indices={0, 1, 2},
            state_mode="covered-evidence-v4",
        )

        self.assertIn("已覆盖的学习者信息槽：学习目标、学习偏好", prompt)
        self.assertIn("已覆盖的输出偏好类别：输出形式", prompt)
        self.assertIn("仍未覆盖的输出偏好类别：评价/自测标准、方案粒度", prompt)
        self.assertIn("如果学习目标或学习偏好已覆盖", prompt)
        self.assertIn("直接围绕输出形式、方案粒度、评价标准或交付物验收方式提问", prompt)
        self.assertNotIn("希望包含自测标准", prompt)
        self.assertNotIn("希望按周拆解", prompt)

    def test_policy_prompt_v4b_disambiguates_output_preferences_from_media_and_platforms(self):
        evidence_items = [
            {"index": 0, "kind": "profile_field", "key": "learning_preference", "text": "偏好视频学习"},
            {"index": 1, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现。"},
            {"index": 2, "kind": "askable_output_preference", "key": "deliverable_preference", "text": "希望明确交付物和验收标准。"},
        ]

        prompt = build_policy_prompt(
            sample_task()["o"],
            sample_task()["i"],
            history=[{"question": "你偏好怎么学？", "answer": "偏好视频学习。"}],
            evidence_items=evidence_items,
            covered_evidence_indices={0},
            state_mode="covered-evidence-v4b",
        )

        self.assertIn("仍未覆盖的输出偏好类别：输出形式、交付物形式/验收标准", prompt)
        self.assertIn("输出形式指最终方案如何呈现", prompt)
        self.assertIn("不是学习材料媒介、工具平台、纸质/电子资料或发布渠道", prompt)
        self.assertIn("不要询问社交媒体发布、目标受众、代码托管平台或纸质/电子材料偏好", prompt)
        self.assertNotIn("希望明确交付物", prompt)

    def test_policy_prompt_default_does_not_include_stop_instruction(self):
        prompt = build_policy_prompt(sample_task()["o"], sample_task()["i"], history=[])

        self.assertNotIn("停止提问", prompt)

    def test_policy_prompt_allow_stop_omits_stop_instruction_before_min_stop_turn(self):
        prompt = build_policy_prompt(sample_task()["o"], sample_task()["i"], history=[], allow_stop=True)

        self.assertNotIn("停止规则", prompt)
        self.assertNotIn("停止提问", prompt)

    def test_policy_prompt_allow_stop_permits_stop_at_min_stop_turn(self):
        history = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
            {"question": "q3", "answer": "a3"},
        ]

        prompt = build_policy_prompt(sample_task()["o"], sample_task()["i"], history=history, allow_stop=True, min_stop_turn=4)

        self.assertIn("如果已有信息已经足够", prompt)
        self.assertIn("请只输出“停止提问”", prompt)

    def test_format_stop_instruction_is_empty_when_disabled(self):
        self.assertEqual(format_stop_instruction([], allow_stop=False), "")


    def test_evidence_slot_label_names_askable_output_preferences(self):
        self.assertEqual(
            evidence_slot_label({"kind": "askable_output_preference", "key": "plan_granularity"}),
            "方案粒度",
        )
        self.assertEqual(
            evidence_slot_label({"kind": "askable_output_preference", "key": "deliverable_preference"}),
            "交付物形式/验收标准",
        )

    def test_build_ppo_record_can_use_askable_output_evidence_mode(self):
        task = sample_task()
        task["askable_output_preferences"] = [
            {"key": "format_preference", "text": "希望用表格呈现。"},
        ]

        record = build_ppo_record(task, output_evidence_mode="askable")
        output_items = [item for item in record["evidence_items"] if item["kind"] != "profile_field"]

        self.assertEqual(len(output_items), 1)
        self.assertEqual(output_items[0]["kind"], "askable_output_preference")
        self.assertEqual(output_items[0]["key"], "format_preference")

    def test_build_ppo_record_preserves_hidden_for_reward_but_prompt_excludes_it(self):
        record = build_ppo_record(sample_task())

        self.assertEqual(record["id"], "edu_000001")
        self.assertEqual(record["split"], "train")
        self.assertEqual(record["visible"]["objective"], sample_task()["o"])
        self.assertEqual(record["hidden"]["profile"], sample_task()["p"])
        self.assertTrue(record["evidence_items"])
        self.assertNotIn("大一学生", record["initial_policy_prompt"])

    def test_build_ppo_record_can_use_profile_subslots(self):
        task = sample_task()
        task["profile_fields"] = {"constraints": "害怕背单词，容易放弃"}
        task["output_requirements"] = []

        record = build_ppo_record(task, profile_granularity="subslot")

        self.assertEqual([item["text"] for item in record["evidence_items"]], ["害怕背单词", "容易放弃"])
        self.assertTrue(all(item.get("parent_key") == "constraints" for item in record["evidence_items"]))

    def test_build_ppo_records_filters_by_split_and_limit(self):
        train_task = sample_task()
        dev_task = sample_task()
        dev_task["id"] = "edu_000002"
        dev_task["metadata"] = {"language": "zh", "source": "synthetic", "split": "dev"}

        records = build_ppo_records([train_task, dev_task], split="dev", limit=1)

        self.assertEqual([record["id"] for record in records], ["edu_000002"])
        self.assertEqual(records[0]["split"], "dev")


if __name__ == "__main__":
    unittest.main()
