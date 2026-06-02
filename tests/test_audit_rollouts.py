import unittest

from scripts.audit_rollouts import audit_rollout_records


def sample_env():
    return {
        "id": "edu_000001",
        "evidence_items": [
            {"index": 0, "kind": "profile_field", "key": "prior_knowledge", "text": "有 Python 基础"},
            {"index": 1, "kind": "profile_field", "key": "learning_goal", "text": "做数据分析项目"},
            {"index": 2, "kind": "output_requirement", "key": "requirement_0", "text": "包含阶段计划"},
            {"index": 3, "kind": "askable_output_preference", "key": "format_preference", "text": "希望用表格呈现"},
        ],
    }


class AuditRolloutsTest(unittest.TestCase):
    def test_audit_counts_turn_categories_and_coverage_from_joined_environment(self):
        records = [
            {
                "id": "edu_000001",
                "turns": [
                    {
                        "turn": 1,
                        "prompt": "已覆盖信息槽：无\n下一轮问题必须避开已覆盖信息槽。可优先考虑仍未明确的通用类别：已有基础、学习目标、输出偏好。",
                        "raw_evidence_indices": [0],
                        "evidence_indices": [0],
                        "new_evidence_indices": [0],
                        "repeated_evidence_indices": [],
                    },
                    {
                        "turn": 2,
                        "prompt": "已覆盖信息槽：已有基础\n下一轮问题必须避开已覆盖信息槽。可优先考虑仍未明确的通用类别：已有基础、学习目标、输出偏好。",
                        "raw_evidence_indices": [0, 1],
                        "evidence_indices": [0, 1],
                        "new_evidence_indices": [1],
                        "repeated_evidence_indices": [0],
                        "oracle_fallback": True,
                    },
                    {
                        "turn": 4,
                        "prompt": "已覆盖信息槽：已有基础、学习目标\n可优先考虑仍未明确的通用类别：输出偏好。",
                        "raw_evidence_indices": [0],
                        "evidence_indices": [0],
                        "new_evidence_indices": [],
                        "repeated_evidence_indices": [0],
                    },
                    {
                        "turn": 5,
                        "prompt": "已覆盖信息槽：已有基础、学习目标\n可优先考虑仍未明确的通用类别：输出偏好。",
                        "raw_evidence_indices": [],
                        "evidence_indices": [],
                        "new_evidence_indices": [],
                        "repeated_evidence_indices": [],
                    },
                ],
            }
        ]

        audit = audit_rollout_records(records, [sample_env()])

        self.assertEqual(audit["records"], 1)
        self.assertEqual(audit["total_turns"], 4)
        self.assertEqual(audit["oracle_fallback_turns"], 1)
        self.assertEqual(audit["prompt_overlap_turns"], 1)
        self.assertEqual(audit["turn_category_counts"][1]["clean_new"], 1)
        self.assertEqual(audit["turn_category_counts"][2]["mixed_new_repeated"], 1)
        self.assertEqual(audit["turn_category_counts"][4]["repeat_only"], 1)
        self.assertEqual(audit["turn_category_counts"][5]["no_evidence"], 1)
        self.assertEqual(audit["late_turn_negative_turns"], 2)
        self.assertEqual(audit["late_repeat_only_turns"], 1)
        self.assertEqual(audit["late_no_evidence_turns"], 1)
        self.assertEqual(audit["profile_hits"], 2)
        self.assertEqual(audit["profile_total"], 2)
        self.assertEqual(audit["output_hits"], 0)
        self.assertEqual(audit["output_total"], 2)
        self.assertEqual(audit["askable_output_preference_hits"], 0)
        self.assertEqual(audit["askable_output_preference_total"], 1)
        self.assertEqual(audit["legacy_output_requirement_hits"], 0)
        self.assertEqual(audit["legacy_output_requirement_total"], 1)
        self.assertAlmostEqual(audit["profile_coverage"], 1.0)
        self.assertAlmostEqual(audit["output_coverage"], 0.0)
        self.assertAlmostEqual(audit["askable_output_preference_coverage"], 0.0)
        self.assertAlmostEqual(audit["legacy_output_requirement_coverage"], 0.0)
        self.assertEqual(audit["repeated_slot_counts"]["已有基础"], 2)

    def test_audit_reports_missing_environment_records(self):
        audit = audit_rollout_records([{"id": "missing", "turns": []}], [sample_env()])

        self.assertEqual(audit["records"], 1)
        self.assertEqual(audit["missing_environment_ids"], ["missing"])


if __name__ == "__main__":
    unittest.main()
