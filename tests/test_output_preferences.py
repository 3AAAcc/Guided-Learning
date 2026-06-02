import unittest

from scripts.output_preferences import derive_askable_output_preferences, normalize_askable_output_preferences


class OutputPreferencesTest(unittest.TestCase):
    def test_normalize_explicit_string_and_object_preferences(self):
        raw = [
            "希望计划按周展示。",
            {"key": "format_preference", "text": "希望用表格呈现。"},
            {"key": "bad", "text": ""},
            3,
        ]

        self.assertEqual(
            normalize_askable_output_preferences(raw),
            [
                {"key": "preference_0", "text": "希望计划按周展示。"},
                {"key": "format_preference", "text": "希望用表格呈现。"},
            ],
        )

    def test_derives_project_deliverable_preference(self):
        task = {
            "task_type": "project_based",
            "profile_fields": {"learning_preference": "喜欢边做边学"},
            "output_requirements": ["输出应包含项目里程碑", "输出应包含验收标准"],
        }

        prefs = derive_askable_output_preferences(task)
        texts = [item["text"] for item in prefs]

        self.assertIn("希望先明确项目最终交付物形式和验收标准。", texts)
        self.assertGreaterEqual(len(prefs), 4)


if __name__ == "__main__":
    unittest.main()
