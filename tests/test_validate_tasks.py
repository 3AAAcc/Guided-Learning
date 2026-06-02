import unittest

from scripts.validate_tasks import validate_records


def valid_record(record_id="edu_000001", task_type="skill_learning", split="train"):
    return {
        "id": record_id,
        "task_type": task_type,
        "domain": "programming",
        "difficulty": "beginner",
        "o": "为学习者制定个性化 Python 入门学习计划。",
        "i": "我想学 Python，但不知道怎么开始。",
        "p": (
            "学习者是大一学生，有一点 C 语言基础，了解基础变量和循环，"
            "目标是在 8 周内完成一个数据分析课程项目，每周可学习 6 小时，"
            "偏好项目式学习，容易在纯语法学习中失去兴趣，需要能展示基本数据分析能力。"
        ),
        "s": (
            "输出应包含阶段性学习目标、每周学习安排、核心知识点、练习任务、"
            "项目建议、进度检查点和难度适配方式。"
        ),
        "profile_fields": {
            "learner_background": "大一学生，有一点 C 语言基础",
            "prior_knowledge": "了解基础变量和循环",
            "learning_goal": "目标是在 8 周内完成一个数据分析课程项目",
            "time_budget": "每周可学习 6 小时",
            "constraints": "容易在纯语法学习中失去兴趣",
            "learning_preference": "偏好项目式学习",
            "assessment_context": "需要能展示基本数据分析能力",
        },
        "output_requirements": [
            "包含阶段性学习目标",
            "包含每周学习安排",
            "包含核心知识点",
            "包含练习任务",
            "包含项目建议",
            "包含进度检查点",
            "包含难度适配方式",
        ],
        "metadata": {"language": "zh", "source": "synthetic", "split": split},
    }


class ValidateTasksTest(unittest.TestCase):
    def test_valid_record_passes_without_strict_counts(self):
        errors = validate_records([valid_record()], strict_counts=False)
        self.assertEqual(errors, [])

    def test_missing_required_field_fails(self):
        record = valid_record()
        del record["profile_fields"]
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("missing fields" in error for error in errors))

    def test_profile_field_must_be_reflected_in_p(self):
        record = valid_record()
        record["profile_fields"]["time_budget"] = "每天学习 10 小时"
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("profile_fields.time_budget" in error for error in errors))

    def test_user_input_cannot_leak_multiple_hidden_fields(self):
        record = valid_record()
        record["i"] = "我是大一学生，有一点 C 语言基础，每周可学习 6 小时，想学 Python。"
        errors = validate_records([record], strict_counts=False)
        self.assertTrue(any("leak multiple hidden profile fields" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
