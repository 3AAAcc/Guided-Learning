# Education DOLOMITES-Style Dataset Schema

This dataset contains first-stage education-domain tasks inspired by the DOLOMITES task structure. Each record keeps the core four fields `o`, `p`, `i`, and `s`, and adds structured helper fields for validation and future proactive-information-gathering experiments.

## Visibility

In later proactive-information-gathering experiments:

- Visible information: `o` and `i`
- Hidden information: `p` and `s`
- Structured helper fields: `profile_fields` and `output_requirements`

The first-stage dataset does not include simulated dialogues, rewards, or final answers.

## JSONL Format

Each line in `data/tasks.jsonl` is one UTF-8 JSON object.

```json
{
  "id": "edu_000001",
  "task_type": "skill_learning",
  "domain": "programming",
  "difficulty": "beginner",
  "o": "为学习者制定个性化 Python 入门学习计划。",
  "i": "我想学 Python，但不知道怎么开始。",
  "p": "学习者是大一学生，有一点 C 语言基础，每周可学习 6 小时，目标是在 8 周内完成一个数据分析课程项目，偏好项目式学习，容易在纯语法学习中失去兴趣。",
  "s": "输出应包含阶段性学习目标、每周学习安排、核心知识点、练习任务、项目建议、进度检查点，以及根据学习者基础和时间预算进行难度适配的说明。",
  "profile_fields": {
    "learner_background": "大一学生，有一点 C 语言基础",
    "prior_knowledge": "了解基础变量、循环和函数，但没有 Python 经验",
    "learning_goal": "8 周内完成一个数据分析课程项目",
    "time_budget": "每周 6 小时",
    "constraints": "容易在纯语法学习中失去兴趣",
    "learning_preference": "偏好项目式学习",
    "assessment_context": "需要能完成课程项目并展示基本数据分析能力"
  },
  "output_requirements": [
    "包含阶段性学习目标",
    "包含每周学习安排",
    "列出核心知识点",
    "设计练习任务",
    "给出项目建议",
    "设置进度检查点",
    "说明难度适配方式"
  ],
  "metadata": {
    "language": "zh",
    "source": "synthetic",
    "split": "train"
  }
}
```

## Required Fields

| Field | Type | Required | Description |
| --- | --- | --- | --- |
| `id` | string | yes | Stable identifier in the form `edu_000001`. |
| `task_type` | string | yes | One of `skill_learning`, `exam_preparation`, `project_based`, `diagnosis_remediation`. |
| `domain` | string | yes | Subject or educational domain as an English snake_case slug, such as `mathematics`, `language_learning`, or `programming`. |
| `difficulty` | string | yes | One of `beginner`, `intermediate`, `advanced`. |
| `o` | string | yes | Task objective. Later visible to the assistant. |
| `i` | string | yes | Explicit underspecified user request. Later visible to the assistant. |
| `p` | string | yes | Hidden learner profile and context. Later hidden from the assistant. |
| `s` | string | yes | Hidden output specification. Later hidden from the assistant. |
| `profile_fields` | object | yes | Structured decomposition of `p`. |
| `output_requirements` | array[string] | yes | Checklist decomposition of `s`. |
| `metadata` | object | yes | Bookkeeping fields. |

## `profile_fields`

Each record should contain at least five non-empty learner-profile dimensions. The generator uses these keys:

- `learner_background`
- `prior_knowledge`
- `learning_goal`
- `time_budget`
- `constraints`
- `learning_preference`
- `assessment_context`

## `metadata`

Required metadata keys:

- `language`: `zh`
- `source`: `synthetic`
- `split`: one of `train`, `dev`, `test`

## Expected Distribution

| Task type | Count |
| --- | ---: |
| `skill_learning` | 200 |
| `exam_preparation` | 100 |
| `project_based` | 100 |
| `diagnosis_remediation` | 100 |

Expected split:

| Split | Count |
| --- | ---: |
| `train` | 400 |
| `dev` | 50 |
| `test` | 50 |
