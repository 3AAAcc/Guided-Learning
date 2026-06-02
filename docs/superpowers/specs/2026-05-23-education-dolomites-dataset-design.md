# Education DOLOMITES-Style Dataset Design

Date: 2026-05-23

## 1. Goal

This project builds a first-stage education-domain dataset following the DOLOMITES-style task structure. The dataset is designed for later research on proactive information gathering in educational assistance: when a learner gives an underspecified request, a model should learn to ask for missing learner context before producing a personalized learning plan or tutoring strategy.

The first stage focuses only on base task data. It does not generate multi-turn dialogues, reinforcement rewards, or final model answers.

The first-stage deliverables are:

- `data/tasks.jsonl`
- `docs/schema.md`
- `README.md`

## 2. Scope

The dataset will contain 500 synthetic Chinese education tasks. Each task keeps the DOLOMITES-style four-part structure:

- `o`: task objective, visible to the model in later training
- `i`: explicit user input, visible to the model in later training
- `p`: hidden learner profile and task procedure information
- `s`: hidden output specification

The dataset also stores structured helper fields derived from the same underlying task blueprint. These fields make the dataset easier to inspect and prepare for later dialogue and reward generation.

Second-stage artifacts are intentionally out of scope for this design:

- `data/dialogues.jsonl`
- `data/rewards.jsonl`
- `data/final_answers.jsonl`

## 3. Task Type Distribution

The 500 tasks will be distributed across four education scenarios:

| Task type | Count | Description |
| --- | ---: | --- |
| `skill_learning` | 200 | Subject learning and skill acquisition, such as programming, mathematics, English, writing, statistics, and machine learning. |
| `exam_preparation` | 100 | Exam preparation, such as CET-4/CET-6, postgraduate entrance exams, finals, IELTS/TOEFL, and certification exams. |
| `project_based` | 100 | Project-driven learning, such as building a web app, completing an NLP project, preparing a portfolio, or finishing a course assignment. |
| `diagnosis_remediation` | 100 | Learning diagnosis and remediation, such as falling behind in calculus, weak reading comprehension, debugging difficulties, or persistent procrastination. |

## 4. Record Schema

Each line in `data/tasks.jsonl` is a JSON object with the following fields:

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

## 5. Field Definitions

`id`
: Unique stable identifier in the form `edu_000001`.

`task_type`
: One of `skill_learning`, `exam_preparation`, `project_based`, or `diagnosis_remediation`.

`domain`
: Education domain or subject area, such as `programming`, `mathematics`, `english`, `machine_learning`, `writing`, `data_analysis`, or `study_strategy`.

`difficulty`
: Learner/task difficulty level. Recommended values are `beginner`, `intermediate`, and `advanced`.

`o`
: The task objective. This should be relatively concise and task-oriented. It defines what kind of educational support the assistant should eventually provide.

`i`
: The explicit user request. This is the underspecified learner-facing prompt. It should be natural, varied, and incomplete enough that proactive information gathering would be useful.

`p`
: The hidden learner profile and procedure/context information. It should include the important unstated information needed for a high-quality response, such as prior knowledge, goals, time budget, constraints, learning preferences, and assessment context.

`s`
: The hidden output specification. It describes what a good educational response should include, such as phased goals, practice tasks, progress checks, difficulty adaptation, resource suggestions, or exam strategy.

`profile_fields`
: A structured decomposition of `p`. These fields are used for validation and for future dialogue/reward generation.

`output_requirements`
: A checklist decomposition of `s`. These requirements are used for validation and for future output-quality evaluation.

`metadata`
: Additional bookkeeping fields. The first version should include at least `language`, `source`, and `split`.

## 6. Generation Process

The generation process should use a two-step blueprint-first approach.

First, generate a task blueprint:

- task type
- domain
- difficulty
- learner identity/background
- prior knowledge
- learning goal
- time budget
- constraints
- learning preference
- assessment or application context
- expected output requirements

Second, generate the final record from the blueprint:

- `o` as a concise educational task objective
- `i` as a natural, underspecified user request
- `p` as a complete hidden learner profile
- `s` as a complete hidden output specification
- `profile_fields` from the blueprint
- `output_requirements` from the blueprint
- `metadata` with language, source, and split

The blueprint must be the single source of truth for each record. The natural-language fields and structured fields must not be generated independently from inconsistent assumptions.

## 7. Randomness and Diversity Requirements

The dataset should avoid rigid prompt templates. User-facing requests in `i` should vary across:

- short and long utterances
- uncertain or hesitant phrasing
- goal-driven phrasing
- anxious or frustrated phrasing
- casual spoken language
- direct help-seeking language
- vague requests that omit important details

The hidden profile `p` should also vary:

- Do not always present fields in the same order.
- Do not reuse the same time budgets, such as repeatedly using "每周 6 小时".
- Do not overuse the same learning periods, such as repeatedly using "8 周".
- Vary learner backgrounds, including middle school, high school, undergraduate, graduate, self-learner, career changer, and working learner.
- Vary constraints, such as weak foundations, limited time, low motivation, exam pressure, project deadlines, anxiety, poor self-discipline, lack of resources, or language barriers.
- Vary learning preferences, such as project-based learning, example-driven learning, visual explanation, intensive drills, Socratic guidance, checklist-based planning, or spaced review.

The output specification `s` and `output_requirements` should be scenario-specific:

- Skill learning tasks should emphasize staged learning, core concepts, practice, resources, projects, and review.
- Exam preparation tasks should emphasize diagnostic assessment, target scores, time allocation, topic prioritization, practice schedule, mock exams, and error analysis.
- Project-based tasks should emphasize milestones, deliverables, technical stack, prerequisite knowledge, debugging strategy, evaluation criteria, and presentation/portfolio outcomes.
- Diagnosis/remediation tasks should emphasize weakness identification, cause analysis, targeted exercises, feedback loops, motivation support, and progress monitoring.

## 8. Quality Control

The first-stage dataset should pass the following checks:

1. The file contains exactly 500 JSONL records.
2. Every record is valid JSON.
3. Every `id` is unique and follows the `edu_000001` format.
4. The task type distribution matches the planned 200/100/100/100 split.
5. Every record contains the required top-level fields: `id`, `task_type`, `domain`, `difficulty`, `o`, `i`, `p`, `s`, `profile_fields`, `output_requirements`, and `metadata`.
6. `profile_fields` contains at least five non-empty learner-profile dimensions.
7. `output_requirements` contains at least five non-empty requirements.
8. `i` does not reveal the full hidden learner profile or the full output checklist.
9. Information in `profile_fields` is consistent with `p`.
10. Information in `output_requirements` is consistent with `s`.
11. The four fields `o`, `i`, `p`, and `s` are logically compatible.
12. The dataset avoids excessive repeated phrasings in `i`, `p`, and `s`.
13. Each task reads like a plausible education scenario rather than a mechanical template.

## 9. Train/Dev/Test Split

The first-stage dataset may store `split` directly in `metadata`. A recommended split is:

- train: 400 records
- dev: 50 records
- test: 50 records

The split should preserve the task type distribution approximately:

| Split | `skill_learning` | `exam_preparation` | `project_based` | `diagnosis_remediation` | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 160 | 80 | 80 | 80 | 400 |
| dev | 20 | 10 | 10 | 10 | 50 |
| test | 20 | 10 | 10 | 10 | 50 |

## 10. Future Extension

After this first-stage dataset is complete and validated, the second stage can generate proactive information gathering data:

- `dialogues.jsonl`: simulated multi-turn assistant-question and user-oracle-answer trajectories
- `rewards.jsonl`: per-question evidence-sentence reward and profile-field coverage labels
- `final_answers.jsonl`: personalized final educational responses after information gathering

The second stage should treat `o + i` as explicit visible information and `p + s` as hidden information. The assistant should ask questions that uncover hidden learner profile details and output requirements.

## 11. Non-Goals

This first stage does not include:

- model fine-tuning
- PPO/RFT training
- simulated user oracle implementation
- multi-turn dialogue generation
- reward labeling
- final answer generation
- human annotation workflow

These are separate stages that depend on a stable base task dataset.
