# Qwen RFT Proactive Information Gathering Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement only the paper's proposed method: train a Qwen-2.5 policy model with PPO/RFT so it learns to ask proactive information-gathering questions, then evaluate question reward and final checklist-based task score.

**Architecture:** Treat Qwen as the trainable assistant policy. Treat DeepSeek or another fixed API model only as User Oracle and optional final-output judge/writer; never use DeepSeek-generated assistant questions as PPO trajectories for Qwen. Use `data/tasks.jsonl` as `<o,p,i,s>`, expose only `<o,i>` to Qwen, hide `<p,s>` inside the oracle and reward code, and run PPO through verl-compatible rollout/reward interfaces.

**Tech Stack:** Python 3 standard library for data conversion and reward tooling, Hugging Face/Qwen-2.5 model files for local policy rollout, verl PPO for RFT, OpenAI-compatible API client for fixed oracle/judge, JSONL artifacts for inspection and reproducibility.

---

## Non-Negotiable Method Boundary

The method being implemented is Qwen-RFT from the paper, not SFT and not DeepSeek policy imitation.

- Qwen policy generates each assistant question during rollout.
- DeepSeek/API model may answer as User Oracle because the oracle is not the trained model.
- Reward is assigned to Qwen-generated questions based on whether the oracle answer reveals hidden evidence from `<p,s>`.
- PPO updates Qwen after batches of completed trajectories.
- Pre-generated DeepSeek assistant dialogues, such as `data/dialogues.api.dev50.jsonl`, are not valid PPO trajectories for Qwen. They may be kept only as debugging examples or optional future SFT warm-up data, outside this plan.

## Current Project Starting Point

Existing valid input:

- `data/tasks.jsonl`: 500 education-domain `<o,p,i,s>` records, with `metadata.split` already set.
- `scripts/prepare_rl_data.py`: converts tasks into visible/hidden environments and evidence items.
- `scripts/label_rewards.py`: labels evidence rewards for existing dialogue files.
- `scripts/evaluate_outputs.py`: deterministic checklist coverage evaluator.

Artifacts that should be treated carefully:

- `data/dialogues.jsonl`: local deterministic demo dialogues, not Qwen PPO trajectories.
- `data/dialogues.api.dev50.jsonl`: partial DeepSeek-generated assistant dialogue examples, not Qwen PPO trajectories.
- `data/rewards.jsonl`: rewards for local demo dialogues, not PPO rollout rewards.

---

## Phase 1: Clean Data Interfaces for PPO

**Files:**
- Modify: `scripts/prepare_rl_data.py`
- Create: `scripts/build_ppo_dataset.py`
- Create: `tests/test_ppo_dataset.py`
- Create: `docs/rft_method.md`

**Purpose:** Produce a verl-friendly dataset where each sample contains the visible prompt for Qwen and hidden evidence for reward/oracle code, while preserving split boundaries.

- [ ] Add a `build_policy_prompt(env)` helper that formats only visible information:

```text
你是一个主动信息收集助手。用户请求信息不完整时，不要直接给最终方案。
请只提出一个最有价值的澄清问题，用来获取完成任务所需但用户尚未说明的信息。

任务目标：{o}
用户输入：{i}
已有对话：{history}

只输出一个问题，不要输出最终学习方案。
```

- [ ] Add unit tests proving the Qwen prompt contains `o+i` but does not contain `p+s`, profile fields, or output requirements.
- [ ] Generate split-specific PPO input files:

```bash
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_train.jsonl --split train
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_dev.jsonl --split dev
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_test.jsonl --split test
```

**Expected schema per line:**

```json
{
  "id": "edu_000001",
  "split": "train",
  "visible": {"objective": "...", "user_input": "..."},
  "hidden": {"profile": "...", "output_spec": "..."},
  "evidence_items": [{"index": 0, "kind": "profile_field", "key": "time_budget", "text": "..."}],
  "policy_prompt_template": "..."
}
```

---

## Phase 2: User Oracle That Answers Qwen Questions

**Files:**
- Create: `scripts/oracle_client.py`
- Create: `tests/test_oracle_client.py`
- Modify: `config/api_config.example.json` only if separate oracle/judge config names are needed.

**Purpose:** Implement the fixed User Oracle role from the paper. The oracle sees `<o,i,p,s>` and a Qwen-generated question, then answers using only hidden evidence and returns evidence indices.

- [ ] Implement an oracle prompt that receives:

```text
visible objective
visible user_input
hidden evidence_items with indices
conversation history
assistant question q_t
```

- [ ] Require JSON output:

```json
{
  "answer": "...",
  "evidence_indices": [0, 3]
}
```

- [ ] Add parser validation:
  - `answer` must be non-empty.
  - `evidence_indices` must be a list of valid integers.
  - if the oracle cannot answer from hidden evidence, it returns `evidence_indices: []` and a short natural answer.

- [ ] Add tests using a fake API response, not the real API.

**Important:** This oracle is allowed to be DeepSeek because it is the environment simulator, not the trained policy.

---

## Phase 3: Evidence Reward for Qwen Rollouts

**Files:**
- Create: `scripts/reward_model.py`
- Create: `tests/test_reward_model.py`
- Optionally refactor common logic from `scripts/label_rewards.py`.

**Purpose:** Compute the per-turn reward used by PPO.

Reward rule from the notes:

```text
r_t = 1 if oracle evidence_indices contains at least one hidden evidence index not already covered
r_t = 0 otherwise
```

Recommended implementation detail for our dataset:

- Primary reward: `1` if the oracle returns at least one evidence index.
- Stronger anti-repetition reward: `1` only if at least one returned evidence index is new in the current episode.
- Repeated evidence question: `0`.
- Asking about already visible information: `0`, because oracle returns no hidden evidence.

- [ ] Add tests for:
  - new hidden evidence gives reward 1;
  - repeated evidence gives reward 0;
  - invalid/no evidence gives reward 0;
  - reward state tracks covered indices across turns.

**Output needed by PPO:**

```json
{
  "reward": 1,
  "evidence_indices": [2, 4],
  "covered_evidence_indices": [0, 2, 4]
}
```

---

## Phase 4: Qwen Rollout Environment

**Files:**
- Create: `scripts/rollout_qwen_episode.py`
- Create: `tests/test_rollout_episode.py`
- Later integrate equivalent logic into verl reward/rollout entry points.

**Purpose:** Simulate one full episode with fixed Qwen parameters: Qwen asks up to 5 questions, oracle answers, reward is computed each turn, and the trajectory is saved.

Episode loop:

```text
for t in 1..5:
    state = visible E + dialogue history D_{t-1}
    q_t = Qwen policy(state)
    a_t, evidence_indices = oracle(q_t, E, I, D_{t-1})
    r_t = reward(q_t, a_t, evidence_indices, covered_so_far)
    append transition
```

Trajectory schema:

```json
{
  "id": "edu_000001",
  "split": "train",
  "turns": [
    {
      "prompt": "...",
      "question": "...",
      "answer": "...",
      "evidence_indices": [2],
      "reward": 1
    }
  ],
  "reward_sum": 4,
  "covered_evidence_indices": [0, 2, 3, 5]
}
```

- [ ] First implement a mock policy for tests.
- [ ] Then implement local Qwen generation using `transformers` or leave it as a verl-managed rollout depending on GPU setup.
- [ ] Add CLI smoke command for 1 dev sample with a mock/fake policy before using Qwen.

---

## Phase 5: verl PPO Integration

**Files:**
- Create: `verl_configs/qwen25_7b_pig_ppo.yaml`
- Create: `scripts/verl_reward_entry.py`
- Create: `scripts/format_verl_dataset.py`
- Create: `docs/verl_training.md`

**Purpose:** Run PPO/RFT on Qwen-2.5 using evidence reward.

Training target:

- Actor: Qwen-2.5-7B or Qwen-2.5-7B-Instruct, depending available checkpoint.
- Critic: value model initialized compatibly with Qwen or verl default critic setup.
- Epochs: 3.
- Turn budget: 5.
- Batch size target from paper: 256 episodes.
- Minibatch size: 16.
- PPO clip: 0.2.
- Actor LR: `2e-5`.
- Critic LR: `1e-4`.
- Grad norm clipping: `1.0`.

Practical note:

- If hardware is below 8xA100, start with smaller batch/gradient accumulation and record it as a reproduction constraint.
- The method remains the same; the scale differs.

Implementation steps:

- [ ] Confirm local Qwen checkpoint path and GPU resources.
- [ ] Convert `data/ppo_train.jsonl` into verl accepted prompt dataset format.
- [ ] Implement reward entry that calls oracle and evidence reward code.
- [ ] Run a 2-sample dry run with mocked oracle or local deterministic oracle.
- [ ] Run a small real-oracle PPO smoke if API budget permits.
- [ ] Run full train split PPO only after smoke tests pass.

---

## Phase 6: Validation-A, Question Reward

**Files:**
- Create: `scripts/evaluate_question_reward.py`
- Create: `tests/test_evaluate_question_reward.py`

**Purpose:** Match the paper's validation reward curve: evaluate whether the trained Qwen policy asks questions that reveal hidden evidence.

Evaluation procedure:

```text
for each dev/test task:
    run Qwen policy for up to 5 turns
    oracle answers from hidden evidence
    compute per-turn evidence reward
report:
    mean reward per turn
    mean reward_sum per episode
    mean unique evidence coverage
```

Outputs:

```text
data/eval_question_reward.dev.json
data/eval_question_reward.test.json
```

Metrics:

- `mean_reward_per_turn`
- `mean_reward_sum`
- `mean_unique_evidence_coverage`
- `profile_field_coverage`
- `output_requirement_coverage`

---

## Phase 7: Draft Phase and Final Checklist Score

**Files:**
- Create: `scripts/generate_final_outputs.py`
- Create: `scripts/checklist_judge.py`
- Create: `tests/test_checklist_judge.py`
- Modify: `scripts/evaluate_outputs.py` if replacing deterministic evaluator with LLM judge.

**Purpose:** Reproduce the paper's final evaluation logic: after Qwen asks questions, incorporate the conversation before generating the final response, then score against checklist items derived from `s`.

Important distinction:

- The policy model being trained is Qwen question generator.
- The final writer may be fixed, as in the paper. If GPT-4o is unavailable, use the configured API model and document this deviation.
- The final score is checklist coverage, not question reward.

Steps:

- [ ] Generate checklist items from `output_requirements` initially; later replace with LLM-distilled checklist if needed.
- [ ] Build final writer prompt:

```text
任务目标 o
用户原始输入 i
澄清对话 D_t
请基于以上信息生成最终个性化教育方案。
```

- [ ] Generate final outputs for dev/test.
- [ ] Use checklist judge to score each output:

```json
{
  "id": "edu_000161",
  "matched": [true, false, true],
  "score": 0.67
}
```

- [ ] Report mean checklist score.

---

## Phase 8: Minimum Experiment Run Order

Run only the proposed method:

1. Build PPO datasets:

```bash
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_train.jsonl --split train
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_dev.jsonl --split dev
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_test.jsonl --split test
```

2. Run environment smoke tests:

```bash
python3 -m unittest discover -s tests -p 'test*.py' -v
```

3. Run one dev Qwen rollout with oracle:

```bash
python3 scripts/rollout_qwen_episode.py --input data/ppo_dev.jsonl --limit 1 --max-turns 5 --output /tmp/qwen_rollout_dev1.jsonl
```

4. Run PPO smoke through verl with tiny batch.

5. Run PPO full training if smoke passes.

6. Evaluate question reward on dev/test:

```bash
python3 scripts/evaluate_question_reward.py --model outputs/qwen_rft --input data/ppo_dev.jsonl --output data/eval_question_reward.dev.json
python3 scripts/evaluate_question_reward.py --model outputs/qwen_rft --input data/ppo_test.jsonl --output data/eval_question_reward.test.json
```

7. Generate final outputs and checklist scores:

```bash
python3 scripts/generate_final_outputs.py --rollouts data/qwen_rft_rollouts.test.jsonl --output data/final_outputs.qwen_rft.test.jsonl
python3 scripts/checklist_judge.py --answers data/final_outputs.qwen_rft.test.jsonl --tasks data/tasks.jsonl --output data/checklist_scores.qwen_rft.test.json
```

---

## Phase 9: Reporting

Report only the proposed method in the first result table:

- Qwen-RFT validation question reward.
- Qwen-RFT test question reward.
- Qwen-RFT test checklist score.
- Average turns used.
- Average unique evidence coverage.

Do not claim comparison against Direct/SFT/o3/GPT-4o until those baselines are intentionally implemented.

---

## Immediate Next Engineering Correction

Before implementing new training code, mark or move the partial DeepSeek assistant dialogue artifact so it is not mistaken for Qwen PPO data:

```text
data/dialogues.api.dev50.jsonl -> data/debug_dialogues.deepseek_assistant.dev28.jsonl
```

Then update `docs/pipeline.md` to state:

```text
API-generated assistant dialogues are for debugging or optional SFT demos only. PPO/RFT trajectories must be generated by the Qwen policy being trained.
```
