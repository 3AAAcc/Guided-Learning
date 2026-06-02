# 最终训练与交接总结

## 1. 当前结论

当前项目可以先交接为一个阶段性可用结果：模型在本项目中文教育领域的“主动提问收集信息”指标上已经达到较强水平，但还不能说完成了论文式完整 benchmark。当前最佳结果应理解为：

```text
最佳 checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
稳定交接入口: checkpoints/best_proactive_questioner
最佳推理状态: covered-evidence-v4b
manifest: checkpoints/best_proactive_questioner_manifest.json
```

也就是说，真正交接给后续同学使用时，推荐使用 `checkpoints/best_proactive_questioner + covered-evidence-v4b`，而不是只记一个 checkpoint 路径。`covered-evidence-v4b` 是目前最关键的推理 state prompt，它让模型知道哪些证据槽位已经问过、哪些输出偏好槽位还没问，但不泄露隐藏答案值。

这个结果适合作为当前项目的“最佳暂存模型”和后续实验 rollback 点。不要从已经拒绝的 `iter_009` 或自动 serial training 分支继续训练。

## 2. 最佳模型入口

```text
symlink: checkpoints/best_proactive_questioner
actual: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
base model: models/Qwen2.5-7B-Instruct
oracle model: models/Qwen2.5-72B-Instruct
```

`checkpoints/best_proactive_questioner_manifest.json` 记录了当前最佳模型的路径、配置、指标和限制。交接时应优先让后续人员看 manifest 和本文档，而不是只从实验日志里反推。

## 3. 最佳结果指标

三种 seed 平均结果如下。这里评估的是提问阶段，不是最终学习方案质量。

```text
dev:
  binary=0.9373
  reward_sum=4.6200
  coverage=0.5684
  output_coverage=0.7900
  no_evidence=0.67
  repeat_only=15.00
  late_repeat_only=11.00
  late_no_evidence=0.00

test:
  binary=0.9547
  reward_sum=4.7220
  coverage=0.5862
  output_coverage=0.8083
  no_evidence=1.00
  repeat_only=10.33
  late_repeat_only=6.67
  late_no_evidence=0.67
```

直观解释：在当前教育数据和槽位 reward 体系内，模型已经能稳定问出有价值的澄清问题，并且 late-turn 的纯重复和无证据问题明显下降。主要风险是 profile coverage 比 v3 状态低一些，因为 v4b 把更多提问压力转向输出偏好。

## 4. 训练参数

### 4.1 最佳 checkpoint 本体的训练来源

`iter_008` 是从 contrastive behavior seed v4 分支继续得到的单步保守更新，不是长轮次训练结果。

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
train rollout: data/train_rollouts_contrastive_v4_v3state_askable_256/iter_007.jsonl
training rows: data/verl_contrastive_v4_v3state_train_256/iter_007.jsonl
rows: 1280
rollout records: 256
max_turns: 5
policy_state_mode during rollout/eval: covered-evidence-v3
reward_mode: shaped
reward_evidence_scope: all
output_evidence_mode: askable
profile_granularity: field
learning_rate: 1e-8
advantage_mode: raw
shuffle_seed: 20260528
trainable policy: Qwen2.5-7B-Instruct
fixed user oracle: Qwen2.5-72B-Instruct
oracle_temperature: 0.0
```

这一步被接受的原因是：相对 v3 prompt-only baseline，`iter_008` 在 dev/test 上提高 binary reward、reward_sum 和 coverage，并降低 no-evidence、repeat_only、late_repeat_only。

### 4.2 当前最终采用的推理/评估配置

后续最推荐使用的配置不是 v3，而是 `iter_008 + covered-evidence-v4b`。v4b 是 prompt/state 改动，不是新的训练 checkpoint。

```text
checkpoint: checkpoints/best_proactive_questioner
policy_state_mode: covered-evidence-v4b
reward_mode: shaped
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
max_turns: 5
policy_temperature: 0.7
policy_top_p: 0.9
oracle_temperature: 0.0
oracle_top_p: 0.9
```

v4b 的关键作用：

```text
1. 展示已覆盖证据槽位，减少重复问同一类信息。
2. 展示未覆盖的 askable output preference 标签，例如方案粒度、输出格式、交付物/验收标准、自测评价标准。
3. 加 late-turn guard，避免后几轮退化成资源、平台、泛兴趣等低价值问题。
4. 不展示隐藏答案值，因此不破坏 proactive information gathering 设置。
```

### 4.3 已拒绝的继续训练参数

从 `iter_008` 继续训练的多个分支都没有被采用。交接时要明确：不要只看到有 `iter_009` 就误以为它更好。

```text
second v3 update:
  start checkpoint: iter_008
  rows: 2000 from 400 train rollouts
  learning_rate: 5e-9
  advantage_mode: raw/centered variants
  decision: rejected; dev/test 主指标下降，repeat_only 和 late_repeat_only 回升

v4b centered update:
  start checkpoint: iter_008
  training rollout: data/train_rollouts_contrastive_v4_v4bstate_iter008_400/iter_008.jsonl
  rows: 2000
  learning_rate: 5e-9
  advantage_mode: centered
  decision: rejected; coverage 略有变化但 binary/reward_sum 下降，纯重复增加

automatic serial training from base:
  initial model: models/Qwen2.5-7B-Instruct
  max_iterations: 10
  patience: 3
  learning_rate: 5e-9
  advantage_mode: centered
  decision: rejected; 每轮重新 rollout 后仍然从第一步开始退化
```

结论：问题已经不只是“固定 rollout 上多训”的实现问题。即使每轮重新生成 rollout，当前 precomputed PPO-style update 也会立刻把 dev 指标拉低，说明 reward/update objective 仍需要改。

## 5. 交接内容不应只包含参数

交接给别人推进时，至少要包含以下内容。

### 5.1 模型和路径

```text
最佳模型入口: checkpoints/best_proactive_questioner
真实 checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
manifest: checkpoints/best_proactive_questioner_manifest.json
不要继续使用: rejected iter_009 branches
```

### 5.2 数据和 split

```text
主数据: data/tasks.jsonl
PPO train/dev/test: data/ppo_train.jsonl, data/ppo_dev.jsonl, data/ppo_test.jsonl
当前主要实验 split: data/ppo_train.stratified.askable.jsonl, data/ppo_dev.stratified.askable.jsonl, data/ppo_test.stratified.askable.jsonl
外部泛化 smoke: data/external/dolomites/dolomites_dev20.environments.jsonl
```

### 5.3 关键脚本

```text
scripts/generate_rollout_batch.py        # 生成 policy/oracle 多轮提问 rollout
scripts/rollout_qwen_episode.py          # 单条 episode 控制逻辑
scripts/reward_model.py                  # evidence reward 和 shaped reward
scripts/format_verl_dataset.py           # rollout 转 per-turn PPO rows
scripts/train_precomputed_ppo.py         # 当前 precomputed PPO-style 更新
scripts/summarize_rollouts.py            # rollout 指标汇总
scripts/audit_rollouts.py                # 重复/无证据/coverage 审计
scripts/generate_final_answers.py        # 最终答案生成
scripts/evaluate_outputs.py              # deterministic checklist smoke evaluator
scripts/evaluate_outputs_llm_judge.py    # LLM checklist judge
scripts/convert_dolomites_dataset.py     # 官方 DOLOMITES 转本地环境
```

### 5.4 文档入口

```text
docs/README.md                           # 文档索引
docs/training/README.md                  # 当前训练状态和决策
docs/training/experiment_log.md          # 完整实验日志
docs/training/final_training_summary.md  # 本交接总结
docs/training/issues_and_solutions.md    # 问题和解决过程
docs/gpu_commands_current.md             # 当前需要用户在 GPU 机执行的唯一命令
docs/dataset/schema.md                   # 数据 schema
docs/dataset/pipeline.md                 # 数据/评估 pipeline
```

### 5.5 已接受和已拒绝的实验结论

必须明确告诉后续人员：当前最重要的结论不是“多训就会变好”，而是：

```text
1. covered-evidence-v4b 的 state prompt 是主要提升来源。
2. iter_008 是当前最佳 checkpoint。
3. 后续 PPO-style 更新不稳定，iter_009 和自动 serial branch 都不能接着用。
4. 只看槽位 reward 可能过于僵化，所以已经准备了最终答案 checklist judge 路线。
5. 还需要测试在官方 DOLOMITES 数据上的泛化性。
```

### 5.6 当前待跑 GPU 任务

当前 GPU 命令在：

```text
docs/gpu_commands_current.md
```

命令是：

```bash
bash scripts/run_current_gpu_job.sh
```

这个任务不训练。它只做 DOLOMITES dev20 泛化和最终答案评估：

```text
best-v4b checkpoint -> 生成 clarification rollout
Qwen72B fixed writer -> 生成 no-clarification final answers
Qwen72B fixed writer -> 生成 with-clarification final answers
Qwen72B fixed judge -> checklist 打分
```

产物包括：

```text
logs/gpu_current_run.log
data/external/dolomites/rollouts_best_v4b_dev20/iter_008.jsonl
data/external/dolomites/final_answers_dev20.no_clarification.qwen72b.jsonl
data/external/dolomites/final_answers_dev20.with_best_v4b_clarification.qwen72b.jsonl
data/external/dolomites/final_answers_dev20.no_clarification.qwen72b_judge.summary.json
data/external/dolomites/final_answers_dev20.with_best_v4b_clarification.qwen72b_judge.summary.json
```

### 5.7 风险和限制

```text
1. 当前最高分主要是本项目教育数据上的提问 reward，不等于最终方案质量已经被证明。
2. v4b prompt 对当前 evidence schema 很有效，但是否泛化到官方 DOLOMITES 还要看下一轮 smoke。
3. 当前 PPO-style update 连续训练会退化，不能直接开全量长期训练。
4. LLM judge 是新加的 paper-style 评估路径，需要校准；小样本结果不能直接当最终论文结论。
5. GPU 机离线，所有模型和数据都必须是本地路径。
```

## 6. 建议后续路线

短期优先级：

```text
1. 已跑第一版 DOLOMITES dev20 smoke，但 final-answer writer 错用了教育 prompt，因此最终答案分数不能作为正式结论。
2. corrected rerun 已完成：通用 prompt 下 no-clarification final-answer score 高于 with-clarification。
3. 因此当前模型不能包装成官方 DOLOMITES final-answer benchmark 已通过。
4. 当前定位应是“中文教育域提问阶段强 baseline”，后续若要做 DOLOMITES 泛化，需要先改通用 prompt-state / evidence schema / reranking 或偏好训练设计。
```

训练方向上，不建议继续重复当前 PPO-style 更新。更值得尝试的是：

```text
1. DPO / IPO / ORPO：用同状态 chosen/rejected 问题对训练。
2. marginal reward relabeling：降低 mixed positive broad-slot repeat 的正梯度。
3. generate-N + rerank：推理时生成多个候选问题，选择非重复且覆盖未问槽位的问题。
4. targeted SFT：如果 RL 仍不稳定，用高质量多轮示范直接教早期 profile、后期 output preference 的节奏。
```

## 7. 一句话交接版

当前可交付成果是：一个在中文教育任务上表现较强的主动提问信息收集模型配置 `checkpoints/best_proactive_questioner + covered-evidence-v4b`，配套完整实验日志、最佳模型 manifest、DOLOMITES 泛化转换脚本和最终答案 LLM checklist judge。它可以作为阶段性结果交接，但完整论文式 benchmark 还需要跑官方 DOLOMITES 泛化和最终答案质量评估。
