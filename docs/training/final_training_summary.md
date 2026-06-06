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

### 3.1 最终模型效果评判

阶段性最终效果以 final-answer dev50 benchmark 为准：冻结当前 best 模型，不继续训练；先让 best 模型提问并由本地 oracle 回答，再由固定 Qwen2.5-72B-Instruct writer 生成最终内容，最后用固定 Qwen2.5-72B-Instruct checklist judge 对最终内容打分。这里评估的不是“问中了多少槽位”，而是“收集到的信息是否让最终生成内容覆盖更多 hidden checklist / output requirements”。

本地中文教育 dev50 的结果如下，candidate 是 `with_best_v4b_clarification`，baseline 是 `no_clarification`：

```text
final mean_coverage:      0.6415 vs 0.4501  上升
final mean_covered_count: 3.7000 vs 2.5400  上升
record direction:         21 improved / 10 regressed / 19 unchanged
```

结论：接受为当前最终模型在本项目中文教育域上的阶段性效果评判。当前 best 模型的澄清对话能显著提高最终学习计划/教育方案对 checklist 的覆盖率。

DOLOMITES dev50 的结果如下，candidate 同样是 `with_best_v4b_clarification`，baseline 是 `no_clarification`：

```text
final mean_coverage:      0.6959 vs 0.7146  下降
final mean_covered_count: 2.0600 vs 2.1800  下降
record direction:         7 improved / 11 regressed / 32 unchanged
```

结论：拒绝作为 DOLOMITES 泛化通过结果。当前 best 模型没有在官方 DOLOMITES 通用任务分布上证明 final-answer 增益，不能包装成“已通过官方 DOLOMITES benchmark”的模型。

正式记录口径：

```text
当前 best 模型在本项目中文教育域上，不仅提问阶段 reward 高，而且能提升最终生成学习方案的 checklist 覆盖率。
但该能力没有零样本泛化到官方 DOLOMITES 通用任务分布；DOLOMITES 上 with clarification 低于 no clarification。
```

对应产物：

```text
docs/training/final_dev50_benchmark_results.md
data/final_benchmark/staged_final_dev50_benchmark_summary.json
data/final_benchmark/local_dev50.rollouts_best_v4b/iter_008.jsonl
data/final_benchmark/dolomites_dev50.rollouts_best_v4b/iter_008.jsonl
```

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
4. 只看槽位 reward 过于僵化；最终效果应优先参考 final-answer checklist judge。
5. 本地中文教育 dev50 final-answer 已显示正向效果，DOLOMITES dev50 未显示泛化提升。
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

当前没有需要继续执行的 GPU 任务。`scripts/run_current_gpu_job.sh` 是 no-op，`docs/gpu_commands_current.md` 应保持：

```text
No GPU action is currently required.
```

最近完成的 GPU 评估任务已经产出：

```text
logs/gpu_current_run.log
docs/training/final_dev50_benchmark_results.md
data/final_benchmark/staged_final_dev50_benchmark_summary.json
data/final_benchmark/local_dev50.rollouts_best_v4b/iter_008.jsonl
data/final_benchmark/dolomites_dev50.rollouts_best_v4b/iter_008.jsonl
data/final_benchmark/local_dev50.no_clarification.education_qwen72b_judge.summary.json
data/final_benchmark/local_dev50.with_best_v4b_clarification.education_qwen72b_judge.summary.json
data/final_benchmark/dolomites_dev50.no_clarification.general_qwen72b_judge.summary.json
data/final_benchmark/dolomites_dev50.with_best_v4b_clarification.general_qwen72b_judge.summary.json
```

### 5.7 风险和限制

```text
1. 当前模型的最终答案增益已经在本项目中文教育 dev50 上被证明，但不是人工评测结论。
2. v4b prompt 对当前 education evidence schema 很有效，但没有零样本泛化到官方 DOLOMITES dev50。
3. 当前 PPO-style update 连续训练会退化，不能直接开全量长期训练。
4. LLM judge 是 paper-style 评估路径，但仍需人工抽样校准；dev50 结果适合作为阶段交接结果，不宜夸大成最终论文结论。
5. GPU 机离线，所有模型和数据都必须是本地路径。
```

## 6. 建议后续路线

短期优先级：

```text
1. 已跑第一版 DOLOMITES dev20 smoke，但 final-answer writer 错用了教育 prompt，因此最终答案分数不能作为正式结论。
2. corrected rerun 已完成：通用 prompt 下 no-clarification final-answer score 高于 with-clarification。
3. 最新 dev50 final-answer benchmark 已完成：本地中文教育 dev50 明确提升，DOLOMITES dev50 未提升。
4. 因此当前模型不能包装成官方 DOLOMITES final-answer benchmark 已通过。
5. 当前定位应是“中文教育域主动提问 + 最终学习方案生成有效”的阶段性模型；后续若要做 DOLOMITES 泛化，需要先改通用 prompt-state / evidence schema / reranking 或偏好训练设计。
```

训练方向上，不建议继续重复当前 PPO-style 更新。更值得尝试的是：

```text
1. DPO / IPO / ORPO：用同状态 chosen/rejected 问题对训练。
2. marginal reward relabeling：降低 mixed positive broad-slot repeat 的正梯度。
3. generate-N + rerank：推理时生成多个候选问题，选择非重复且覆盖未问槽位的问题。
4. targeted SFT：如果 RL 仍不稳定，用高质量多轮示范直接教早期 profile、后期 output preference 的节奏。
```

## 7. 一句话交接版

当前可交付成果是：一个在中文教育任务上表现较强的主动提问信息收集模型配置 `checkpoints/best_proactive_questioner + covered-evidence-v4b`，并且在本地中文教育 dev50 上证明了澄清对话能提升最终学习方案 checklist 覆盖率；配套完整实验日志、最佳模型 manifest、DOLOMITES 泛化转换脚本和最终答案 LLM checklist judge。它可以作为阶段性结果交接，但当前没有证明零样本泛化到官方 DOLOMITES final-answer benchmark。
