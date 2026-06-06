# 阶段性最终测试结果：dev50 Final-Answer Benchmark

## 测试设置

```text
checkpoint: checkpoints/best_proactive_questioner
policy_state_mode: covered-evidence-v4b
writer: local Qwen2.5-72B-Instruct
judge: local Qwen2.5-72B-Instruct checklist judge
local education prompt_mode: education
DOLOMITES prompt_mode: general
样本数: 每个 dev 集 50 条
```

本测试冻结当前 best 模型，不做训练更新。每个数据集都比较两种最终答案：

```text
no clarification: 只用原始可见任务生成最终答案
with clarification: 先用 best 模型提问并由 oracle 回答，再把澄清对话交给固定 writer 生成最终答案
```

## 结果表

### Local Chinese Education Dev50

```text
final mean_coverage:      0.6415 vs 0.4501  上升
final mean_covered_count: 3.7000 vs 2.5400  上升
record direction:         21 improved / 10 regressed / 19 unchanged
```

Rollout quality:

```text
binary_per_turn: 0.9240
reward_sum:      4.5320
coverage:        0.5689
profile_cov:     0.4404
output_cov:      0.7650
no_evidence:     2
repeat_only:     17
late_repeat:     15
late_no_evidence:2
```

Decision: 本地中文教育 dev50 上，best clarification 对最终答案 checklist 分数有明确正向作用，可以作为当前阶段最重要的最终效果结果。

### DOLOMITES Dev50

```text
final mean_coverage:      0.6959 vs 0.7146  下降
final mean_covered_count: 2.0600 vs 2.1800  下降
record direction:         7 improved / 11 regressed / 32 unchanged
```

Rollout quality:

```text
binary_per_turn: 0.4000
reward_sum:      0.8060
coverage:        0.5212
profile_cov:     0.0000
output_cov:      0.5834
no_evidence:     99
repeat_only:     51
late_repeat:     33
late_no_evidence:45
```

Decision: DOLOMITES dev50 上，当前 best clarification 没有提升最终答案 checklist 分数。它不是已经通过官方 DOLOMITES final-answer 泛化 benchmark 的模型。

## 总结

当前阶段结论应该写成：

```text
当前 best 模型在本项目中文教育域上，不仅提问 reward 高，而且能提高最终学习方案 checklist 覆盖率。
但该能力没有零样本泛化到官方 DOLOMITES 通用任务分布；DOLOMITES 上 with clarification 低于 no clarification。
```

因此，模型可以作为“中文教育域 proactive question asking + final plan generation”的阶段性结果交接；如果后续目标是官方 DOLOMITES benchmark，需要单独设计通用任务 prompt/state、证据 schema 或 reranking/preference 方法。

## 关键产物

```text
data/final_benchmark/staged_final_dev50_benchmark_summary.json
data/final_benchmark/local_dev50.rollouts_best_v4b/iter_008.jsonl
data/final_benchmark/dolomites_dev50.rollouts_best_v4b/iter_008.jsonl
data/final_benchmark/local_dev50.no_clarification.education_qwen72b_judge.summary.json
data/final_benchmark/local_dev50.with_best_v4b_clarification.education_qwen72b_judge.summary.json
data/final_benchmark/dolomites_dev50.no_clarification.general_qwen72b_judge.summary.json
data/final_benchmark/dolomites_dev50.with_best_v4b_clarification.general_qwen72b_judge.summary.json
```
