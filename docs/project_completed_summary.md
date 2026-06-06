# 项目已完成内容总览

更新时间：2026-06-04

本文档汇总当前项目已经完成、已经验证或已经形成明确结论的工作。它不是下一步实验计划，而是交接时用于快速了解项目现状的中文总览。

## 1. 项目目标和当前定位

本项目围绕中文教育场景中的主动信息收集任务展开：当学习者只给出一个不完整、欠具体的请求时，模型不应直接生成学习计划，而应先提出有价值的澄清问题，收集学习者背景、已有基础、目标、时间约束、学习偏好、限制条件和输出偏好等信息，再用于生成更个性化的学习方案、备考策略、项目路线图或补弱计划。

当前项目已经完成一个阶段性可交接版本：

```text
主数据集：data/tasks.jsonl
最佳提问模型入口：checkpoints/best_proactive_questioner
真实 checkpoint：checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
最佳推理状态：covered-evidence-v4b
最终效果评估：本地中文教育 dev50 通过，DOLOMITES dev50 未通过泛化
当前 GPU 状态：No GPU action is currently required.
```

需要注意：当前成果可以表述为“中文教育域主动澄清提问 + final-answer checklist 覆盖提升”的阶段性结果，不能表述为已经通过官方 DOLOMITES 通用 benchmark。

## 2. 中文教育数据集已完成

基础任务数据集已经完成并验证：

```text
文件：data/tasks.jsonl
记录数：500
语言：中文
来源：synthetic
```

任务类型分布：

```text
skill_learning：200
exam_preparation：100
project_based：100
diagnosis_remediation：100
```

数据划分：

```text
train：400
dev：50
test：50
```

每条记录采用 DOLOMITES 风格核心字段，并加入结构化辅助字段：

```text
o：任务目标，后续对 policy 可见
i：用户显式但欠具体的请求，后续对 policy 可见
p：隐藏学习者画像和上下文
s：隐藏输出规格
profile_fields：从 p 拆出的结构化画像字段
output_requirements：从 s 拆出的最终答案 checklist
metadata：language、source、split
```

已经完成的质量控制包括：

- schema 校验；
- 任务类型分布校验；
- train/dev/test split 校验；
- `domain` 统一为英文 snake_case；
- `id` 和 `i` 唯一性检查；
- hidden information 一致性检查；
- duplicate user-input 检测；
- domain normalization；
- task-type consistency filtering；
- targeted LLM repair；
- project_based deliverable 过滤；
- 人工抽样检查。

相关入口：

```text
docs/dataset/schema.md
docs/dataset/pipeline.md
scripts/generate_tasks.py
scripts/validate_tasks.py
tests/test_validate_tasks.py
```

## 3. 数据生成和验证工具已完成

项目已经实现三类数据生成方式：

```text
本地 deterministic generator
OpenAI-compatible chat completions LLM generator
针对指定样本的 LLM repair mode
```

`scripts/generate_tasks.py` 支持本地生成、API 生成、断点续跑、批量生成、失败重试和定向修复。API 配置通过 `config/api_config.json` 提供，示例在 `config/api_config.example.json`，真实 key 不应提交。

`scripts/validate_tasks.py` 和测试覆盖了数据 schema、字段合法性、分布、split、重复请求和质量规则。数据变更后的标准验证命令是：

```bash
python3 scripts/validate_tasks.py data/tasks.jsonl
python3 -m unittest tests/test_validate_tasks.py -v
```

## 4. PPO/RFT 环境和 rollout 管线已完成

项目已经把基础任务数据扩展成主动信息收集实验环境：

```text
data/ppo_train.jsonl
data/ppo_dev.jsonl
data/ppo_test.jsonl
data/ppo_train.stratified.askable.jsonl
data/ppo_dev.stratified.askable.jsonl
data/ppo_test.stratified.askable.jsonl
data/rl_environments.jsonl
```

当前主要实验使用 stratified askable split：

```text
data/ppo_train.stratified.askable.jsonl：400
data/ppo_dev.stratified.askable.jsonl：50
data/ppo_test.stratified.askable.jsonl：50
```

已经实现的关键能力：

- `scripts/build_ppo_dataset.py`：构建 policy prompt 和 PPO 数据；
- `scripts/prepare_rl_data.py`：准备 evidence-indexed RL 环境，支持 `field` 和 `subslot` profile 粒度；
- `scripts/output_preferences.py`：把隐藏输出规格转换成用户可回答的 askable output-preference evidence；
- `scripts/rollout_qwen_episode.py`：单条 episode 控制，支持 mock policy、本地 Qwen policy、本地 oracle、STOP、reward scope 和 state prompt；
- `scripts/generate_rollout_batch.py`：批量 rollout，支持 checkpoint、resume、seed 和不同 policy state mode；
- `scripts/local_model_oracle.py`：本地 Qwen2.5-72B-Instruct 用户 oracle；
- `scripts/reward_model.py`：binary、shaped、shaped-v2 evidence reward；
- `scripts/format_verl_dataset.py`：把 rollout 转成 per-turn PPO rows；
- `scripts/train_precomputed_ppo.py`：用预计算 prompt/response/reward rows 做小步 PPO-style policy update；
- `scripts/run_serial_training.py` 和 `scripts/run_auto_serial_training.py`：串行 rollout/update/eval 自动化入口；
- `scripts/summarize_rollouts.py`、`scripts/audit_rollouts.py`、`scripts/compare_rollout_regressions.py`、`scripts/evaluate_rollout_gate.py`：指标汇总、审计、回归分析和 gate 检查。

本地 GPU 环境已经验证可以使用 Qwen2.5-7B-Instruct 作为 trainable policy、Qwen2.5-72B-Instruct 作为 fixed user oracle；GPU 机无网络，因此相关命令均按离线本地模型路径组织。

## 5. 训练实验已形成明确结论

已经尝试并记录的训练/评估路线包括：

- binary reward 小规模训练；
- shaped reward；
- 256 样本 shaped update；
- positive-only RFT；
- clean single-evidence positive RFT；
- covered-evidence 状态提示；
- STOP / finish；
- covered-evidence-v2；
- profile-only reward scope；
- profile subslot granularity；
- stratified split 重新评估；
- askable output-preference evidence；
- behavior seeding；
- contrastive behavior seeding；
- rotated no-evidence negatives；
- repeat-heavy negatives；
- covered-evidence-v3；
- iter_008 单步保守更新；
- iter_009 第二步更新；
- shaped-v2、broad_mixed_zero、drop_broad_mixed、clean-only 等过滤/重加权分支；
- v4/v4b prompt-only 多 seed gate；
- automatic serial training from base。

核心结论：

```text
1. 早期直接 PPO/RFT 或正例 RFT 可以跑通流程，但不能稳定改善后期重复提问。
2. 显式 coverage state 是第一条稳定有效路线。
3. output_requirements 直接作为提问 evidence 存在语义错位，因此引入 askable_output_preferences 是必要修复。
4. covered-evidence-v3/v4b 的状态提示是主要提升来源，它展示已覆盖证据和未覆盖输出偏好标签，但不泄露 hidden answer。
5. iter_008 是当前最佳 checkpoint，iter_009 和后续继续训练分支均被拒绝。
6. 当前瓶颈不是简单多训，而是 reward/update objective 对 broad profile mixed positives、late-turn repetition 和 output-preference 区分仍不够稳。
```

## 6. 当前最佳模型已冻结交接

当前最佳交接入口：

```text
symlink：checkpoints/best_proactive_questioner
actual：checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
manifest：checkpoints/best_proactive_questioner_manifest.json
base model：models/Qwen2.5-7B-Instruct
oracle model：models/Qwen2.5-72B-Instruct
```

推荐推理/评估配置：

```text
policy_state_mode：covered-evidence-v4b
reward_mode：shaped
reward_evidence_scope：all
profile_granularity：field
output_evidence_mode：askable
max_turns：5
policy_temperature：0.7
policy_top_p：0.9
oracle_temperature：0.0
oracle_top_p：0.9
```

三 seed 平均提问阶段指标：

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

采用口径：`iter_008 + covered-evidence-v4b` 是当前阶段性最终配置。`covered-evidence-v4b` 是推理状态 prompt 改动，不是新的 checkpoint。

## 7. Final-answer benchmark 已完成

项目已经从“只评估提问阶段 reward”推进到“评估澄清对话是否改善最终答案”的阶段。

已经实现：

- `scripts/generate_final_answers.py`：根据 visible context 和可选 clarification rollout 生成最终答案；
- `scripts/evaluate_outputs.py`：deterministic checklist smoke evaluator；
- `scripts/evaluate_outputs_llm_judge.py`：本地 Qwen2.5-72B-Instruct checklist judge；
- `scripts/convert_dolomites_dataset.py`：把官方 DOLOMITES 数据转换成本地 rollout/evaluation environments；
- `data/final_benchmark/`：保存本地教育 dev50 和 DOLOMITES dev50 的 no-clarification / with-clarification 输出与 judge 结果。

本地中文教育 dev50 结果：

```text
candidate：with_best_v4b_clarification
baseline：no_clarification

final mean_coverage：      0.6415 vs 0.4501  上升
final mean_covered_count： 3.7000 vs 2.5400  上升
record direction：         21 improved / 10 regressed / 19 unchanged
```

结论：接受为当前中文教育域阶段性最终效果。best clarification 对最终学习方案 checklist 覆盖有明确正向作用。

DOLOMITES dev50 结果：

```text
candidate：with_best_v4b_clarification
baseline：no_clarification

final mean_coverage：      0.6959 vs 0.7146  下降
final mean_covered_count： 2.0600 vs 2.1800  下降
record direction：         7 improved / 11 regressed / 32 unchanged
```

结论：拒绝作为官方 DOLOMITES 泛化通过结果。当前 best 模型没有零样本泛化到官方 DOLOMITES 通用任务分布。

关键结果文档：

```text
docs/training/final_dev50_benchmark_results.md
data/final_benchmark/staged_final_dev50_benchmark_summary.json
```

## 8. GPU 命令和运行协议已整理

项目已经形成 CPU/GPU 分机边界：

- GPU 机离线，不能访问互联网；
- 用户需要在 GPU 机执行的命令只能写入 `docs/gpu_commands_current.md`；
- GPU 命令优先使用单入口 `bash scripts/run_current_gpu_job.sh`；
- 每次新 GPU 任务必须覆盖 `logs/gpu_current_run.log`；
- GPU job 开始前停止 keep-alive，退出时用 trap 恢复四张 GPU 的 keep-alive；
- 用户报告跑完后，必须先读 gate report、rollout summary、checkpoint metadata 和 `logs/gpu_current_run.log`，再判断是否接受。

当前状态：

```text
docs/gpu_commands_current.md：No GPU action is currently required.
scripts/run_current_gpu_job.sh：no-op
```

## 9. Learning Web Demo 已完成阶段性可用版本

项目已经实现独立于训练脚本的 Web Demo：

```text
目录：learning_web/
后端：FastAPI
前端：静态 HTML/CSS/JS
模型入口：checkpoints/best_proactive_questioner + models/Qwen2.5-72B-Instruct
```

已完成能力：

- CPU mock mode；
- GPU real local-model mode；
- 单 session in-memory dialogue state；
- 自然澄清对话；
- 信息足够时自动进入 finalization；
- 最终方案 Markdown-like 渲染；
- final plan copy/download；
- collected-information panel；
- readiness missing fields 注入下一轮问题 prompt；
- 独立 GPU Web Demo 启动脚本 `learning_web/run_gpu_web_demo.sh`，不替换训练 GPU wrapper；
- education_plan、general_adaptive、blocked 三种模式；
- general adaptive schema generation，由 72B 生成动态信息字段；
- 非学习/不应生成操作方案请求的 scope guard；
- beginner/no-progress stop rule，避免对零基础用户反复追问“不知道”的内容；
- blocked 请求的信息面板状态展示。

Web Demo 启动入口：

```bash
python3 -m learning_web.app --mock --host 127.0.0.1 --port 8080
bash learning_web/run_gpu_web_demo.sh
```

相关文档：

```text
learning_web/README.md
docs/learning_web/progress.md
```

## 10. 测试覆盖已建立

当前项目包含覆盖数据、pipeline、reward、rollout、训练、审计、final-answer、DOLOMITES 转换、GPU wrapper 和 Web Demo 的单元测试。

测试文件包括：

```text
tests/test_validate_tasks.py
tests/test_ppo_dataset.py
tests/test_pipeline.py
tests/test_reward_model.py
tests/test_rollout_episode.py
tests/test_generate_rollout_batch.py
tests/test_format_verl_dataset.py
tests/test_train_precomputed_ppo.py
tests/test_run_serial_training.py
tests/test_run_auto_serial_training.py
tests/test_summarize_rollouts.py
tests/test_audit_rollouts.py
tests/test_compare_rollout_regressions.py
tests/test_filter_training_rows.py
tests/test_evaluate_rollout_gate.py
tests/test_relabel_rollout_rewards.py
tests/test_output_preferences.py
tests/test_behavior_seed_data.py
tests/test_contrastive_behavior_data.py
tests/test_generate_final_answers.py
tests/test_evaluate_outputs_llm_judge.py
tests/test_convert_dolomites_dataset.py
tests/test_oracle_client.py
tests/test_local_model_oracle.py
tests/test_gpu_current_job_script.py
tests/test_learning_web_*.py
```

最近 Web Demo 文档记录的全量测试规模为：

```text
python3 -m unittest discover -s tests -v：205 tests OK
```

本文档创建时没有重新跑全量测试，因为本次只新增/更新文档，没有修改代码或数据。

## 11. 已形成的主要文档体系

当前文档入口：

```text
docs/README.md
```

核心文档：

```text
docs/dataset/schema.md
docs/dataset/pipeline.md
docs/training/README.md
docs/training/final_training_summary.md
docs/training/experiment_log.md
docs/training/issues_and_solutions.md
docs/training/final_dev50_benchmark_results.md
docs/learning_web/progress.md
docs/gpu_commands_current.md
```

重要历史和分析文档：

```text
docs/training/archive/late_turn_failure_analysis.md
docs/training/archive/iter008_iter009_regression_analysis.md
docs/training/archive/iter008_train_row_filter_candidate_analysis.md
docs/training/archive/stop_finish_design.md
docs/training/archive/rft_method_legacy.md
docs/training/improve_method.md
docs/training/serial_training_plan.md
```

Superpowers plans/specs 目录还保留了数据集、训练评估管线、stratified split、askable output preferences、behavior seeding、contrastive seeding 和 Web Demo 的设计/执行记录。

## 12. 当前明确没有完成或不能宣称完成的部分

为了避免交接口径过度，下面这些内容仍不应说成已经完成：

- 不能说已经完成官方 DOLOMITES benchmark 泛化；
- 不能说 PPO/RFT full multi-iteration training 已经稳定；
- 不能从 `iter_009` 或自动 serial training 分支继续训练；
- 不能把 API/DeepSeek 生成的 assistant questions 当作 Qwen PPO trajectories；
- human annotation workflow 尚未实现；
- 更通用的 final-answer 泛化、在线 PPO/GRPO、DPO/IPO/ORPO 或 reranking/preference 方法仍属于后续方向；
- 多用户数据库、账号体系和生产化 Web 部署尚未实现。

当前安全结论：

```text
冻结并交接：checkpoints/best_proactive_questioner + covered-evidence-v4b
保留 rollback：iter_008
暂停继续 GPU 训练：直到 CPU 侧重新设计 reward/update objective 或更稳的偏好训练方法
当前无需 GPU 动作：docs/gpu_commands_current.md 已保持 idle
```
