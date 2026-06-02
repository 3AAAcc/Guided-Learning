# Qwen-RFT 主动信息收集方法说明

本项目当前只实现论文提出的新方法：使用 PPO/RFT 训练 Qwen，让模型在用户请求信息不完整时主动提问，收集隐藏信息，而不是直接生成最终答案。

## 1. 角色分工

- **Qwen policy**：被训练的 assistant。它只能看到 `o+i` 和已有对话历史，每轮只提出一个澄清问题。
- **User Oracle**：固定的环境模拟用户。它能看到隐藏的 `p+s` 和 evidence items，根据 Qwen 的问题回答。
- **Reward code**：根据 oracle 返回的 `evidence_indices` 给 Qwen 的问题打逐轮 reward。
- **Final writer / judge**：信息收集结束后，用固定 writer 生成最终答案，再用 checklist judge 评分。

重要边界：DeepSeek/API 生成的 assistant 对话不是 Qwen 的 PPO 轨迹，不能用来代表 Qwen 的提问能力。DeepSeek/API 可以做 oracle 或 judge，但不能替代被训练的 Qwen policy。

## 2. 当前已有数据

原始任务数据：

```text
data/tasks.jsonl
```

每条样本是教育场景的 `<o,p,i,s>`：

- `o+i`：Qwen 可见的显式信息
- `p+s`：Qwen 不可见的隐藏信息，只给 oracle/reward 使用

PPO split 文件已经生成：

```text
data/ppo_train.jsonl  # 400 条，用于训练
data/ppo_dev.jsonl    # 50 条，用于验证
data/ppo_test.jsonl   # 50 条，用于最终测试
```

重新生成命令：

```bash
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_train.jsonl --split train
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_dev.jsonl --split dev
python3 scripts/build_ppo_dataset.py --input data/tasks.jsonl --output data/ppo_test.jsonl --split test
```

每条 PPO 记录包含：

- `visible`：暴露给 Qwen 的 `objective` 和 `user_input`
- `hidden`：给 oracle/reward 使用的 `profile` 和 `output_spec`
- `evidence_items`：从隐藏信息中拆出的编号 evidence
- `initial_policy_prompt`：只包含可见信息的 Qwen 初始 prompt
- `turn_budget`：当前为 5，和论文设置一致

## 3. 训练目标

PPO 训练时，Qwen 必须在线生成问题：

```text
Qwen 看到 E=<o,i> 和历史 D_{t-1}
→ 生成问题 q_t
→ Oracle 根据隐藏 I=<p,s> 回答 a_t，并返回 evidence_indices
→ reward code 给 q_t 打分
→ 收集 trajectories
→ PPO 更新 Qwen
```

不能使用预生成的 DeepSeek assistant 问题作为 Qwen PPO 训练轨迹，因为那不是 Qwen 当前 policy 的行为。

## 4. 已下载的 Qwen 模型

本地 checkpoint：

```text
models/Qwen2.5-7B-Instruct
```

本地校验结果：

- model type：`qwen2`
- hidden layers：`28`
- hidden size：`3584`
- tokenizer：`Qwen2TokenizerFast`
- 目录大小：约 `15G`

当前先使用 `Qwen2.5-7B-Instruct` 作为初始 policy，因为它更适合先跑通中文对话式提问 rollout。如果后续要严格对齐论文中的 base model，可以再下载 `Qwen2.5-7B`。

## 5. 硬件说明

目标训练机器：4 张 NVIDIA H200，并且有 CUDA 环境。

论文参考设置：

- 模型：Qwen-2.5-7B
- 训练轮数：3 epochs
- 每个 episode 最多 5 轮
- batch size：256 episodes
- minibatch size：16
- PPO clip：0.2
- actor learning rate：`2e-5`
- critic learning rate：`1e-4`
- gradient norm clipping：1.0

4 张 H200 理论上可以尝试接近论文设置；如果 verl 报显存压力，再降低 rollout batch size 或使用 gradient accumulation。

注意：当前这个 shell 里 PyTorch 可用，但 CUDA 不可见：

```text
torch.cuda.is_available() == False
```

所以真实 Qwen 7B rollout 需要在 CUDA 可见的训练节点上跑。

## 6. 命令顺序：离线 GPU smoke，再 PPO

GPU 机器不联网，所以主流程不再使用 `--oracle api`，而是使用本地 72B oracle。实际执行时，6.1、6.2、6.4 是关键步骤；6.3 是不加载大模型的本地控制流排错命令。

### 6.1 检查 CUDA 是否可见

在 H200 训练节点上先跑：

```bash
python3 -c 'import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())'
```

预期：

```text
True
4
```

如果这里不是 `True` 和 `4`，不要进入 Qwen rollout 或 verl 训练，先修 CUDA 环境。

### 6.2 检查 7B policy 和 72B oracle checkpoint

检查 7B policy：

```bash
python3 -c 'from transformers import AutoConfig, AutoTokenizer; p="models/Qwen2.5-7B-Instruct"; cfg=AutoConfig.from_pretrained(p, local_files_only=True); tok=AutoTokenizer.from_pretrained(p, local_files_only=True); print(cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size); print(type(tok).__name__)'
```

检查 72B oracle：

```bash
python3 -c 'from transformers import AutoConfig, AutoTokenizer; p="models/Qwen2.5-72B-Instruct"; cfg=AutoConfig.from_pretrained(p, local_files_only=True); tok=AutoTokenizer.from_pretrained(p, local_files_only=True); print(cfg.model_type, cfg.num_hidden_layers, cfg.hidden_size); print(type(tok).__name__)'
```

预期分别类似：

```text
qwen2 28 3584
Qwen2TokenizerFast
qwen2 80 8192
Qwen2TokenizerFast
```

### 6.3 跑 mock policy + echo oracle 的本地控制流 smoke

这一步不加载 7B/72B，只验证 episode 控制流、reward 更新和 trajectory 写出：

```bash
python3 scripts/rollout_qwen_episode.py --input data/ppo_dev.jsonl --output /tmp/mock_policy_echo_oracle_dev1.jsonl --policy mock --oracle echo --limit 1 --max-turns 2
```

查看输出：

```bash
sed -n '1p' /tmp/mock_policy_echo_oracle_dev1.jsonl
```

预期：有 1 条 trajectory，里面包含 `turns`，每轮有 `prompt`、`question`、`answer`、`evidence_indices`、`reward`、`new_evidence_indices`。

### 6.4 跑真实 Qwen 7B policy + 本地 Qwen 72B oracle 的 rollout smoke

这是进入 PPO 前最关键的离线 smoke。它不需要联网。

```bash
python3 scripts/rollout_qwen_episode.py --input data/ppo_dev.jsonl --output /tmp/qwen_policy_local_oracle_dev1.jsonl --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 1 --max-turns 2
```

查看输出：

```bash
sed -n '1p' /tmp/qwen_policy_local_oracle_dev1.jsonl
```

预期：

- 1 条 dev trajectory
- 2 轮以内
- `question` 是本地 Qwen 7B 生成的
- `answer` 是本地 Qwen 72B oracle 根据 hidden evidence 回答的
- `evidence_indices` 是 72B oracle 返回的证据编号
- `reward` 是根据 evidence 是否新命中计算出来的

### 6.5 进入 verl PPO 配置

只有当 6.4 成功后，才进入 verl PPO 配置。原因是：如果单条真实 Qwen rollout 都不能稳定跑，直接写 PPO 配置没有意义。

verl 阶段要做的是：

1. 把 `data/ppo_train.jsonl` 转成 verl 接受的 prompt dataset。
2. 写 reward entry 或 batch rollout 入口：使用本地 72B oracle，不调用 API。
3. 写 PPO 配置：模型路径、actor/critic、batch size、learning rate、PPO clip 等。
4. 先跑 tiny PPO smoke：例如 2 条样本、1 个 update。
5. 再跑完整 train split。

## 7. 当前已实现模块

- `scripts/build_ppo_dataset.py`：构造 PPO split 数据
- `scripts/oracle_client.py`：固定 User Oracle
- `scripts/reward_model.py`：evidence reward state
- `scripts/rollout_qwen_episode.py`：episode rollout 控制流，支持 mock policy 和本地 Qwen policy

## 8. 验证命令

每次改动后运行：

```bash
python3 -m unittest discover -s tests -p 'test*.py' -v
python3 scripts/validate_tasks.py data/tasks.jsonl
```


## 9. 本地 Oracle 模型

已下载本地 oracle checkpoint：

```text
models/Qwen2.5-72B-Instruct
```

本地校验结果：

- safetensors 分片数：37
- 目录大小：约 `136G`
- model type：`qwen2`
- hidden layers：`80`
- hidden size：`8192`
- tokenizer：`Qwen2TokenizerFast`

后续计划：使用 `Qwen2.5-7B-Instruct` 作为被训练 policy，使用 `Qwen2.5-72B-Instruct` 作为固定本地 oracle。训练循环采用串行流程：当前 policy 生成 rollout batch，本地 oracle 回答并返回 evidence indices，保存 trajectories，然后对 7B policy 做 PPO update。


## 10. 已完成的本地 7B+72B Rollout Smoke

已在 GPU 节点成功运行：

```bash
python3 scripts/rollout_qwen_episode.py --input data/ppo_dev.jsonl --output /tmp/qwen_policy_local_oracle_dev1.jsonl --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 1 --max-turns 2
```

输出结果说明：

- 7B policy 成功生成 2 轮问题
- 72B local oracle 成功返回自然语言回答和 `evidence_indices`
- reward 正常计算
- `reward_sum = 2`
- `unique_evidence_coverage = 0.3333`

这说明离线本地 rollout 闭环已经可用。下一步是把单条 rollout 扩展为 batch rollout，并按 iteration 保存 trajectories，供 PPO update 使用。


## 11. Batch Rollout 命令

单条 smoke 通过后，用 batch rollout 脚本按 iteration 生成 trajectories。脚本会逐条 append 写入 JSONL，并支持 `--resume`，中途失败不会丢掉已完成样本。

不加载大模型的本地 batch smoke：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.jsonl --output-dir /tmp/rollout_batch_smoke --iteration 0 --policy mock --oracle echo --limit 2 --max-turns 2
```

真实 7B policy + 72B local oracle 的小批量 smoke：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.jsonl --output-dir data/rollouts --iteration 0 --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 2 --max-turns 2 --resume
```

正式生成某一轮训练 rollout 时，把 `--limit 2` 去掉或改成目标 batch 大小，例如 256：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_train.jsonl --output-dir data/rollouts --iteration 0 --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 256 --max-turns 5 --resume
```

输出文件：

```text
data/rollouts/iter_000.jsonl
```

每条 trajectory 都会记录：

- `iteration`
- `policy_checkpoint`
- `oracle_checkpoint`
- 每轮 `prompt/question/answer/evidence_indices/reward`
- episode 级别的 `reward_sum` 和 `unique_evidence_coverage`

## 10. 2026-05-25 训练诊断结论：显式覆盖状态优于继续小步训练

当前训练实验显示，直接沿 precomputed PPO-style update 继续训练并不稳定：

- 64 样本 binary / shaped 分支稳定但无明确提升。
- 256 样本 shaped 分支在 dev 上小幅提升，但在 test 上退化。
- 第二轮 shaped 更新 `iter_007` 在 dev 上退化。
- 只使用 `reward_score=1.0` 的正例 RFT 退化。
- 只使用纯新证据、单 evidence 正例的保守 RFT 仍低于起点。

关键观察是：policy 前 1-3 轮通常能问到高价值信息，但第 4-5 轮经常围绕已回答的信息槽继续追问，出现重复、重叠或无 evidence 的问题。这不是上下文窗口不够导致的；实际第 5 轮 prompt 通常只有数百 token，远低于 Qwen 上下文长度。问题更像是 policy 没有稳定维护“已覆盖信息槽”的对话状态。

为此加入了一个可开关的 rollout/prompt 机制：

```text
--policy-state-mode covered-evidence
```

该模式在每轮 prompt 中加入已经从用户回答中获得的信息槽名称，例如：

```text
已覆盖信息槽：可投入时间、学习偏好
下一轮问题必须避开已覆盖信息槽。
```

注意：该状态只显示已覆盖槽位名称，不显示隐藏答案，也不提前列出当前样本所有未覆盖 hidden evidence。

### 10.1 对照结果

当前最稳 checkpoint 是：

```text
checkpoints/pig_qwen7b_serial/iter_005
```

在不训练、只启用 `--policy-state-mode covered-evidence` 的情况下，dev/test 都改善：

```text
旧 dev 基线 serial/iter_005:
mean_binary_reward_per_turn=0.6720
mean_coverage=0.3577
repeated_turns=89
no_evidence_turns=22

新 dev serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7120
mean_coverage=0.3577
repeated_turns=80
no_evidence_turns=18

旧 test 基线 serial/iter_005:
mean_binary_reward_per_turn=0.6960
mean_coverage=0.3672
repeated_turns=85
no_evidence_turns=24

新 test serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7400
mean_coverage=0.3771
repeated_turns=79
no_evidence_turns=18
```

### 10.2 当前建议

短期内不要继续沿 `checkpoints/pig_qwen7b_shaped_256/iter_006` 或 `iter_007` 训练。后续主线应切到显式 coverage tracking：

1. 使用 `checkpoints/pig_qwen7b_serial/iter_005 + --policy-state-mode covered-evidence` 作为当前最佳 rollout/eval 配置。
2. 若重新训练，应先用 covered-evidence 状态重新生成 rollout，再比较训练是否有稳定增益。
3. 考虑加入 stop/finish 动作，避免第 5 轮为了凑满轮数而追问低价值信息。
