# verl PPO 训练计划：串行 Rollout 到 PPO Update

本文档描述当前项目采用的训练方式：GPU 机器离线运行，不调用外部 API；使用本地 Qwen2.5-7B-Instruct 作为被训练 policy，使用本地 Qwen2.5-72B-Instruct 作为固定 oracle。

## 1. 为什么采用串行流程

GPU 机器不联网，不能在 PPO 过程中实时调用 DeepSeek/API oracle。因此训练流程改为：

```text
checkpoint_k
→ 生成 rollout batch iter_k
→ 使用 rollout batch 做 PPO update
→ 得到 checkpoint_{k+1}
→ 用 checkpoint_{k+1} 重新生成下一批 rollout
```

关键原则：每一轮 PPO update 后，下一批 rollout 必须由更新后的 policy checkpoint 重新生成，保证 trajectories 尽量 on-policy。

## 2. 当前已验证的前置步骤

本地模型：

```text
policy: models/Qwen2.5-7B-Instruct
oracle: models/Qwen2.5-72B-Instruct
```

单条 rollout smoke 已通过，小批量 batch smoke 已通过。

## 3. 生成 rollout batch

不加载大模型的本地控制流测试：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.jsonl --output-dir /tmp/rollout_batch_smoke --iteration 0 --policy mock --oracle echo --limit 2 --max-turns 2
```

真实小批量 smoke：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.jsonl --output-dir data/rollouts --iteration 0 --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 2 --max-turns 2 --resume
```

正式训练前建议先生成 8 条：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_train.jsonl --output-dir data/rollouts --iteration 0 --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 8 --max-turns 5 --resume
```

后续目标 batch 可设为 256：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_train.jsonl --output-dir data/rollouts --iteration 0 --policy qwen --model-path models/Qwen2.5-7B-Instruct --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 256 --max-turns 5 --resume
```

脚本会逐条打印进度：

```text
rolling out edu_xxxxxx (n/N)
wrote edu_xxxxxx reward_sum=... to data/rollouts/iter_000.jsonl
```

## 4. 查看 rollout 质量

```bash
python3 scripts/summarize_rollouts.py data/rollouts/iter_000.jsonl --examples 2
```

关注指标：

- `records`
- `total_turns`
- `mean_reward_sum`
- `mean_reward_per_turn`
- `mean_coverage`
- `reward_zero_turns`

如果 `reward_zero_turns` 很高，说明 policy 提问没有命中 evidence，或者 local oracle 输出 evidence index 不稳定，需要先修 prompt/oracle，再进入 PPO。

## 5. 把 rollout 转成逐 turn PPO 样本

当前已经实现 `scripts/format_verl_dataset.py`。它会把每条 trajectory 拆成逐 turn 样本：

- `prompt`：当轮 Qwen policy 看到的上下文；
- `response`：Qwen policy 实际生成的问题；
- `reward_score`：该问题获得的新 evidence 奖励；
- `reward_model.ground_truth`：同一个预计算 reward，便于后续 reward entry 或训练入口读取；
- `extra_info`：样本 id、turn、oracle answer、evidence indices、checkpoint 等调试信息。

生成 JSONL，方便人工检查：

```bash
python3 scripts/format_verl_dataset.py --input data/rollouts/iter_000.jsonl --output data/verl/iter_000_train.jsonl
```

生成 parquet，方便后续 verl/训练入口读取：

```bash
python3 scripts/format_verl_dataset.py --input data/rollouts/iter_000.jsonl --output data/verl/iter_000_train.parquet
```

脚本会输出逐条进度：

```text
loading rollout file: data/rollouts/iter_000.jsonl
loaded rollout records: 8
formatting edu_000001 (1/8) turns=5 reward_sum=4
wrote rows: 40
mean_reward_per_turn: 0.6750
output: data/verl/iter_000_train.parquet
```

注意：这个 parquet 是预生成 response/reward 的逐 turn 数据。vanilla verl `main_ppo` 默认会从 prompt 重新 rollout response；如果直接把这个 parquet 作为普通 prompt dataset 使用，会丢掉我们已经生成好的 `response` 和对应 reward。要严格执行当前串行方案，下一步需要做二选一：

1. 写一个自定义 PPO update 入口，显式消费 `prompt + response + reward_score`。
2. 改成 verl 在线 rollout/reward 入口，让 reward function 在生成后调用本地 oracle；但这会重新引入 7B policy、critic、72B oracle 的显存调度问题。

当前项目优先走第 1 条，因为它符合“先生成一批对话，再训练一个 batch，然后用新 checkpoint 生成下一批”的串行流程。

## 6. PPO update smoke

当前已经实现 `scripts/train_precomputed_ppo.py`。它读取 `data/verl/iter_000_train.parquet`，对预生成 `response` 的 token logprob 做 PPO-style clipped update，并保存新的 policy checkpoint。

这个脚本不会重新 rollout；它消费的是已经由 `checkpoint_k` 生成好的 `prompt + response + reward_score`。训练开始时会先缓存 `old_logprob`，然后按 PPO clipped ratio、reward advantage 和 reference KL 进行更新。

先跑 tiny smoke，只取 8 个 turn：

```bash
python3 scripts/train_precomputed_ppo.py --input data/verl/iter_000_train.parquet --model-path models/Qwen2.5-7B-Instruct --output-dir checkpoints/pig_qwen7b_iter_001_smoke --limit-rows 8 --batch-size 1 --epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing
```

如果 tiny smoke 正常保存 checkpoint，再跑完整 40 个 turn 的 smoke：

```bash
python3 scripts/train_precomputed_ppo.py --input data/verl/iter_000_train.parquet --model-path models/Qwen2.5-7B-Instruct --output-dir checkpoints/pig_qwen7b_iter_001 --batch-size 1 --epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing
```

脚本会输出：

```text
loading rows: data/verl/iter_000_train.parquet
loaded rows: 40
reward_mean=0.6750 reward_min=0.0000 reward_max=1.0000
loading tokenizer/model: models/Qwen2.5-7B-Instruct
encoding rows
encoded rows: 40
caching old/reference logprobs
cached batch 1/40
epoch 1/1
step=1 epoch=1 batch=1/40 loss=... policy_loss=... kl=... clip=... ratio=... grad_norm=...
saving checkpoint: checkpoints/pig_qwen7b_iter_001
done
```

如果显存不足，优先把 `--limit-rows` 降到 2 或 4 做 smoke；如果仍然不足，再去接 LoRA/PEFT 或 FSDP。当前环境里 PEFT 导入和 transformers 版本有冲突，所以先用全参数 tiny smoke。4 张 H200 中单张 H200 理论上足够跑这个小 batch。

下一轮 rollout 用新 checkpoint：

```bash
python3 scripts/generate_rollout_batch.py --input data/ppo_train.jsonl --output-dir data/rollouts --iteration 1 --policy qwen --model-path checkpoints/pig_qwen7b_iter_001 --oracle local-model --oracle-model-path models/Qwen2.5-72B-Instruct --limit 8 --max-turns 5 --resume
```

然后继续转换：

```bash
python3 scripts/format_verl_dataset.py --input data/rollouts/iter_001.jsonl --output data/verl/iter_001_train.parquet
```

## 7. 自动串行多轮训练

手动运行每一轮只适合调试。当前已经实现 `scripts/run_serial_training.py`，自动串起：

```text
rollout -> summarize -> format -> ppo_update -> next checkpoint
```

从 base 模型开始自动跑 3 轮 smoke：

```bash
python3 scripts/run_serial_training.py --input data/ppo_train.jsonl --rollout-dir data/rollouts --verl-dir data/verl --checkpoint-root checkpoints/pig_qwen7b_serial --initial-model-path models/Qwen2.5-7B-Instruct --oracle-model-path models/Qwen2.5-72B-Instruct --start-iteration 0 --num-iterations 3 --limit 8 --max-turns 5 --reward-mode shaped --train-batch-size 1 --train-epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing --resume
```

先只打印将要执行的命令，不启动大模型：

```bash
python3 scripts/run_serial_training.py --input data/ppo_train.jsonl --rollout-dir data/rollouts --verl-dir data/verl --checkpoint-root checkpoints/pig_qwen7b_serial --initial-model-path models/Qwen2.5-7B-Instruct --oracle-model-path models/Qwen2.5-72B-Instruct --start-iteration 0 --num-iterations 1 --limit 8 --max-turns 5 --reward-mode shaped --train-batch-size 1 --train-epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing --resume --dry-run
```

如果已经手动完成了 `iter_0`，并保存了 `checkpoints/pig_qwen7b_iter_001`，想从 `iter_1` 继续，可以先使用一个新 checkpoint root，并把已有 checkpoint 放到 root 下的 `iter_001` 位置：

```bash
mkdir -p checkpoints/pig_qwen7b_serial && cp -a checkpoints/pig_qwen7b_iter_001 checkpoints/pig_qwen7b_serial/iter_001
```

然后从 `start-iteration 1` 继续：

```bash
python3 scripts/run_serial_training.py --input data/ppo_train.jsonl --rollout-dir data/rollouts --verl-dir data/verl --checkpoint-root checkpoints/pig_qwen7b_serial --initial-model-path models/Qwen2.5-7B-Instruct --oracle-model-path models/Qwen2.5-72B-Instruct --start-iteration 1 --num-iterations 2 --limit 8 --max-turns 5 --reward-mode shaped --train-batch-size 1 --train-epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing --resume
```

脚本每个阶段都会先打印 stage 和完整命令；任何子命令失败时会立即停止，保留已经写出的 rollout/checkpoint，之后可以带 `--resume` 继续。

## 8. 进度输出要求

所有长时间脚本必须输出：

- 当前阶段名
- 当前处理样本编号和总数
- 当前样本 id
- reward summary
- 输出文件路径
- resume 时跳过了哪些 id

当前 `generate_rollout_batch.py` 已满足逐条进度打印和 checkpoint append 写入。

## 9. Shaped reward 训练建议

当前默认兼容旧 binary reward，但正式继续训练建议使用 shaped reward：

```text
新 evidence: +1.0
重复 evidence: -0.2
没有 evidence / 证据外回答: -0.5
```

这样可以明确惩罚重复追问和无效追问，同时保留 `binary_reward` 指标用于和旧结果对比。

从已有 `checkpoints/pig_qwen7b_serial/iter_005` 继续跑 64 条 shaped reward smoke：

```bash
python3 scripts/run_serial_training.py --input data/ppo_train.jsonl --rollout-dir data/rollouts_shaped_mid --verl-dir data/verl_shaped_mid --checkpoint-root checkpoints/pig_qwen7b_serial --initial-model-path models/Qwen2.5-7B-Instruct --oracle-model-path models/Qwen2.5-72B-Instruct --start-iteration 5 --num-iterations 2 --limit 64 --max-turns 5 --reward-mode shaped --train-batch-size 1 --train-epochs 1 --learning-rate 1e-6 --clip-range 0.2 --kl-coef 0.02 --device cuda:0 --torch-dtype bfloat16 --gradient-checkpointing --resume
```

跑完后比较 shaped 与 binary 指标：

```bash
python3 scripts/summarize_rollouts.py data/rollouts_shaped_mid/iter_005.jsonl --examples 2
python3 scripts/summarize_rollouts.py data/rollouts_shaped_mid/iter_006.jsonl --examples 2
```
