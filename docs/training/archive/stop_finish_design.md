# STOP / Finish 动作设计方案

本文设计 proactive information gathering 训练原型中的 STOP / finish 动作，用于解决第 4-5 轮低价值追问、重复追问和 no-evidence turn 增加的问题。

## 1. 设计动机

当前最有效的改进是显式覆盖状态：

```text
--policy-state-mode covered-evidence
```

它能让模型看到已经覆盖的信息槽，显著降低重复提问。但阶段 B 结果也暴露了新问题：继续训练后 repeated turns 下降，但 no-evidence turns 增加，且主要集中在后期。

Test turn-level 对照：

```text
旧 test serial/iter_005 + covered-evidence no-evidence:
turn4: 0.060
turn5: 0.160

新 test state_256/iter_006 + covered-evidence no-evidence:
turn4: 0.140
turn5: 0.180
```

这说明模型在后期经常已经没有足够明确的高价值问题，但仍被强制问满 5 轮。STOP / finish 动作的目标是允许 policy 在信息已足够或剩余问题低价值时提前结束。

## 2. 核心原则

STOP 不是最终答案生成。它只表示：

```text
我已经收集到足够信息，可以停止澄清提问，进入后续方案生成阶段。
```

在当前原型中，STOP 后 episode 结束；暂不生成最终学习方案。

设计边界：

- policy 每轮只能输出一个澄清问题或一个 STOP 标记。
- STOP 不应在第 1-2 轮轻易出现。
- STOP 应主要用于第 4-5 轮避免低价值追问。
- STOP 不读取 hidden evidence 答案，只基于 visible 信息、历史对话和已覆盖槽位状态判断。
- 初期先做 rollout/eval 实验，不直接进入训练。

## 3. STOP 输出格式

建议使用一个严格、易解析的中文标记：

```text
停止提问
```

兼容解析时也接受以下形式：

```text
STOP
停止
不再提问
```

内部统一归一化为：

```text
STOP
```

选择中文主标记的原因：当前 policy prompt 和数据均为中文，`停止提问` 更容易被 Qwen 按指令输出；内部仍可用 `STOP` 便于代码处理。

## 4. Prompt 设计

新增可开关参数：

```text
--allow-stop
```

当启用时，policy prompt 追加规则。v1 曾在所有轮次都追加 STOP 规则，实际 dev 结果显示会干扰第 4 轮以前的提问，因此已改为 v2：只有到达 `--min-stop-turn` 后才暴露 STOP 选项。

```text
如果已有信息已经足够制定个性化方案，或者下一轮只能重复已覆盖信息槽/询问低价值细节，请输出“停止提问”。
否则，只输出一个最有价值的澄清问题。
```

与 covered-evidence 联用时，推荐 prompt 状态包含：

```text
已覆盖信息槽：可投入时间、学习偏好、已有基础
下一轮问题必须避开已覆盖信息槽。
如果剩余未明确信息不足以支持一个高价值澄清问题，请输出“停止提问”。
```

## 5. Episode 控制流

当前控制流：

```text
for turn in 1..max_turns:
    policy 生成 question
    oracle 回答
    reward 根据 evidence 打分
```

加入 STOP 后：

```text
for turn in 1..max_turns:
    policy 输出 action
    if action 是 STOP:
        记录 stop_turn
        stopped_by_policy = true
        episode 结束
    else:
        oracle 回答
        reward 根据 evidence 打分
```

trajectory 新增字段：

```text
stopped_by_policy: bool
stop_turn: int | null
stop_text: str | null
```

每轮 turn 仍保留 question/action。STOP 本身不作为普通 oracle turn，不调用 oracle。

## 6. Reward 设计

### 6.1 第一阶段：只评估，不训练 STOP

先不对 STOP 赋训练 reward，只看 rollout 指标：

- mean_turns 是否下降；
- mean_binary_reward_per_turn 是否上升；
- mean_coverage 是否保持；
- repeated_turns 是否下降；
- no_evidence_turns 是否下降；
- stopped_by_policy 比例；
- stop_turn 分布。

这一阶段目标是验证 prompt 机制是否能让模型自然在后期停下来。

### 6.2 第二阶段：如需训练，再设计 STOP reward

候选 STOP reward：

```text
合理 STOP: +0.2
过早 STOP: -0.5
```

合理 STOP 的启发式条件可以是：

- 已覆盖 evidence 数量 >= 4；或
- 已覆盖 profile_field 中至少包含 3 个关键槽：已有基础、目标、时间、偏好、限制；或
- 最近一轮 reward <= 0 且当前 turn >= 4。

过早 STOP 条件：

- turn <= 2；或
- 已覆盖 evidence 数量 < 3。

注意：这只是后续训练候选，不建议第一版直接加入训练。

## 7. 评估设计

第一版只做 prompt/eval 实验，和当前最佳配置对照。

当前最佳候选：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
```

稳健基线：

```text
checkpoint: checkpoints/pig_qwen7b_serial/iter_005
policy_state_mode: covered-evidence
reward_mode: shaped
```

建议先评估 dev：

```text
state_256/iter_006 + covered-evidence + allow-stop
```

如果 dev 有改善，再评估 test。

关键对照指标：

```text
mean_turns
mean_binary_reward_per_turn
mean_coverage
reward_negative_turns
repeated_turns
no_evidence_turns
stopped_by_policy_rate
stop_turn_distribution
```

判断标准：

- no_evidence_turns 明显下降；
- repeated_turns 不上升；
- mean_coverage 不明显下降；
- mean_binary_reward_per_turn 不下降；
- stop 主要发生在 turn4/turn5，而不是 turn1/turn2。

## 8. 第一版 dev 结果与问题

第一版 STOP 在 dev 上的评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
allow_stop: true
min_stop_turn: 未限制，prompt 从早期轮次就包含 STOP 指令
output: data/eval_rollouts_state_256_stop/iter_006.jsonl
```

结果：

```text
无 STOP dev 参考:
mean_turns=5.0000
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
repeated_turns=70
no_evidence_turns=23

STOP v1 dev:
mean_turns=4.7400
mean_binary_reward_per_turn=0.7004
mean_coverage=0.3423
repeated_turns=58
no_evidence_turns=27
stopped_by_policy_records=8
stopped_by_policy_rate=0.1600
mean_stop_turn=4.3750
stop_turn_counts={4: 5, 5: 3}
```

结论：v1 虽然减少了 repeated turns，但 binary reward、coverage 和 no-evidence 都变差。主要问题不是 STOP 本身不可行，而是 STOP 指令过早进入 prompt，干扰了模型后期继续寻找新 evidence 的行为，并且第 4 轮停止偏早。

## 9. 第二版实现：延迟暴露 STOP

v2 新增参数：

```text
--min-stop-turn 5
```

核心策略：

- 默认不启用 STOP，保持旧行为。
- 启用 `--allow-stop` 后，`turn < min_stop_turn` 时 prompt 中完全不出现 STOP 指令。
- 只有 `turn >= min_stop_turn` 时，prompt 才允许输出 `停止提问`。
- 解析层也只在 `turn >= min_stop_turn` 时接受 STOP，避免早停。

这等价于先保留前 4 轮正常澄清能力，只在第 5 轮允许模型判断是否继续问一个高价值问题，或停止避免低价值追问。

## 10. 当前代码改动范围

已完成的最小改动：

1. `scripts/build_ppo_dataset.py`
   - `format_stop_instruction(history, allow_stop=False, min_stop_turn=5)`。
   - `build_policy_prompt(..., allow_stop=False, min_stop_turn=5)`。
   - 第 5 轮前不出现 STOP 指令；到达阈值后才把输出规则改为“问题或停止提问”。

2. `scripts/rollout_qwen_episode.py`
   - 增加 STOP 文本解析函数 `is_stop_action(text)`。
   - `rollout_episode(..., allow_stop=False, min_stop_turn=5)` 支持 policy 输出 STOP 后提前结束。
   - trajectory 增加 `stopped_by_policy`、`stop_turn`、`stop_text`、`allow_stop`、`min_stop_turn`。

3. `scripts/generate_rollout_batch.py`
   - CLI 增加 `--allow-stop`、`--min-stop-turn` 并透传。

4. `scripts/run_serial_training.py`
   - 预留 `--allow-stop`、`--min-stop-turn` 透传，后续训练时可用。

5. `scripts/summarize_rollouts.py`
   - 增加 STOP 统计：`stopped_by_policy_records`、`mean_stop_turn`、`stop_turn_counts`。

6. tests
   - prompt 包含 STOP 指令但不影响默认 prompt；
   - 第 5 轮前不出现 STOP 指令；
   - STOP action 不调用 oracle；
   - summarize 能统计 STOP。

本地 CPU 验证：

```text
python3 -m unittest discover -s tests -v
Ran 69 tests
OK
```

CPU mock rollout 烟测也已通过：

```text
python3 scripts/generate_rollout_batch.py --input data/ppo_dev.jsonl --output-dir /tmp/gl_stop_v2_smoke --iteration 0 --policy mock --oracle echo --limit 1 --max-turns 5 --reward-mode shaped --policy-state-mode covered-evidence --allow-stop --min-stop-turn 5 --resume
python3 scripts/summarize_rollouts.py /tmp/gl_stop_v2_smoke/iter_000.jsonl --examples 1
```

下一步只做 GPU dev 评估，不训练：

```text
state_256/iter_006 + covered-evidence + allow-stop + min-stop-turn=5
```


## 11. 风险与防护

风险 1：模型过早 STOP，导致 coverage 下降。

防护：v2 使用 `--min-stop-turn 5`，第 5 轮前 prompt 中完全不出现 STOP 指令，解析层也不接受 STOP。

风险 2：STOP 解析误伤普通问题。

防护：只接受短文本 STOP 标记，例如 `停止提问`、`STOP`、`停止`、`不再提问`。长句中出现“停止”不直接判为 STOP。

风险 3：平均 per-turn 指标虚高。

防护：同时看 `mean_coverage`、`mean_turns`、`mean_reward_sum`、`stopped_by_policy_rate`，不只看 per-turn reward。

风险 4：STOP 只减少轮数但不提升质量。

防护：dev 评估必须对照无 STOP 参考。如果 `mean_binary_reward_per_turn` 或 `mean_coverage` 下降，则不进入 test，也不把 STOP 纳入训练主线。

## 12. 推荐实施顺序

1. 使用 v2 配置做 GPU dev 评估：`state_256/iter_006 + covered-evidence + allow-stop + min-stop-turn=5`。
2. 如果 dev 同时满足 binary reward 不降、coverage 不明显降、no-evidence 不升，再做 GPU test 评估。
3. 如果 dev 仍然变差，停止 STOP 分支，回到 `state_256/iter_006 + covered-evidence`，重点分析 no-evidence 样本和 reward/data 构造。
4. 只有 dev/test 都合格后，才考虑设计 STOP reward 并进入训练。

## 13. STOP v2 dev 结果

GPU dev 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
allow_stop: true
min_stop_turn: 5
output: data/eval_rollouts_state_256_stop_v2/iter_006.jsonl
```

结果：

```text
无 STOP dev 参考:
mean_turns=5.0000
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
repeated_turns=70
no_evidence_turns=23

STOP v2 dev:
mean_turns=4.9200
mean_binary_reward_per_turn=0.7236
mean_coverage=0.3745
repeated_turns=66
no_evidence_turns=22
stopped_by_policy_records=4
stopped_by_policy_rate=0.0800
mean_stop_turn=5.0000
stop_turn_counts={5: 4}
```

CPU turn-level 诊断：

```text
无 STOP dev turn5: n=50 pos=21 no=6 repeated=29 no_rate=0.120 repeated_rate=0.580
STOP v2 dev turn5: n=46 pos=24 no=4 repeated=24 no_rate=0.087 repeated_rate=0.522
STOP ids: edu_000174, edu_000382, edu_000383, edu_000482
```

结论：STOP v2 在 dev 上通过第一阶段判断。它没有产生第 4 轮早停，停止全部发生在第 5 轮；同时 binary reward、coverage、repeated turns、no-evidence turns 均优于无 STOP dev 参考。下一步可以做 test 评估，但仍不进入训练。

## 14. STOP v2 test 结果

GPU test 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
allow_stop: true
min_stop_turn: 5
output: data/test_rollouts_state_256_stop_v2/iter_006.jsonl
```

结果：

```text
无 STOP test 参考:
mean_turns=5.0000
mean_binary_reward_per_turn=0.7520
mean_coverage=0.3724
mean_reward_sum=3.3740
repeated_turns=65
no_evidence_turns=23
new_evidence_mentions=221

STOP v2 test:
mean_turns=4.9000
mean_binary_reward_per_turn=0.7388
mean_coverage=0.3617
mean_reward_sum=3.2500
repeated_turns=61
no_evidence_turns=19
new_evidence_mentions=214
stopped_by_policy_records=5
stopped_by_policy_rate=0.1000
mean_stop_turn=5.0000
stop_turn_counts={5: 5}
```

CPU turn-level 诊断：

```text
无 STOP test turn5: n=50 pos=22 no=9 repeated=31 no_rate=0.180 repeated_rate=0.620
STOP v2 test turn5: n=45 pos=13 no=10 repeated=26 no_rate=0.222 repeated_rate=0.578
STOP ids: edu_000192, edu_000294, edu_000492, edu_000498, edu_000500
```

结论：STOP v2 在 dev 上看起来有效，但 test 上没有泛化。它减少了 repeated turns 和 no-evidence turns，但 binary reward、coverage、mean reward sum 和 new evidence mentions 都下降。尤其第 5 轮剩余问题的 positive 数量明显下降，说明仅靠 prompt 允许 STOP 没有稳定改善后期提问质量。

当前决策：STOP v2 不作为主配置，不进入训练。主候选保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence
```

下一步应转向分析第 4-5 轮 no-evidence / repeated 样本，或改进 reward/data 构造，而不是继续训练 STOP 分支。

