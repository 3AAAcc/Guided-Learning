# 训练中遇到的问题与解决方法

本文记录 proactive information gathering 训练原型中已经观察到的问题、尝试过的解决方案、实验结果和当前推荐路线。

## 1. 背景

项目目标是训练一个本地 Qwen2.5-7B-Instruct policy，让它在教育场景中面对信息不完整的用户请求时，先主动提出澄清问题，而不是直接生成最终学习方案。

当前交互结构是：

```text
policy checkpoint
-> policy 根据 visible 信息和历史对话生成澄清问题
-> 本地 Qwen2.5-72B-Instruct oracle 根据 hidden evidence 回答
-> reward code 根据新 evidence 覆盖情况给每轮问题打分
-> 使用 rollout 生成的 per-turn rows 做 PPO/RFT-style 更新
```

当前最稳的模型起点是：

```text
checkpoints/pig_qwen7b_serial/iter_005
```

## 2. 主要问题

### 2.1 早期提问正常，后期提问重复或重叠

人工查看 `data/rollouts_shaped_256/iter_006.jsonl` 等轨迹后，最明显的问题是：

- 第 1-3 轮通常能问到有价值信息，例如时间、基础、目标、偏好。
- 第 4-5 轮容易出现重复、重叠或低价值追问。
- 常见模式包括：已经问过学习时间，后面又问时间如何分配；已经问过学习偏好，后面又换个表达问资源/形式；已经问过目标场景，后面继续围绕同一目标追问。

这会导致：

- `repeated_turns` 偏高；
- `no_evidence_turns` 偏高；
- hidden evidence 覆盖率提升有限；
- 小步训练后模型容易在 dev/test 上不稳定。

### 2.2 不是上下文窗口太小导致

对现有 rollout prompt 做长度统计后发现，第 5 轮 prompt 通常只有数百 token：

```text
data/rollouts_shaped_256/iter_006.jsonl
turn 5 prompt 最大约 877 个中文字符
token 最大约 511
```

这远低于 Qwen 上下文窗口，也低于训练脚本里的 `--max-length 1536`。所以问题不是历史对话被截断，而是模型没有稳定执行“已覆盖信息排除”。

## 3. 已尝试的训练方案

### 3.1 Binary reward 小规模训练

8 样本和 64 样本 binary reward 分支稳定，但没有明显提升：

```text
8-sample:
iter_000 mean_reward_per_turn=0.6750 mean_coverage=0.3595
iter_001 mean_reward_per_turn=0.6250 mean_coverage=0.3526
iter_002 mean_reward_per_turn=0.6000 mean_coverage=0.3672

64-sample:
iter_003 mean_reward_per_turn=0.6438 mean_coverage=0.3382
iter_004 mean_reward_per_turn=0.6188 mean_coverage=0.3220
```

结论：binary reward 能跑通流程，但不足以解决后期重复提问。

### 3.2 Shaped reward

加入 shaped reward：

```text
new evidence: +1.0
repeated evidence: -0.2
no evidence: -0.5
```

64 样本 shaped 分支仍然更新后退化：

```text
shaped lr=1e-6:
iter_005 binary_per_turn=0.6656 coverage=0.3427
iter_006 binary_per_turn=0.6063 coverage=0.3376

shaped lr=2e-7:
iter_005 binary_per_turn=0.6500 coverage=0.3428
iter_006 binary_per_turn=0.6031 coverage=0.3296
```

结论：shaped reward 让重复问题在指标上可见，但小样本更新仍然不稳定。

### 3.3 256 样本 shaped 分支

从 `checkpoints/pig_qwen7b_serial/iter_005` 出发，使用 256 train rollout 做一轮 shaped update，得到 `checkpoints/pig_qwen7b_shaped_256/iter_006`。

Dev 上小幅提升：

```text
serial/iter_005 dev:
mean_binary_reward_per_turn=0.6720
mean_coverage=0.3577
repeated_turns=89
no_evidence_turns=22

shaped_256/iter_006 dev:
mean_binary_reward_per_turn=0.6960
mean_coverage=0.3682
repeated_turns=86
no_evidence_turns=23
```

但 test 上退化：

```text
serial/iter_005 test:
mean_binary_reward_per_turn=0.6960
mean_coverage=0.3672
repeated_turns=85
no_evidence_turns=24

shaped_256/iter_006 test:
mean_binary_reward_per_turn=0.6600
mean_coverage=0.3376
repeated_turns=84
no_evidence_turns=26
```

第二轮 `iter_007` 在 dev 上也退化：

```text
shaped_256/iter_007 dev:
mean_binary_reward_per_turn=0.6880
mean_coverage=0.3454
repeated_turns=83
no_evidence_turns=22
```

结论：256 样本 shaped update 没有稳定泛化，不能作为主线继续。

### 3.4 正例 RFT

为避免负样本噪声，尝试只训练 `reward_score=1.0` 的成功问题。

普通正例 RFT dev 结果：

```text
pos_rft_256/iter_006 dev:
mean_binary_reward_per_turn=0.6280
mean_coverage=0.3364
repeated_turns=95
no_evidence_turns=26
```

进一步过滤，只保留“纯新证据、单 evidence”的正例，共约 619 条训练行。

干净单 evidence 正例 RFT dev 结果：

```text
clean_single_pos_rft_256/iter_006 dev:
mean_binary_reward_per_turn=0.6400
mean_coverage=0.3374
repeated_turns=91
no_evidence_turns=25
```

结论：只做正例 RFT 仍然低于起点，说明问题不只是正例脏，而是 rollout/prompt 机制缺少显式 coverage tracking。

## 4. 当前有效解决方法：显式覆盖状态

新增可开关参数：

```text
--policy-state-mode covered-evidence
```

该模式会在每轮 policy prompt 中加入已经从用户回答中获得的信息槽名称，例如：

```text
对话状态（只显示已从用户回答中获得的信息槽名称，不显示隐藏答案）：
已覆盖信息槽：可投入时间、学习偏好
下一轮问题必须避开已覆盖信息槽。可优先考虑仍未明确的通用类别：学习者背景/身份、已有基础、学习目标、可投入时间、学习偏好、学习限制、薄弱点、输出偏好。
```

设计边界：

- 只显示“已覆盖槽位名称”；
- 不显示 hidden evidence 的具体答案；
- 不提前列出当前样本所有未覆盖 hidden evidence；
- 默认行为仍是 `--policy-state-mode none`，便于做公平对照。

涉及代码：

- `scripts/build_ppo_dataset.py`：构造 evidence slot 状态文本。
- `scripts/rollout_qwen_episode.py`：每轮根据已覆盖 evidence 注入状态。
- `scripts/generate_rollout_batch.py`：新增 CLI 参数透传。
- `scripts/run_serial_training.py`：训练自动化入口也可透传该参数。

## 5. 显式覆盖状态结果

不训练，只使用 `checkpoints/pig_qwen7b_serial/iter_005 + --policy-state-mode covered-evidence`。

Dev 对照：

```text
旧 dev serial/iter_005:
mean_binary_reward_per_turn=0.6720
mean_coverage=0.3577
reward_negative_turns=82
repeated_turns=89
no_evidence_turns=22

新 dev serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7120
mean_coverage=0.3577
reward_negative_turns=72
repeated_turns=80
no_evidence_turns=18
```

Test 对照：

```text
旧 test serial/iter_005:
mean_binary_reward_per_turn=0.6960
mean_coverage=0.3672
reward_negative_turns=76
repeated_turns=85
no_evidence_turns=24

新 test serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7400
mean_coverage=0.3771
reward_negative_turns=65
repeated_turns=79
no_evidence_turns=18
```

结论：显式 coverage tracking 是目前最可靠的改进方向。它在 dev/test 上同时提升 binary reward，减少 repeated/no-evidence turn，并且 test 覆盖率也略有提升。

## 6. 当前推荐配置

短期推荐使用：

```text
policy checkpoint: checkpoints/pig_qwen7b_serial/iter_005
reward mode: shaped
policy state mode: covered-evidence
```

对应 rollout 参数：

```text
--reward-mode shaped --policy-state-mode covered-evidence
```

当前不建议继续沿以下 checkpoint 训练：

```text
checkpoints/pig_qwen7b_shaped_256/iter_006
checkpoints/pig_qwen7b_shaped_256/iter_007
checkpoints/pig_qwen7b_pos_rft_256/iter_006
checkpoints/pig_qwen7b_clean_single_pos_rft_256/iter_006
```

## 7. 后续训练计划

### 阶段 A：固定新 rollout 机制

目标：确认 covered-evidence 在更大 train rollout 上也能稳定降低后期重复。

计划：

1. 使用 `serial/iter_005 + covered-evidence` 生成 256 train rollout。
2. 汇总 `mean_binary_reward_per_turn`、`mean_coverage`、`repeated_turns`、`no_evidence_turns`。
3. 只在 rollout 输入质量明显优于旧 256 rollout 时，进入阶段 B。

旧 256 train rollout 参考指标：

```text
data/rollouts_shaped_256/iter_005.jsonl
mean_binary_reward_per_turn=0.6961
mean_coverage=0.3661
repeated_turns=387
no_evidence_turns=104
```

### 阶段 B：用 covered-evidence 轨迹做一次保守更新

前提：阶段 A 的 rollout 指标优于旧 256 rollout。

候选训练策略：

1. 先尝试 shaped reward、低学习率单轮更新：`learning_rate=1e-7` 或 `5e-8`。
2. 不连续训练，更新后立刻 dev/test 对照。
3. 若 dev 提升但 test 退化，则停止该分支。

### 阶段 C：加入 stop/finish 动作

如果第 4-5 轮仍然重复，下一步不是继续调学习率，而是允许 policy 提前结束提问：

```text
当已覆盖足够信息，或下一轮只能低价值追问时，输出 STOP。
```

这能避免模型为了凑满 5 轮而问出重复或 no-evidence 问题。

## 8. 阶段 A 结果：covered-evidence 256 train rollout

使用以下配置重新生成 256 条 train rollout：

```text
policy checkpoint: checkpoints/pig_qwen7b_serial/iter_005
reward mode: shaped
policy state mode: covered-evidence
output: data/rollouts_state_256/iter_005.jsonl
```

结果明显优于旧 256 train rollout：

```text
旧 256 train rollout data/rollouts_shaped_256/iter_005.jsonl:
mean_binary_reward_per_turn=0.6961
mean_coverage=0.3661
reward_negative_turns=389
repeated_turns=387
no_evidence_turns=104
binary_reward_one_turns=891

新 256 train rollout data/rollouts_state_256/iter_005.jsonl:
mean_binary_reward_per_turn=0.7469
mean_coverage=0.3774
reward_negative_turns=324
repeated_turns=302
no_evidence_turns=107
binary_reward_one_turns=956
```

训练 parquet 已生成：

```text
data/verl_state_256/iter_005_train.parquet
rows=1280
reward_score counts:
-0.5: 107
-0.2: 217
 1.0: 956
mean_reward=0.671171875
```

结论：covered-evidence 不只在 dev/test 评估上改善，也能生成质量更好的 train rollout。可以进入阶段 B，但必须低学习率、单轮更新，并且更新后立即做 dev/test 对照。

## 9. 阶段 B dev 结果：covered-evidence 低学习率更新

使用阶段 A 生成的训练数据做一次低学习率更新：

```text
input: data/verl_state_256/iter_005_train.parquet
model_path: checkpoints/pig_qwen7b_serial/iter_005
output: checkpoints/pig_qwen7b_state_256/iter_006
learning_rate: 5e-8
epochs: 1
advantage_mode: normalized
rows: 1280
```

Dev 评估使用 `--policy-state-mode covered-evidence`：

```text
旧 dev serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7120
mean_coverage=0.3577
reward_negative_turns=72
repeated_turns=80
no_evidence_turns=18

新 dev pig_qwen7b_state_256/iter_006 + covered-evidence:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
reward_negative_turns=71
repeated_turns=70
no_evidence_turns=23
```

阶段 B dev 结论：低学习率更新带来小幅正向变化，尤其 `repeated_turns` 从 80 降到 70；但 `no_evidence_turns` 从 18 升到 23。不能继续训练，必须先做 test 对照。如果 test 没有稳定提升，应回到 `serial/iter_005 + covered-evidence` 作为主配置。

## 10. 阶段 B test 结果：state_256/iter_006 泛化情况

阶段 B checkpoint：

```text
checkpoints/pig_qwen7b_state_256/iter_006
```

Test 评估使用 `--policy-state-mode covered-evidence`：

```text
旧 test serial/iter_005 + covered-evidence:
mean_binary_reward_per_turn=0.7400
mean_coverage=0.3771
reward_negative_turns=65
repeated_turns=79
no_evidence_turns=18

新 test pig_qwen7b_state_256/iter_006 + covered-evidence:
mean_binary_reward_per_turn=0.7520
mean_coverage=0.3724
reward_negative_turns=62
repeated_turns=65
no_evidence_turns=23
```

阶段 B test 结论：`state_256/iter_006` 在 test 上泛化为小幅正向：binary reward 上升，negative turns 下降，重复提问显著下降。但 coverage 略低于 `serial/iter_005 + covered-evidence`，no-evidence turns 增加。因此当前不能连续训练，应先把 `state_256/iter_006 + covered-evidence` 作为候选最佳，并进一步分析 no-evidence turn 是否集中在第 4-5 轮。下一步更可能的改进是加入 STOP/finish 动作，而不是继续增加训练轮数。

## 11. STOP / finish 动作尝试

为减少第 4-5 轮低价值追问，加入可选 STOP / finish 动作。STOP 不生成最终答案，只表示当前 episode 可以停止澄清提问。

第一版 STOP 在所有轮次都给模型 STOP 指令，dev 结果不理想：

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
stop_turn_counts={4: 5, 5: 3}
```

结论：v1 减少了 repeated turns，但损失了 coverage 和 binary reward，并增加 no-evidence。原因更像是 STOP 指令过早进入 prompt，改变了模型正常追问策略。

当前已改为 STOP v2：

```text
--allow-stop --min-stop-turn 5
```

v2 规则：

- 默认无 STOP，保持旧行为。
- 启用 STOP 后，第 5 轮前 prompt 中不出现 STOP 指令。
- 只有第 5 轮及以后才允许输出 `停止提问`。
- 解析层也只在 `turn >= min_stop_turn` 时接受 STOP。

STOP v2 dev 结果：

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

结论：v2 在 dev 上比无 STOP 更好，且没有第 4 轮早停；可以进入 test 评估。当前仍只评估，不训练。若 test 也不退化，再把 `state_256/iter_006 + covered-evidence + allow-stop + min-stop-turn=5` 作为新的候选推理配置。

## 12. STOP v2 test 结果与当前决策

STOP v2 test 结果：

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
stop_turn_counts={5: 5}
```

解释：STOP v2 的方向有一定效果，它减少了 repeated 和 no-evidence；但主指标 binary reward 与 coverage 在 test 上下降，说明 dev 提升没有稳定泛化。第 5 轮 turn-level 诊断也显示，STOP v2 剩余第 5 轮问题的 positive 数量从无 STOP 的 `22/50` 降到 `13/45`。

当前决策：不继续 STOP 训练，不把 STOP v2 作为主推理配置。当前主候选仍是：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence
```

下一步更合理的方向：针对 `state_256/iter_006 + covered-evidence` 的第 4-5 轮失败样本做分析，区分 repeated、no-evidence 和 mixed repeated 的具体类型，再决定是改 reward、改数据构造，还是做后期问题选择策略。

## 13. late-turn 失败样本分析结论

详见 `docs/training/archive/late_turn_failure_analysis.md`。

针对当前主候选 `checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence`，第 4-5 轮失败可拆成：

```text
dev turn5: clean_new=15 mixed_new_repeated=6 repeat_only=23 no_evidence=6
test turn5: clean_new=10 mixed_new_repeated=12 repeat_only=19 no_evidence=9
```

主要结论：

- 第 5 轮 `repeat_only` 是最大负样本来源，其次是 `no_evidence`。
- summary 中的 `repeated_turns` 包含 mixed positive，不能直接等价为失败。
- 当前 prompt 存在明确矛盾：100/100 个 dev/test late-turn prompt 都把已覆盖槽位又列入“可优先考虑”的固定通用类别。
- output requirements 几乎未被覆盖：test output coverage 只有 `8/284=2.8%`，而 profile coverage 为 `213/311=68.5%`。
- no-evidence 多来自 schema 外的资源、工具、同伴、小组、额外兴趣、教材题集等外围问题。

推荐下一步不是继续训练，而是先做 prompt/state 修复：固定通用类别列表减去已覆盖槽位，增加“最终方案内容/成果形式/评估方式”这一通用类别，并限制 late-turn 转向低价值外围问题。随后只做 dev/test prompt-only 评估。

## 14. covered-evidence-v2 prompt/state 修复

基于 late-turn 失败样本分析，已新增 prompt-only 评估模式：

```text
--policy-state-mode covered-evidence-v2
```

改动边界：

- 不改 reward。
- 不改训练数据。
- 不改旧 `covered-evidence` 行为。
- 只新增一个用于评估的新 prompt/state 模式。

v2 修复内容：

```text
1. 通用类别列表动态减去已覆盖槽位。
2. 将“输出偏好”明确为“最终方案内容/成果形式/评估方式”。
3. 第 4 轮后提示不要转向低价值的资源、社群或泛兴趣问题。
4. summary 增加 repeat_only 与 mixed_new_repeated 的区分指标。
```

验证结果：

```text
python3 -m unittest discover -s tests -v
Ran 73 tests
OK
```

下一步只做 GPU dev 评估，不训练。比较对象是当前主候选：

```text
baseline: checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence
candidate: checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence-v2
```

重点指标除了原有 `mean_binary_reward_per_turn`、`mean_coverage`、`repeated_turns`、`no_evidence_turns`，还要看新增的 `repeat_only_turns`、`mixed_new_repeated_turns`、`late_turn_negative_turns`、`late_repeat_only_turns`、`late_no_evidence_turns`。

## 15. covered-evidence-v2 dev 结果

`covered-evidence-v2` dev prompt-only 评估结果正向：

```text
baseline covered-evidence dev:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
mean_reward_sum=3.1580
repeated_turns=70
no_evidence_turns=23
repeat_only_turns=48
late_turn_negative_turns=47
late_repeat_only_turns=35
late_no_evidence_turns=12

covered-evidence-v2 dev:
mean_binary_reward_per_turn=0.7480
mean_coverage=0.3669
mean_reward_sum=3.3620
repeated_turns=61
no_evidence_turns=21
repeat_only_turns=42
late_turn_negative_turns=45
late_repeat_only_turns=31
late_no_evidence_turns=14
```

逐轮看，第 5 轮 pure repeat 下降：

```text
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6
v2 turn5: clean=19 mixed=4 repeat_only=19 no=8
```

但 v2 的 output requirement 覆盖没有改善：

```text
baseline output coverage: 12/284 = 4.2%
v2 output coverage: 5/284 = 1.8%
```

结论：v2 dev 提升来自 profile evidence 覆盖和纯重复下降，不是 output requirement 覆盖提升。可以进入 test prompt-only 评估；若 test 也提升，再把 `covered-evidence-v2` 作为推理候选。若 test 退化，保留旧 `covered-evidence` 主配置，并另行处理 output requirement 覆盖不足。

## 16. covered-evidence-v2 test 结果与当前决策

`covered-evidence-v2` test prompt-only 评估没有通过：

```text
baseline covered-evidence test:
mean_binary_reward_per_turn=0.7520
mean_coverage=0.3724
mean_reward_sum=3.3740
repeated_turns=65
no_evidence_turns=23
repeat_only_turns=39
late_turn_negative_turns=48
late_repeat_only_turns=32
late_no_evidence_turns=16

covered-evidence-v2 test:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3763
mean_reward_sum=3.1640
repeated_turns=66
no_evidence_turns=22
repeat_only_turns=49
late_turn_negative_turns=52
late_repeat_only_turns=40
late_no_evidence_turns=12
```

逐轮看，v2 在 test 的第 4 轮略好，但第 5 轮明显变差：

```text
baseline turn5: clean=10 mixed=12 repeat_only=19 no=9 positive=22 negative=28
v2 turn5: clean=12 mixed=4 repeat_only=26 no=8 positive=16 negative=34
```

当前决策：不采用 `covered-evidence-v2`，不继续这个 prompt-only 分支。主候选仍保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence
```

解释：动态移除已覆盖槽位能在 dev 上减少纯重复，但在 test 上过度改变了提问分布，导致第 5 轮 pure repeat 增加、mixed positive 减少。下一步应转向 reward/schema 层面，尤其是 output_requirement 过难覆盖和 profile 槽位粒度过粗的问题。

## 17. profile-only reward/eval scope

基于 `covered-evidence-v2` 的失败，当前判断是：继续堆 prompt 约束不稳定，问题更接近 reward/schema 口径不匹配。

已新增参数：

```text
--reward-evidence-scope all      # 默认，保持旧行为
--reward-evidence-scope profile  # 只把 profile_field evidence 用于 reward/coverage
```

设计动机：

- `profile_field` 是用户澄清提问天然应该收集的信息，例如基础、目标、时间、偏好、限制、薄弱点。
- `output_requirement` 更像最终答案的检查清单，不一定应该通过问用户来获得。
- 旧指标把 `profile_field` 和 `output_requirement` 混在一起算 coverage，会惩罚模型没有询问“最终方案应包含什么”，而这类问题在教育助手场景中经常不自然。

实现细节：

- 默认 `all` 完全保持旧结果可复现。
- `profile` 模式会在 reward 前过滤 oracle 返回的 evidence，只保留 `kind=profile_field`。
- 每轮保留 `raw_evidence_indices`，不丢失 oracle 原始命中。
- trajectory 额外记录 `reward_evidence_scope`。
- episode/summary 新增 profile/output 覆盖率：`profile_evidence_coverage`、`output_evidence_coverage`、`mean_profile_evidence_coverage`、`mean_output_evidence_coverage`。

本地验证：

```text
python3 -m unittest discover -s tests -v
Ran 74 tests
OK
```

下一步只做 GPU dev 评估，不训练：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_evidence_scope: profile
```

如果 profile-only dev/test 更稳定，后续再用 profile scope 重新生成 train rollout；如果仍不稳定，则说明问题更多来自 profile 槽位粒度，而不是 output_requirement 混入 reward。

## 18. profile-only dev 结果与当前决策

`--reward-evidence-scope profile` dev 评估没有通过。

对照旧 dev baseline：

```text
baseline covered-evidence dev:
mean_binary_reward_per_turn=0.7160
mean_reward_sum=3.1580
repeat_only_turns=48
late_turn_negative_turns=47
late_repeat_only_turns=35
late_no_evidence_turns=12
profile coverage aggregate: 202/312 = 0.647
output coverage aggregate: 12/284 = 0.042

profile-only dev:
mean_binary_reward_per_turn=0.6840
mean_reward_sum=2.9720
repeat_only_turns=57
late_turn_negative_turns=60
late_repeat_only_turns=44
late_no_evidence_turns=16
mean_profile_evidence_coverage=0.6481
mean_output_evidence_coverage=0.0138
profile coverage aggregate: 202/312 = 0.647
output coverage aggregate: 4/284 = 0.014
```

逐轮看，profile-only 第 4-5 轮明显变差：

```text
baseline turn4: clean=24 mixed=8 repeat_only=12 no=6 positive=32 negative=18
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6 positive=21 negative=29

profile-only turn4: clean=17 mixed=5 repeat_only=21 no=7 positive=22 negative=28
profile-only turn5: clean=10 mixed=8 repeat_only=23 no=9 positive=18 negative=32
```

解释：profile-only 没有提高 profile 覆盖，反而让 late-turn pure repeat 增加。并且 raw output requirement 命中总共只有 4 次，说明 output_requirement 混入 reward 不是当前 dev 低分的主要原因。

当前决策：不采用 profile-only reward scope，不继续这个分支。主候选仍保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence + --reward-evidence-scope all
```

下一步更合理的方向：处理 profile 槽位粒度太粗的问题。当前 `prior_knowledge`、`learning_goal`、`learning_preference`、`constraints/weakness` 一个槽位常包含多个子事实，模型问细化问题时会被计为重复。应该考虑把 profile evidence 拆成更细粒度的 subslot 或引入“重复但细化”的弱正/中性奖励，而不是继续过滤 output_requirement。

## 19. profile subslot evidence granularity

已新增 profile evidence 粒度开关：

```text
--profile-granularity field
--profile-granularity subslot
```

默认 `field` 保持旧行为。`subslot` 会把多事实 profile value 按中文/英文逗号、顿号、分号拆成多个 `profile_field` evidence item，并保留 `parent_key` 和 `subslot_index`。

CPU 数据已生成：

```text
data/ppo_dev_subslot.jsonl
data/ppo_test_subslot.jsonl
```

数据形态：

```text
dev field: profile evidence=312, avg profile/sample=6.24
dev subslot: profile evidence=357, avg profile/sample=7.14

test field: profile evidence=311, avg profile/sample=6.22
test subslot: profile evidence=361, avg profile/sample=7.22
```

统一实验日志见：`docs/training/experiment_log.md`。

下一步只做 GPU dev 评估，不训练：使用当前主候选 checkpoint + `covered-evidence`，输入换成 `data/ppo_dev_subslot.jsonl`。

## 20. profile subslot dev 结果

`data/ppo_dev_subslot.jsonl` dev 评估小幅正向：

```text
baseline covered-evidence dev:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
mean_reward_sum=3.1580
repeated_turns=70
no_evidence_turns=23
repeat_only_turns=48
late_turn_positive_turns=53
late_turn_negative_turns=47
late_repeat_only_turns=35
late_no_evidence_turns=12
new_evidence_mentions=214

subslot dev:
mean_binary_reward_per_turn=0.7280
mean_coverage=0.3804
mean_reward_sum=3.2420
repeated_turns=63
no_evidence_turns=21
repeat_only_turns=47
late_turn_positive_turns=55
late_turn_negative_turns=45
late_repeat_only_turns=31
late_no_evidence_turns=14
new_evidence_mentions=246
mean_profile_evidence_coverage=0.6606
```

第 5 轮对照：

```text
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6 positive=21 negative=29
subslot turn5: clean=20 mixed=5 repeat_only=20 no=5 positive=25 negative=25
```

结论：subslot dev 支持“profile 槽位太粗”这个假设。当前可以进入 test 评估；仍然只评估，不训练。


## 21. profile subslot test 结果与当前决策

`data/ppo_test_subslot.jsonl` test 评估结果是混合的，不能作为主线训练配置。

关键对照：

```text
baseline covered-evidence test:
mean_binary_reward_per_turn=0.7520
mean_coverage=0.3724
mean_reward_sum=3.3740
repeated_turns=65
no_evidence_turns=23
repeat_only_turns=39
late_turn_positive_turns=52
late_turn_negative_turns=48
late_repeat_only_turns=32
late_no_evidence_turns=16
new_evidence_mentions=221

subslot test:
mean_binary_reward_per_turn=0.7480
mean_coverage=0.3908
mean_reward_sum=3.3680
repeated_turns=70
no_evidence_turns=20
repeat_only_turns=43
late_turn_positive_turns=47
late_turn_negative_turns=53
late_repeat_only_turns=40
late_no_evidence_turns=13
new_evidence_mentions=252
mean_profile_evidence_coverage=0.6573
mean_output_evidence_coverage=0.0657
```

逐轮看，subslot 第 5 轮略有改善，但第 4 轮明显退化：

```text
baseline turn4: clean=22 mixed=8  repeat_only=13 no=7 positive=30 negative=20
subslot turn4:  clean=17 mixed=6  repeat_only=19 no=8 positive=23 negative=27

baseline turn5: clean=10 mixed=12 repeat_only=19 no=9 positive=22 negative=28
subslot turn5:  clean=15 mixed=9  repeat_only=21 no=5 positive=24 negative=26
```

结论：profile subslot 验证了“粗粒度 evidence 会压低 coverage”的假设，因为 coverage 和 new evidence mentions 都上升了；但它没有稳定提升真实提问质量，反而让 repeated/repeat_only 和 late-repeat 变差。因此当前不继续这个分支训练。

当前主候选保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006
--policy-state-mode covered-evidence
--reward-evidence-scope all
--profile-granularity field
```

失败可能原因：

1. 现在的 subslot 是标点规则拆分，粒度不够语义化。
2. reward 变细了，但 prompt 状态仍主要按父槽位提示已覆盖信息，模型不知道同一父槽位下哪些子事实还值得问。
3. 部分并列子事实语义高度接近，容易制造更多 repeated evidence mentions。
4. test 第 4 轮退化说明它更像评估口径变化，而不是 policy 行为稳定改善。

后续建议：先不要训练 subslot。若继续这个方向，应做选择性拆分或父槽位内细化状态，例如只拆目标场景、薄弱点、学习偏好等多事实字段，并避免拆时间、基础程度、资源偏好这类已经足够明确的字段。

