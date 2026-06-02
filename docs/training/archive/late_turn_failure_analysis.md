# Late-turn 失败样本分析：state_256/iter_006 + covered-evidence

本文分析当前主候选配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
```

分析对象：

```text
dev: data/eval_rollouts_state_256/iter_006.jsonl
test: data/test_rollouts_state_256/iter_006.jsonl
```

目标是拆解第 4-5 轮失败问题，判断 repeated、no-evidence、mixed repeated 的真实来源。

## 1. 分类口径

第 4-5 轮每个 turn 按 evidence 命中情况分为：

```text
clean_new: 只有新 evidence，正向
mixed_new_repeated: 同时有新 evidence 和重复 evidence，当前 reward 仍为 +1
repeat_only: 只有重复 evidence，shaped reward=-0.2
no_evidence: 没有 evidence，shaped reward=-0.5
```

注意：summary 里的 `repeated_turns` 包含 `mixed_new_repeated`。因此它不是纯失败指标。真正的负向重复应看 `repeat_only`。

## 2. late-turn 分类统计

Dev：

```text
turn4: clean_new=24 mixed_new_repeated=8 repeat_only=12 no_evidence=6 negative=18 positive=32
turn5: clean_new=15 mixed_new_repeated=6 repeat_only=23 no_evidence=6 negative=29 positive=21
```

Test：

```text
turn4: clean_new=22 mixed_new_repeated=8 repeat_only=13 no_evidence=7 negative=20 positive=30
turn5: clean_new=10 mixed_new_repeated=12 repeat_only=19 no_evidence=9 negative=28 positive=22
```

结论：主要问题集中在第 5 轮。第 5 轮负样本里，`repeat_only` 是最大块，`no_evidence` 是第二块。`mixed_new_repeated` 虽然计入 repeated，但仍贡献新信息，不应和纯重复等价处理。

## 3. 重复集中在哪些槽位

Dev repeated label top：

```text
turn4: 学习限制=7, 学习目标=7, 学习偏好=4, 已有基础=4, 可投入时间=1
turn5: 学习限制=10, 已有基础=9, 学习偏好=7, 学习目标=6, 可投入时间=1, 学习者背景/身份=1
```

Test repeated label top：

```text
turn4: 学习目标=11, 学习限制=6, 已有基础=4, 学习偏好=3
turn5: 学习偏好=10, 学习限制=9, 学习目标=7, 已有基础=7, 可投入时间=2, 学习者背景/身份=1
```

结论：重复不是随机的，主要集中在四类 profile 槽位：学习偏好、学习限制、学习目标、已有基础。模型常在后期继续问这些槽位的“细化版”问题，例如资源偏好、具体困难、应用方向、训练方法等，但 reward 视为已覆盖槽位的重复。

## 4. prompt 存在明确矛盾

当前 covered-evidence prompt 会显示：

```text
已覆盖信息槽：可投入时间、已有基础、学习偏好
下一轮问题必须避开已覆盖信息槽。可优先考虑仍未明确的通用类别：学习者背景/身份、已有基础、学习目标、可投入时间、学习偏好、学习限制、薄弱点、输出偏好。
```

也就是说，它先要求避开已覆盖槽位，但后面的通用类别列表又固定包含这些已覆盖槽位。

检查结果：

```text
dev late prompts: 100/100 存在已覆盖槽位与推荐类别重叠
test late prompts: 100/100 存在已覆盖槽位与推荐类别重叠
```

重叠最多的是：

```text
dev: 可投入时间=82, 已有基础=73, 学习偏好=63, 学习目标=52, 学习限制=49
test: 可投入时间=88, 已有基础=80, 学习偏好=70, 学习目标=58, 学习限制=46
```

结论：这是当前最直接、最低风险的可修复问题。模型重复问已覆盖槽位，不完全是模型能力问题，prompt 本身给了矛盾信号。

## 5. output requirements 几乎没有被覆盖

PPO evidence 里包括两类：

```text
profile_field
output_requirement
```

但当前模型主要问 profile，很少问最终方案内容/呈现要求。

覆盖统计：

```text
dev profile coverage: 202/312 = 0.647
dev output coverage: 12/284 = 0.042

test profile coverage: 213/311 = 0.685
test output coverage: 8/284 = 0.028
```

第 4-5 轮新增 evidence 也主要来自 profile：

```text
dev late new profile/output: 54 / 9
test late new profile/output: 53 / 3
```

结论：coverage 被 output_requirement 拖低。当前 prompt 只笼统提到“输出偏好”，没有稳定引导模型询问最终方案需要包含哪些内容、练习形式、成果形式或评估方式。只靠 policy 自发问到 output requirements 很难。

## 6. no-evidence 的常见问题类型

第 4-5 轮 no-evidence 常见问题大致包括：

```text
resource/tool: 教材、平台、软件、资料、IDE、App、在线资源
peer/group: 家人、朋友、小组、队友、语言交换
meta interest: 额外兴趣、主题、灵感来源、生活话题
assessment extra: 额外考试、竞赛、真题、参考书、题集
prior experience: 曾参加项目、合作、培训、工具经验
method refinement: 泛泛询问方法、习惯、计划、安排
```

这些问题未必完全无用，但当前 hidden evidence 中通常没有对应事实，因此 reward 记为 no-evidence。典型例子：

```text
是否有家人或朋友可以一起学习？
是否参加语言交换活动或学习小组？
是否有特定教材或在线资源？
绘画之外还有其他艺术爱好吗？
是否有固定队友？
```

结论：第 4-5 轮模型在核心 profile 槽位问完后，会转向“外围支持条件/资源/兴趣”类问题。这些问题对真实个性化可能有帮助，但不在当前 evidence schema 中，导致训练信号把它们视为失败。

## 7. mixed_new_repeated 的含义

mixed 样本通常是一个问题同时碰到新槽位和旧槽位，例如：

```text
问：目前掌握了哪些几何基础？
新 evidence: 已有基础
重复 evidence: 学习目标
```

或：

```text
问：希望优先掌握哪些旅行场景对话？
新 evidence: 输出要求/具体场景
重复 evidence: 学习偏好
```

当前 shaped reward 对 mixed 仍给 +1，这是合理的，因为它确实拿到新 evidence。但 summary 的 `repeated_turns` 会把 mixed 也计入 repeated，容易让 repeated 指标看起来更糟。

建议以后报告指标时同时列出：

```text
repeat_only_turns
mixed_new_repeated_turns
```

这样更能区分有害重复和可接受重复。

## 8. 根因判断

当前 late-turn 问题主要来自四个来源：

1. prompt 矛盾：已覆盖槽位仍出现在“可优先考虑”的固定类别列表中。
2. 槽位粒度偏粗：学习偏好、学习限制、学习目标、已有基础包含多个子事实，模型问细化问题时会被记为重复。
3. output_requirement 引导不足：数据里有大量输出要求 evidence，但 prompt 没有明确鼓励询问最终方案内容/呈现要求。
4. schema 外问题：模型后期自然询问资源、同伴、工具、额外兴趣等外围条件，但这些通常不在 hidden evidence 中，被计为 no-evidence。

## 9. 推荐下一步

不建议继续训练当前 STOP 分支，也不建议直接继续迭代 `state_256/iter_006`。

优先做一个 CPU 侧 prompt/state 修复，然后只跑 dev/test 评估：

### 9.1 covered-evidence prompt v2

改动原则：不暴露 hidden answer，不列出样本特定未覆盖 evidence 文本。

建议：

```text
1. 固定通用类别列表先减去已覆盖槽位，避免自相矛盾。
2. 把“输出偏好”改得更明确：最终方案内容/成果形式/评估方式。
3. late-turn 增加约束：不要询问教材、平台、朋友/小组、额外兴趣等外围条件，除非用户输入或历史对话已经明确相关。
```

示例：

```text
已覆盖信息槽：可投入时间、已有基础、学习偏好
下一轮必须避开已覆盖信息槽。
可优先考虑仍未明确的通用类别：学习者背景/身份、学习目标、学习限制、薄弱点、最终方案内容/成果形式/评估方式。
如果这些核心类别都已明确，不要转向低价值的资源、社群或泛兴趣问题。
```

### 9.2 summary 指标细化

在 `scripts/summarize_rollouts.py` 中新增：

```text
repeat_only_turns
clean_new_turns
late_turn_negative_counts
```

这样后续不会把 mixed positive 和 repeat-only negative 混在一起看。

### 9.3 再评估，不先训练

先用当前主候选 checkpoint 做 prompt-only eval：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + policy_state_mode=covered-evidence-v2
```

若 dev/test 同时提升或至少不退化，再考虑用新 prompt 生成 train rollout。

## 10. 已实现的 prompt/state v2

已新增可评估模式：

```text
--policy-state-mode covered-evidence-v2
```

实现点：

- 旧 `covered-evidence` 保持不变，便于对照。
- v2 的通用类别列表会动态减去已覆盖槽位，避免“要求避开已覆盖槽位，但又推荐已覆盖槽位”的矛盾。
- v2 将原来的“输出偏好”改为更明确的“最终方案内容/成果形式/评估方式”。
- 从第 4 轮开始，v2 prompt 增加约束：如果核心类别已明确，不要转向低价值的资源、社群或泛兴趣问题。
- summary 新增 `clean_new_turns`、`repeat_only_turns`、`late_turn_positive_turns`、`late_turn_negative_turns`、`late_repeat_only_turns`、`late_no_evidence_turns`。

CPU smoke 抽查显示 v2 prompt 已消除已覆盖槽位重复：

```text
TURN 4
已覆盖信息槽：学习者背景/身份、已有基础、学习目标
可优先考虑仍未明确的通用类别：可投入时间、学习偏好、学习限制、薄弱点、最终方案内容/成果形式/评估方式。

TURN 5
已覆盖信息槽：学习者背景/身份、已有基础、学习目标、可投入时间
可优先考虑仍未明确的通用类别：学习偏好、学习限制、薄弱点、最终方案内容/成果形式/评估方式。
```

本地验证：

```text
python3 -m unittest discover -s tests -v
Ran 73 tests
OK

python3 -m py_compile scripts/build_ppo_dataset.py scripts/rollout_qwen_episode.py scripts/generate_rollout_batch.py scripts/run_serial_training.py scripts/summarize_rollouts.py
OK
```

下一步：先用 `checkpoints/pig_qwen7b_state_256/iter_006 + covered-evidence-v2` 做 dev prompt-only 评估。如果 dev 不退化，再做 test；如果 dev 退化，停止 v2 分支并保留原主候选。

## 11. covered-evidence-v2 dev 结果

GPU dev 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence-v2
reward_mode: shaped
output: data/eval_rollouts_state_256_v2/iter_006.jsonl
```

与旧 `covered-evidence` dev baseline 对照：

```text
baseline covered-evidence dev:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3599
mean_reward_sum=3.1580
repeated_turns=70
no_evidence_turns=23
clean_new_turns=157
repeat_only_turns=48
mixed_new_repeated_turns=22
late_turn_positive_turns=53
late_turn_negative_turns=47
late_repeat_only_turns=35
late_no_evidence_turns=12
new_evidence_mentions=214
repeated_evidence_mentions=81

covered-evidence-v2 dev:
mean_binary_reward_per_turn=0.7480
mean_coverage=0.3669
mean_reward_sum=3.3620
repeated_turns=61
no_evidence_turns=21
clean_new_turns=168
repeat_only_turns=42
mixed_new_repeated_turns=19
late_turn_positive_turns=55
late_turn_negative_turns=45
late_repeat_only_turns=31
late_no_evidence_turns=14
new_evidence_mentions=219
repeated_evidence_mentions=71
```

逐轮分类显示：

```text
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6 positive=21 negative=29
v2 turn5:       clean=19 mixed=4 repeat_only=19 no=8 positive=23 negative=27
```

解释：v2 在 dev 上整体正向，尤其降低了 pure repeat：`repeat_only_turns 48 -> 42`，`late_repeat_only_turns 35 -> 31`。但 `late_no_evidence_turns 12 -> 14`，说明它没有完全解决后期转向 schema 外问题。

profile/output 覆盖对照：

```text
baseline profile coverage: 202/312 = 0.647
baseline output coverage: 12/284 = 0.042
baseline late new profile/output: 54 / 9

v2 profile coverage: 214/312 = 0.686
v2 output coverage: 5/284 = 0.018
v2 late new profile/output: 57 / 4
```

结论：v2 dev 提升主要来自 profile evidence 覆盖提升，而不是 output requirement 覆盖提升。“最终方案内容/成果形式/评估方式”这句还不足以让模型稳定询问 output requirements。当前可以进入 test 评估；如果 test 也提升，v2 可作为新的推理配置，但后续仍需要单独处理 output requirement 覆盖不足。

## 12. covered-evidence-v2 test 结果

GPU test 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence-v2
reward_mode: shaped
output: data/test_rollouts_state_256_v2/iter_006.jsonl
```

与旧 `covered-evidence` test baseline 对照：

```text
baseline covered-evidence test:
mean_binary_reward_per_turn=0.7520
mean_coverage=0.3724
mean_reward_sum=3.3740
repeated_turns=65
no_evidence_turns=23
clean_new_turns=162
repeat_only_turns=39
mixed_new_repeated_turns=26
late_turn_positive_turns=52
late_turn_negative_turns=48
late_repeat_only_turns=32
late_no_evidence_turns=16
new_evidence_mentions=221
repeated_evidence_mentions=75

covered-evidence-v2 test:
mean_binary_reward_per_turn=0.7160
mean_coverage=0.3763
mean_reward_sum=3.1640
repeated_turns=66
no_evidence_turns=22
clean_new_turns=162
repeat_only_turns=49
mixed_new_repeated_turns=17
late_turn_positive_turns=48
late_turn_negative_turns=52
late_repeat_only_turns=40
late_no_evidence_turns=12
new_evidence_mentions=223
repeated_evidence_mentions=78
```

逐轮分类：

```text
baseline turn4: clean=22 mixed=8 repeat_only=13 no=7 positive=30 negative=20
baseline turn5: clean=10 mixed=12 repeat_only=19 no=9 positive=22 negative=28

v2 turn4: clean=27 mixed=5 repeat_only=14 no=4 positive=32 negative=18
v2 turn5: clean=12 mixed=4 repeat_only=26 no=8 positive=16 negative=34
```

profile/output 覆盖对照：

```text
baseline profile coverage: 213/311 = 0.685
baseline output coverage: 8/284 = 0.028
baseline late new profile/output: 53 / 3

v2 profile coverage: 217/311 = 0.698
v2 output coverage: 6/284 = 0.021
v2 late new profile/output: 49 / 2
```

结论：v2 在 dev 上有效，但 test 没有泛化。它略微提高 coverage，主要来自 profile coverage 小幅增加；但 binary reward、mean reward sum、repeat_only、late negative 都变差，尤其第 5 轮 pure repeat 从 19 增到 26。当前不采用 `covered-evidence-v2` 作为主配置。

当前主配置保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006 + --policy-state-mode covered-evidence
```

下一步不要继续做 prompt-only 约束堆叠。更合理的方向是重新审视 reward/schema：当前 output_requirement 几乎不可通过自然提问覆盖，且粗粒度 profile 槽位会把合理的细化问题记为重复。

## 13. profile-only reward/eval scope 方案

`covered-evidence-v2` 的 test 结果显示，单纯修 prompt 不够稳定。因此新增一个更直接的 reward/schema 验证开关：

```text
--reward-evidence-scope profile
```

该模式只把 `profile_field` evidence 用于 reward 和主 coverage。`output_requirement` 仍保留在 raw evidence 与单独 coverage 指标中，但不再作为提问阶段 reward 的目标。

预期验证的问题：

```text
如果 profile-only 明显更稳定，说明 output_requirement 不适合混入澄清提问 reward。
如果 profile-only 仍不稳定，说明主要问题是 profile 槽位粒度太粗，合理细化问题被当成重复。
```

实现已完成：

- rollout 支持 `reward_evidence_scope=all|profile`。
- turn 保存 `raw_evidence_indices` 和过滤后的 `evidence_indices`。
- trajectory 保存 `reward_evidence_scope`。
- summary 打印 `mean_profile_evidence_coverage` 和 `mean_output_evidence_coverage`。

本地验证：

```text
python3 -m unittest discover -s tests -v
Ran 74 tests
OK
```

## 14. profile-only dev 结果

GPU dev 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_evidence_scope: profile
reward_mode: shaped
output: data/eval_rollouts_state_256_profile_scope/iter_006.jsonl
```

结果不支持 profile-only 作为新主配置：

```text
baseline covered-evidence dev:
mean_binary_reward_per_turn=0.7160
mean_reward_sum=3.1580
repeat_only_turns=48
late_turn_negative_turns=47
late_repeat_only_turns=35
late_no_evidence_turns=12
profile coverage aggregate=202/312=0.647
output coverage aggregate=12/284=0.042

profile-only dev:
mean_binary_reward_per_turn=0.6840
mean_reward_sum=2.9720
repeat_only_turns=57
late_turn_negative_turns=60
late_repeat_only_turns=44
late_no_evidence_turns=16
mean_profile_evidence_coverage=0.6481
mean_output_evidence_coverage=0.0138
profile coverage aggregate=202/312=0.647
output coverage aggregate=4/284=0.014
```

逐轮分类：

```text
baseline turn4: clean=24 mixed=8 repeat_only=12 no=6 positive=32 negative=18
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6 positive=21 negative=29

profile-only turn4: clean=17 mixed=5 repeat_only=21 no=7 positive=22 negative=28
profile-only turn5: clean=10 mixed=8 repeat_only=23 no=9 positive=18 negative=32
```

结论：output_requirement 混入不是主要瓶颈。profile-only 没有提升 profile 覆盖，反而放大了第 4-5 轮纯重复。当前应转向 profile 槽位粒度问题：一个 profile_field 往往包含多个可追问子事实，现有 reward 把细化追问直接计为重复。

