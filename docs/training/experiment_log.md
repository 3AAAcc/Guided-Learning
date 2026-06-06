# Training Experiment Log

本文统一记录 proactive information gathering 训练/评估中尝试过的解决方法、实验效果、失败原因和当前决策。

## 当前主候选

```text
checkpoint: checkpoints/best_proactive_questioner
actual checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4b
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
```

当前采用 `iter_008 + covered-evidence-v4b` 作为阶段性最终模型配置，拒绝 `iter_009` 和后续自动 serial training 分支。最终效果评判已按 final-answer dev50 benchmark 记录：本地中文教育 dev50 with-clarification 明显优于 no-clarification，DOLOMITES dev50 未显示泛化提升。当前没有 GPU 训练任务。

## 1. binary reward 小规模训练

配置：8 样本和 64 样本 binary reward PPO/RFT-style 更新。

结果：

```text
8-sample:
iter_000 mean_reward_per_turn=0.6750 mean_coverage=0.3595
iter_001 mean_reward_per_turn=0.6250 mean_coverage=0.3526
iter_002 mean_reward_per_turn=0.6000 mean_coverage=0.3672

64-sample:
iter_003 mean_reward_per_turn=0.6438 mean_coverage=0.3382
iter_004 mean_reward_per_turn=0.6188 mean_coverage=0.3220
```

结论：流程稳定，但没有改善后期重复提问。

可能原因：binary reward 只区分是否命中新 evidence，对重复、无关问题和后期低价值追问的惩罚太弱。

## 2. shaped reward

配置：

```text
new evidence: +1.0
repeated evidence: -0.2
no evidence: -0.5
```

64 样本结果：

```text
shaped lr=1e-6:
iter_005 binary_per_turn=0.6656 coverage=0.3427
iter_006 binary_per_turn=0.6063 coverage=0.3376

shaped lr=2e-7:
iter_005 binary_per_turn=0.6500 coverage=0.3428
iter_006 binary_per_turn=0.6031 coverage=0.3296
```

结论：shaped reward 能暴露 repeated/no-evidence 问题，但小样本更新后退化。

可能原因：rollout 样本太少，负样本噪声大，更新方向不稳定。

## 3. 256 样本 shaped 更新

从 `checkpoints/pig_qwen7b_serial/iter_005` 出发，用 256 train rollout 做一次 shaped update。

Dev 有小幅改善，但 test 退化：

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

结论：不能作为主线继续。

可能原因：只增加 rollout batch 不能解决 reward/schema 与后期提问行为不匹配的问题。

## 4. 正例 RFT 与干净单 evidence 正例 RFT

普通正例 RFT dev：

```text
pos_rft_256/iter_006 dev:
mean_binary_reward_per_turn=0.6280
mean_coverage=0.3364
repeated_turns=95
no_evidence_turns=26
```

干净单 evidence 正例 RFT dev：

```text
clean_single_pos_rft_256/iter_006 dev:
mean_binary_reward_per_turn=0.6400
mean_coverage=0.3374
repeated_turns=91
no_evidence_turns=25
```

结论：只学正例不够，低于起点。

可能原因：模型缺少显式 coverage tracking；只模仿成功问题不能告诉模型后期哪些槽位已经问过。

## 5. covered-evidence 状态提示

新增：

```text
--policy-state-mode covered-evidence
```

只显示已覆盖槽位名称，不暴露 hidden answer。

Dev/test 对照：

```text
旧 dev serial/iter_005:
binary=0.6720 coverage=0.3577 repeated=89 no_evidence=22

serial/iter_005 + covered-evidence dev:
binary=0.7120 coverage=0.3577 repeated=80 no_evidence=18

旧 test serial/iter_005:
binary=0.6960 coverage=0.3672 repeated=85 no_evidence=24

serial/iter_005 + covered-evidence test:
binary=0.7400 coverage=0.3771 repeated=79 no_evidence=18
```

结论：这是第一条稳定有效的改进。

原因：显式告诉模型哪些槽位已覆盖，减少后期重复。

## 6. covered-evidence 轨迹低学习率更新

用 `covered-evidence` 生成 256 train rollout，再以 `5e-8` 做一轮更新，得到：

```text
checkpoints/pig_qwen7b_state_256/iter_006
```

Dev/test：

```text
state_256/iter_006 dev:
binary=0.7160 coverage=0.3599 repeated=70 no_evidence=23

state_256/iter_006 test:
binary=0.7520 coverage=0.3724 repeated=65 no_evidence=23
```

结论：作为当前主候选。重复显著下降，但 no-evidence 没降，coverage 仍有限。

可能原因：第 4-5 轮仍存在 profile 细化追问被算重复，以及 schema 外外围问题。

## 7. STOP / finish v1

目标：允许后期停止，避免强制问满 5 轮。

Dev：

```text
无 STOP dev:
binary=0.7160 coverage=0.3599 repeated=70 no_evidence=23

STOP v1 dev:
binary=0.7004 coverage=0.3423 repeated=58 no_evidence=27
stopped_by_policy_records=8
stop_turn_counts={4: 5, 5: 3}
```

结论：失败。

可能原因：STOP 指令过早进入 prompt，干扰第 4 轮以前的正常追问，并导致 coverage 损失。

## 8. STOP / finish v2

改动：只在第 5 轮允许 STOP。

Dev 通过：

```text
STOP v2 dev:
binary=0.7236 coverage=0.3745 repeated=66 no_evidence=22
stop_turn_counts={5: 4}
```

Test 未泛化：

```text
无 STOP test:
binary=0.7520 coverage=0.3724 repeated=65 no_evidence=23

STOP v2 test:
binary=0.7388 coverage=0.3617 repeated=61 no_evidence=19
stop_turn_counts={5: 5}
```

结论：不采用。

可能原因：STOP 减少重复和 no-evidence，但也跳过了仍可能带来新 evidence 的第 5 轮问题；dev 提升不稳定。

## 9. covered-evidence-v2 prompt 修复

目标：修复 prompt 中“已覆盖槽位又出现在推荐类别列表”的矛盾。

Dev 通过：

```text
covered-evidence-v2 dev:
binary=0.7480 coverage=0.3669 repeated=61 no_evidence=21
repeat_only=42 late_repeat_only=31
```

Test 未泛化：

```text
covered-evidence baseline test:
binary=0.7520 coverage=0.3724 repeat_only=39 late_repeat_only=32

covered-evidence-v2 test:
binary=0.7160 coverage=0.3763 repeat_only=49 late_repeat_only=40
```

结论：不采用。

可能原因：动态移除已覆盖槽位在 dev 上减少纯重复，但在 test 上过度改变提问分布，第 5 轮 pure repeat 增加、mixed positive 减少。

## 10. profile-only reward/eval scope

新增：

```text
--reward-evidence-scope profile
```

目标：验证 output_requirement 是否不适合作为提问阶段 reward 目标。

Dev 失败：

```text
baseline dev:
binary=0.7160 mean_reward_sum=3.1580 repeat_only=48 late_repeat_only=35
profile aggregate=202/312=0.647

profile-only dev:
binary=0.6840 mean_reward_sum=2.9720 repeat_only=57 late_repeat_only=44
profile aggregate=202/312=0.647
```

结论：不采用。

可能原因：output_requirement 原本命中就很少，混入 reward 不是主要瓶颈；主要问题仍是 profile 槽位粒度太粗。

## 11. profile subslot evidence granularity

新增：

```text
--profile-granularity field    # 默认旧行为
--profile-granularity subslot  # 将多事实 profile value 拆成多个 evidence item
```

CPU 数据形态：

```text
dev field:    profile evidence=312, avg profile/sample=6.24
dev subslot:  profile evidence=357, avg profile/sample=7.14

test field:   profile evidence=311, avg profile/sample=6.22
test subslot: profile evidence=361, avg profile/sample=7.22
```

当前状态：已生成数据：

```text
data/ppo_dev_subslot.jsonl
data/ppo_test_subslot.jsonl
```

待评估：先用当前主候选 checkpoint 做 dev rollout，不训练。

预期验证的问题：如果 subslot dev/test 改善，说明当前主要瓶颈确实是 coarse profile evidence；如果退化，则说明简单规则拆分引入噪声，需要更谨慎的人工/LLM 子槽位构造。

### 11.1 subslot dev 结果

GPU dev 评估配置：

```text
input: data/ppo_dev_subslot.jsonl
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
```

结果对照：

```text
baseline covered-evidence dev:
binary=0.7160
coverage=0.3599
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
binary=0.7280
coverage=0.3804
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
mean_output_evidence_coverage=0.0277
```

逐轮看，第 5 轮改善较明显：

```text
baseline turn5: clean=15 mixed=6 repeat_only=23 no=6 positive=21 negative=29
subslot turn5:  clean=20 mixed=5 repeat_only=20 no=5 positive=25 negative=25
```

结论：subslot dev 小幅正向，方向符合预期。它让第 5 轮细化追问更容易被计为新 evidence，降低 pure repeat。可以进入 test 评估，但目前仍不训练。


### 11.2 subslot test 结果

Test 评估配置同 dev，只把输入换成 `data/ppo_test_subslot.jsonl`。

结果对照：

```text
baseline covered-evidence test:
binary=0.7520
coverage=0.3724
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

subslot test:
binary=0.7480
coverage=0.3908
mean_reward_sum=3.3680
repeated_turns=70
no_evidence_turns=20
clean_new_turns=160
repeat_only_turns=43
mixed_new_repeated_turns=27
late_turn_positive_turns=47
late_turn_negative_turns=53
late_repeat_only_turns=40
late_no_evidence_turns=13
new_evidence_mentions=252
repeated_evidence_mentions=89
mean_profile_evidence_coverage=0.6573
mean_output_evidence_coverage=0.0657
```

逐轮对照：

```text
baseline turn4: clean=22 mixed=8  repeat_only=13 no=7 positive=30 negative=20
subslot turn4:  clean=17 mixed=6  repeat_only=19 no=8 positive=23 negative=27

baseline turn5: clean=10 mixed=12 repeat_only=19 no=9 positive=22 negative=28
subslot turn5:  clean=15 mixed=9  repeat_only=21 no=5 positive=24 negative=26
```

解释：

- subslot test 的 coverage 从 `0.3724` 升到 `0.3908`，new evidence mentions 从 `221` 升到 `252`，说明细粒度 evidence 确实能把一部分细化追问计为新信息。
- 但主 reward 基本持平略降，binary 从 `0.7520` 降到 `0.7480`，mean reward sum 从 `3.3740` 降到 `3.3680`。
- 第 5 轮有改善：no-evidence 从 `9` 降到 `5`，positive 从 `22` 升到 `24`。
- 第 4 轮明显变差：positive 从 `30` 降到 `23`，repeat_only 从 `13` 升到 `19`。
- 总体 repeated/repeat_only 变差：`repeated_turns 65 -> 70`，`repeat_only_turns 39 -> 43`，`late_repeat_only_turns 32 -> 40`。

当前决策：不采用简单规则 subslot 作为主线训练配置，也不基于它继续生成 train rollout。主候选仍保持：

```text
checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode=covered-evidence
reward_evidence_scope=all
profile_granularity=field
```

失败可能原因：

1. 简单按标点拆分 profile value 只能提高 reward 计数粒度，但没有真正改变 policy 对“已问过哪些父槽位”的理解。
2. covered-evidence prompt 当前仍按父槽位标签表达覆盖状态，subslot 让 reward 更细，但状态提示没有同步表达“同一父槽位下仍有未覆盖子事实”，所以模型仍会在后期围绕父槽位重复。
3. 部分 subslot 是语义上高度接近的并列短语，容易把原本应判为重复的追问改成 mixed 或 new evidence mentions，提升 coverage 但不一定提升真实提问质量。
4. test 的第 4 轮退化说明该方法改变了 oracle/evidence 匹配口径，但没有稳定改善策略本身。

后续方向：如果继续处理 profile 粒度，应该做“选择性 subslot”或“父槽位内细化状态”，而不是继续使用当前粗糙标点切分。更保守的方向是先做错误样本分类，找出哪些父槽位适合拆分，例如目标场景、薄弱点、学习偏好；哪些不该拆，例如简单时间、基础程度、资源偏好。

## 12. stratified split 重新评估

目标：检查此前多次出现的“dev 改善但 test 不泛化”是否来自旧 split 偶然性或领域/难度分布偏差。

新增固定 seed 分层划分：

```text
script: scripts/assign_stratified_splits.py
seed: 20260527
strata: task_type + domain_bucket + difficulty
output:
  data/tasks.stratified.jsonl
  data/ppo_train.stratified.jsonl
  data/ppo_dev.stratified.jsonl
  data/ppo_test.stratified.jsonl
```

评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
reward_evidence_scope: all
profile_granularity: field
```

Stratified dev：

```text
binary=0.7320
coverage=0.3675
mean_reward_sum=3.2660
repeated_turns=66
no_evidence_turns=21
repeat_only_turns=46
late_turn_positive_turns=48
late_turn_negative_turns=52
late_repeat_only_turns=37
late_no_evidence_turns=15
profile_coverage=210/306=0.6863
output_coverage=7/289=0.0242
oracle_fallback_rate=0.0000
```

Stratified test：

```text
binary=0.7760
coverage=0.3808
mean_reward_sum=3.5540
repeated_turns=57
no_evidence_turns=17
repeat_only_turns=39
late_turn_positive_turns=52
late_turn_negative_turns=48
late_repeat_only_turns=33
late_no_evidence_turns=15
profile_coverage=213/310=0.6871
output_coverage=10/280=0.0357
oracle_fallback_rate=0.0000
```

和旧 split 主候选对照：

```text
old dev:  binary=0.7160 coverage=0.3599 repeated=70 no_evidence=23
new dev:  binary=0.7320 coverage=0.3675 repeated=66 no_evidence=21

old test: binary=0.7520 coverage=0.3724 repeated=65 no_evidence=23
new test: binary=0.7760 coverage=0.3808 repeated=57 no_evidence=17
```

结论：

1. 新 stratified split 上，dev/test 没有继续出现明显背离；当前主候选在两边都保持正向指标。
2. 这说明此前“dev 上升但 test 不上升”的一部分原因可能是旧 50/50 小样本 split 的领域/难度偶然性，而不一定全是训练方法完全无效。
3. 但核心行为瓶颈仍在：output evidence coverage 只有 `2.4%/3.6%`，模型主要在问 profile，不会稳定询问产出规格；第 4-5 轮仍有大量 repeat-only。
4. 因此 stratified split 可以作为后续主评估口径，但不等于已经满足 full training readiness。下一步仍应先解决后期重复和 output_requirement 覆盖不足，再启动长训练曲线。

## 13. askable output preference 环境准备

目标：修复提问阶段把 final-answer checklist 当作 hidden evidence 的语义错位。

改动：

```text
output_requirements: 保留为最终答案 checklist
askable_output_preferences: 新增为用户可回答的输出偏好 evidence
output_evidence_mode=requirements|askable|both|none
```

已生成新 PPO split：

```text
data/ppo_train.stratified.askable.jsonl: 400 records, 2455 profile evidence, 1600 askable output preference evidence
data/ppo_dev.stratified.askable.jsonl: 50 records, 306 profile evidence, 200 askable output preference evidence
data/ppo_test.stratified.askable.jsonl: 50 records, 310 profile evidence, 200 askable output preference evidence
```

当前决策：先用当前主候选 `checkpoints/pig_qwen7b_state_256/iter_006` 在 askable dev/test 上评估，不训练。关键观察指标：

```text
askable_output_preference_coverage
output_evidence_coverage
late_repeat_only_turns
late_no_evidence_turns
```

如果 askable coverage 仍然很低，说明 7B policy 的行为支持集里缺少输出规格提问，需要 targeted SFT 轨迹注入；如果 coverage 明显上升，再考虑基于 askable 环境做保守 RL。

### 13.1 askable output preference baseline 结果

GPU 评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_state_256/iter_006
policy_state_mode: covered-evidence
reward_mode: shaped
reward_evidence_scope: all
input dev: data/ppo_dev.stratified.askable.jsonl
input test: data/ppo_test.stratified.askable.jsonl
```

Askable dev：

```text
binary=0.7360
coverage=0.4255
mean_reward_sum=3.2780
profile_evidence_coverage=0.6952
output_evidence_coverage=0.0150
askable_output_preference_coverage=3/200=0.0150
repeated_turns=61
no_evidence_turns=23
repeat_only_turns=43
late_repeat_only_turns=36
late_no_evidence_turns=16
```

Askable test：

```text
binary=0.7360
coverage=0.4187
mean_reward_sum=3.3260
profile_evidence_coverage=0.6700
output_evidence_coverage=0.0300
askable_output_preference_coverage=6/200=0.0300
repeated_turns=66
no_evidence_turns=15
repeat_only_turns=51
late_repeat_only_turns=44
late_no_evidence_turns=8
```

解释：

1. 将 output evidence 从 final-answer checklist 改为用户可回答的 askable preferences 后，output-side coverage 仍然极低，只有 `1.5%/3.0%`。
2. profile coverage 仍保持较高，约 `69.5%/67.0%`，说明当前 policy 仍主要围绕学习者画像提问。
3. 第 4-5 轮仍然大量退回已有 profile 槽位，test 的 `late_repeat_only_turns=44` 尤其明显。
4. 这验证了一个关键根因：当前 7B policy 的行为支持集里缺少稳定的“输出规格提问”模式。单纯把 reward 目标改得更合理，不能让模型凭空学会这类问题。

当前决策：下一步不直接 PPO。应先构造 targeted SFT/behavior seeding 数据，让 policy 见到“profile 基本覆盖后转向输出规格”的多轮轨迹，再用 RL 优化排序、去重和何时停止。

## 14. targeted behavior seeding 数据准备

目标：在直接 PPO 之前，先把“后期转向输出规格提问”的行为放进 7B policy 的行为支持集。

新增生成器：

```text
scripts/build_behavior_seed_data.py
```

生成方式：每条 askable train 环境构造 5 轮示范。前 3 轮按优先级问 profile evidence，后 2 轮问 askable output preference。prompt 仍使用现有 `covered-evidence` 状态，不向 policy 泄露 hidden evidence 值；hidden evidence 只作为用户回答出现。

已生成：

```text
data/behavior_seed/askable_train_seed_rollouts.jsonl: 400 rollouts
data/behavior_seed/askable_train_seed_rows.jsonl: 2000 rows
```

生成数据审计：

```text
mean_reward_per_turn=1.0000
mean_binary_reward_per_turn=1.0000
repeated_turns=0
no_evidence_turns=0
late_turn_positive_turns=800
late_repeat_only_turns=0
late_no_evidence_turns=0
askable_output_preference_coverage=800/1600=0.5000
```

当前 GPU 命令：先用 `train_precomputed_ppo.py` 做一次保守 behavior-seeding 更新，`advantage_mode=raw`，`learning_rate=5e-8`，`limit_rows=1000`，输出到：

```text
checkpoints/pig_qwen7b_behavior_seed_askable/iter_007
```

然后只跑 askable dev/test 评估。关键判断：`askable_output_preference_coverage` 是否从 baseline 的 `1.5%/3.0%` 明显上升，同时 late repeat/no-evidence 是否不恶化。

### 14.1 behavior-seeding iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_behavior_seed_askable/iter_007
train rows: 1000
learning_rate: 5e-8
advantage_mode: raw
```

Askable baseline 对照：

```text
askable baseline dev:  binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
behavior_seed dev:     binary=0.7240 reward_sum=3.2360 output=0.0400 repeated=68 no_evidence=18 repeat_only=51 late_repeat_only=45 late_no_evidence=11

askable baseline test: binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
behavior_seed test:    binary=0.7040 reward_sum=3.0980 output=0.0200 repeated=68 no_evidence=21 repeat_only=53 late_repeat_only=43 late_no_evidence=13
```

结论：不采用 `checkpoints/pig_qwen7b_behavior_seed_askable/iter_007` 作为主候选。

解释：

1. behavior seeding 对 dev 的 output coverage 有小幅提升，从 `1.5%` 到 `4.0%`，但 test 从 `3.0%` 降到 `2.0%`，没有泛化。
2. 主指标下降：dev binary `0.7360 -> 0.7240`，test binary `0.7360 -> 0.7040`。
3. late-turn 质量没有改善，dev 的 `late_repeat_only` 从 `36` 升到 `45`，test 的 `late_no_evidence` 从 `8` 升到 `13`。
4. 单纯用规则模板做 1000 行正向行为注入，不能稳定改变 7B 的真实 rollout 策略，且会扰动原有 profile 提问质量。

当前判断：问题不是“完全不能注入”，而是当前 seeding 形式太窄、太模板化、且训练目标没有负例/对比信号。下一步如果继续，应改为混合数据：保留高质量真实 policy profile 问题，再插入多样化 output-spec 问题；或生成 preference pairs/contrastive rows，而不是全正例模板行。

## 15. contrastive askable output-question seeding 准备

目标：修正上一轮全正例模板 seeding 的问题，用混合/对比式 rows 同时保留 profile 提问能力、提升 output-spec 提问，并压低第 4-5 轮重复 profile。

新增：

```text
scripts/build_contrastive_behavior_data.py
tests/test_contrastive_behavior_data.py
```

数据生成：

```text
input env: data/ppo_train.stratified.askable.jsonl
real profile source: data/rollouts_state_256/iter_005.jsonl
output rows: data/behavior_seed/askable_contrastive_rows.jsonl
rows: 2000
row_type_counts:
  positive_profile: 400, reward=0.5
  positive_output_spec: 800, reward=1.0
  negative_repeat_profile: 800, reward=-1.0
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_askable/iter_007
train input: data/behavior_seed/askable_contrastive_rows.jsonl
limit_rows: 1200
learning_rate: 2e-8
advantage_mode: raw
```

评估仍使用 askable dev/test。成功标准：askable output coverage 在 dev/test 同时高于 baseline，且 binary reward、late_repeat_only、late_no_evidence 不恶化。

### 15.1 contrastive askable iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_askable/iter_007
train input: data/behavior_seed/askable_contrastive_rows.jsonl
train rows used: 1200
learning_rate: 2e-8
advantage_mode: raw
```

Askable baseline / previous seeding / contrastive 对照：

```text
askable baseline dev:      binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
positive seed dev:         binary=0.7240 reward_sum=3.2360 output=0.0400 repeated=68 no_evidence=18 repeat_only=51 late_repeat_only=45 late_no_evidence=11
contrastive seed dev:      binary=0.7360 reward_sum=3.3020 output=0.0600 repeated=66 no_evidence=19 repeat_only=47 late_repeat_only=35 late_no_evidence=15

askable baseline test:     binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
positive seed test:        binary=0.7040 reward_sum=3.0980 output=0.0200 repeated=68 no_evidence=21 repeat_only=53 late_repeat_only=43 late_no_evidence=13
contrastive seed test:     binary=0.7920 reward_sum=3.6260 output=0.0550 repeated=48 no_evidence=21 repeat_only=31 late_repeat_only=22 late_no_evidence=13
```

结论：`checkpoints/pig_qwen7b_contrastive_askable/iter_007` 是 askable-output 方向目前最有价值的候选，但还不能直接作为最终主候选。

正向信号：

1. output coverage 在 dev/test 同时高于 askable baseline：dev `1.5% -> 6.0%`，test `3.0% -> 5.5%`。
2. test 主指标明显改善：binary `0.7360 -> 0.7920`，reward_sum `3.3260 -> 3.6260`。
3. test 后期重复大幅下降：late_repeat_only `44 -> 22`，repeat_only `51 -> 31`，repeated_turns `66 -> 48`。
4. 相比上一轮全正例 behavior seeding，contrastive rows 明显更稳定，说明“负例压低 late repeated profile”是有效信号。

风险：

1. dev 的 repeated/repeat_only 比 askable baseline 略高：repeated `61 -> 66`，repeat_only `43 -> 47`。
2. test 的 no_evidence 与 late_no_evidence 变差：no_evidence `15 -> 21`，late_no_evidence `8 -> 13`。
3. output coverage 绝对值仍低，最高只有 `6.0%/5.5%`，说明模型只是开始出现输出规格提问倾向，还没有真正学稳。

当前决策：不回退该方向，但也不启动长训练。下一步应做一次更稳的二阶段验证：

- 只评估不训练，重复跑 contrastive checkpoint 的 askable dev/test，估计随机生成方差；
- 或构造 v2 contrastive rows，减少过泛 output 问法导致的 no_evidence，同时保留 negative repeat profile。

## 16. contrastive v2 no-evidence seeding 准备

目标：在保留 contrastive v1 的 output-spec 提问提升和 late-repeat 降低效果的同时，显式压低第 4-5 轮的 no-evidence 问题。v1 的主要风险是 test no_evidence `15 -> 21`、late_no_evidence `8 -> 13`，因此 v2 增加一类负例：已经覆盖核心 profile 后，继续问文化兴趣、泛资源偏好、额外动机等不对应 evidence slot 的问题。

新增/修改：

```text
scripts/build_contrastive_behavior_data.py: 增加 negative_no_evidence rows 和 CLI 参数
tests/test_contrastive_behavior_data.py: 覆盖 no-evidence 负样本与 v2 row mix
scripts/run_current_gpu_job.sh: 切换到 v2 训练与 dev/test 评估
docs/gpu_commands_current.md: 保持单命令 GPU 入口
```

数据生成：

```text
input env: data/ppo_train.stratified.askable.jsonl
real profile source: data/rollouts_state_256/iter_005.jsonl
output rows: data/behavior_seed/askable_contrastive_v2_rows.jsonl
rows: 2000
row_type_counts:
  positive_profile: 400, reward=0.5
  positive_output_spec: 800, reward=1.0
  negative_repeat_profile: 400, reward=-1.0
  negative_no_evidence: 400, reward=-1.0
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_v2_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v2_rows.jsonl
limit_rows: 1200
learning_rate: 2e-8
advantage_mode: raw
```

成功标准：相比 askable baseline 和 contrastive v1，v2 至少应保留 test binary/reward_sum/repeat_only 的改善，同时降低 no_evidence 与 late_no_evidence；若 output coverage 小幅下降但 no-evidence 明显恢复，也可以作为更稳的候选继续评估。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_contrastive_behavior_data.py' -v: pass
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m py_compile scripts/build_contrastive_behavior_data.py: pass
python3 -m unittest discover -s tests -v: 105 tests pass
```

### 16.1 contrastive v2 askable iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_v2_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v2_rows.jsonl
train rows used: 1200
learning_rate: 2e-8
advantage_mode: raw
```

Askable baseline / contrastive v1 / contrastive v2 对照：

```text
askable baseline dev:      binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v1 dev:        binary=0.7360 reward_sum=3.3020 output=0.0600 repeated=66 no_evidence=19 repeat_only=47 late_repeat_only=35 late_no_evidence=15
contrastive v2 dev:        binary=0.7200 reward_sum=3.2000 output=0.0300 repeated=68 no_evidence=20 repeat_only=50 late_repeat_only=42 late_no_evidence=13

askable baseline test:     binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v1 test:       binary=0.7920 reward_sum=3.6260 output=0.0550 repeated=48 no_evidence=21 repeat_only=31 late_repeat_only=22 late_no_evidence=13
contrastive v2 test:       binary=0.7600 reward_sum=3.4580 output=0.0400 repeated=68 no_evidence=17 repeat_only=43 late_repeat_only=31 late_no_evidence=9
```

结论：v2 不作为主候选，但它验证了 no-evidence 负例方向有效。

解释：

1. v2 把 test no_evidence 从 v1 的 `21` 拉回到 `17`，late_no_evidence 从 `13` 拉回到 `9`，接近 baseline 的 `15/8`。
2. v2 仍高于 askable baseline 的 test 主指标：binary `0.7360 -> 0.7600`，reward_sum `3.3260 -> 3.4580`，output `0.0300 -> 0.0400`。
3. 但 v2 明显削弱了 v1 的核心收益：test late_repeat_only `22 -> 31`，repeat_only `31 -> 43`，dev 也从 `3.3020/0.7360` 退到 `3.2000/0.7200`。
4. 根因判断：不是 no-evidence 负例本身有害，而是 v2 为了固定 5 rows/env，把 negative_repeat_profile 从 2 个/env 减到 1 个/env，导致 repeat 压力不足。

下一步：构造 contrastive v3。恢复 v1 的 `2` 个 repeat 负例/env，同时额外加入 `1` 个 no-evidence 负例/env，即每条环境 `1 profile positive + 2 output positive + 2 repeat negative + 1 no-evidence negative`。

## 17. contrastive v3 repeat + no-evidence seeding 准备

目标：吸收 v2 的有效信号，同时修复 v2 repeat 压力不足的问题。v2 把 no-evidence 拉回来了，但 repeat 指标回潮；因此 v3 恢复 v1 的 `2` 个 repeat 负例/env，并额外加入 `1` 个 no-evidence 负例/env。

数据生成：

```text
input env: data/ppo_train.stratified.askable.jsonl
real profile source: data/rollouts_state_256/iter_005.jsonl
output rows: data/behavior_seed/askable_contrastive_v3_rows.jsonl
rows: 2400
row_type_counts:
  positive_profile: 400, reward=0.5
  positive_output_spec: 800, reward=1.0
  negative_repeat_profile: 800, reward=-1.0
  negative_no_evidence: 400, reward=-1.0
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_v3_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v3_rows.jsonl
limit_rows: 1200
learning_rate: 2e-8
advantage_mode: raw
```

成功标准：v3 应接近或保留 v1 的 repeat/late_repeat 改善，同时比 v1 降低 no_evidence/late_no_evidence。若 v3 的 test 指标介于 v1 和 v2 之间，但 dev 不再像 v2 那样下降，则它比 v2 更适合作为后续候选。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m unittest discover -s tests -v: 105 tests pass
```

### 17.1 contrastive v3 askable iter_007 结果与截断根因

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_v3_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v3_rows.jsonl
train rows used: 1200
learning_rate: 2e-8
advantage_mode: raw
```

Askable baseline / contrastive v1 / v2 / v3 对照：

```text
askable baseline dev:      binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v1 dev:        binary=0.7360 reward_sum=3.3020 output=0.0600 repeated=66 no_evidence=19 repeat_only=47 late_repeat_only=35 late_no_evidence=15
contrastive v2 dev:        binary=0.7200 reward_sum=3.2000 output=0.0300 repeated=68 no_evidence=20 repeat_only=50 late_repeat_only=42 late_no_evidence=13
contrastive v3 dev:        binary=0.7800 reward_sum=3.5960 output=0.0900 repeated=69 no_evidence=14 repeat_only=41 late_repeat_only=35 late_no_evidence=11

askable baseline test:     binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v1 test:       binary=0.7920 reward_sum=3.6260 output=0.0550 repeated=48 no_evidence=21 repeat_only=31 late_repeat_only=22 late_no_evidence=13
contrastive v2 test:       binary=0.7600 reward_sum=3.4580 output=0.0400 repeated=68 no_evidence=17 repeat_only=43 late_repeat_only=31 late_no_evidence=9
contrastive v3 test:       binary=0.7600 reward_sum=3.4460 output=0.0500 repeated=66 no_evidence=19 repeat_only=41 late_repeat_only=34 late_no_evidence=11
```

结论：v3 不能直接作为主候选。dev 很强，但 test 没有保住 v1 的主收益，也没有保住 v2 的 no-evidence 恢复。

根因检查发现一个比 row 配比更重要的问题：`train_precomputed_ppo.py --limit-rows 1200` 是从输入文件前部截断。v3 每个环境有 6 行，所以前 1200 行只覆盖前 200 个 train 环境。

```text
v1 rows: total=2000, first_1200_unique_envs=240, row_types={positive_profile:240, positive_output_spec:480, negative_repeat_profile:480}
v2 rows: total=2000, first_1200_unique_envs=240, row_types={positive_profile:240, positive_output_spec:480, negative_repeat_profile:240, negative_no_evidence:240}
v3 rows: total=2400, first_1200_unique_envs=200, row_types={positive_profile:200, positive_output_spec:400, negative_repeat_profile:400, negative_no_evidence:200}
```

更严重的是，v3 前 1200 行对应的 200 个环境只包含：

```text
task_type: exam_preparation=40, skill_learning=160
missing: project_based=0, diagnosis_remediation=0
```

因此 v3 结果混入了 first-N 训练截断偏差，不能单纯解释为配比优劣。

### 17.2 contrastive v3 shuffled 准备

下一步最小改动：不改学习率、不改 reward、不改 v3 配比，只把 v3 rows 用固定 seed 打乱，让 `--limit-rows 1200` 覆盖接近完整 train 环境。

```text
source: data/behavior_seed/askable_contrastive_v3_rows.jsonl
output: data/behavior_seed/askable_contrastive_v3_shuffled_rows.jsonl
shuffle_seed: 20260528
total_rows: 2400
first_1200_unique_envs: 395
first_1200_row_types:
  positive_profile: 213
  positive_output_spec: 392
  negative_repeat_profile: 392
  negative_no_evidence: 203
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_v3_shuffled_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v3_shuffled_rows.jsonl
limit_rows: 1200
learning_rate: 2e-8
advantage_mode: raw
```

成功标准：如果 shuffled v3 明显优于 v3，说明前面多轮小样本 seeding 结果受 first-N 截断影响很大；后续应把训练脚本改成内置 deterministic shuffle 或 sample-by-env，而不是继续依赖输入顺序。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m unittest discover -s tests -v: 105 tests pass
```

### 17.3 contrastive v3 shuffled iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_v3_shuffled_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v3_shuffled_rows.jsonl
train rows used: 1200
learning_rate: 2e-8
advantage_mode: raw
```

对照：

```text
askable baseline dev:      binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v1 dev:        binary=0.7360 reward_sum=3.3020 output=0.0600 repeated=66 no_evidence=19 repeat_only=47 late_repeat_only=35 late_no_evidence=15
contrastive v2 dev:        binary=0.7200 reward_sum=3.2000 output=0.0300 repeated=68 no_evidence=20 repeat_only=50 late_repeat_only=42 late_no_evidence=13
contrastive v3 dev:        binary=0.7800 reward_sum=3.5960 output=0.0900 repeated=69 no_evidence=14 repeat_only=41 late_repeat_only=35 late_no_evidence=11
contrastive v3 shuffled dev: binary=0.7680 reward_sum=3.5180 output=0.0400 repeated=71 no_evidence=15 repeat_only=43 late_repeat_only=36 late_no_evidence=10

askable baseline test:     binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v1 test:       binary=0.7920 reward_sum=3.6260 output=0.0550 repeated=48 no_evidence=21 repeat_only=31 late_repeat_only=22 late_no_evidence=13
contrastive v2 test:       binary=0.7600 reward_sum=3.4580 output=0.0400 repeated=68 no_evidence=17 repeat_only=43 late_repeat_only=31 late_no_evidence=9
contrastive v3 test:       binary=0.7600 reward_sum=3.4460 output=0.0500 repeated=66 no_evidence=19 repeat_only=41 late_repeat_only=34 late_no_evidence=11
contrastive v3 shuffled test: binary=0.7480 reward_sum=3.3440 output=0.0700 repeated=55 no_evidence=24 repeat_only=39 late_repeat_only=28 late_no_evidence=17
```

结论：v3 shuffled 不采用。它验证了打乱后训练覆盖更均匀，但没有带来更好的 test 泛化。

观察：

1. v3 shuffled test 的 output coverage 最高：`0.0700`，说明输出规格提问能力有被注入。
2. v3 shuffled test 的 repeat 指标比 baseline 好：repeat_only `51 -> 39`，late_repeat_only `44 -> 28`。
3. 但 no-evidence 明显恶化：no_evidence `15 -> 24`，late_no_evidence `8 -> 17`，导致 reward_sum 低于 baseline/v1/v2。
4. late no-evidence 样例多为资源、平台、教材、工具、泛偏好问题；这类问题看似合理，但当前 evidence schema 不奖励，且会挤占真正的 profile/output-spec slot。

当前判断：first-N 截断确实是训练评估中的一个混杂因素，但不是 v3 test 退化的唯一原因。为了隔离“打乱输入顺序”和“v3 配比”两个变量，下一步应跑 `v1_shuffled`：保持 v1 配比不变，只对 v1 rows 固定 seed shuffle。

## 18. contrastive v1 shuffled 准备

目标：隔离输入顺序和 row 配比两个变量。v1 是目前 test reward 和 late-repeat 最强的候选，但原始 v1 的 `--limit-rows 1200` 只覆盖前 240 个 train 环境，且只包含 `skill_learning + exam_preparation`。v3 shuffled 说明更均匀覆盖并不自动提升 test，因此需要先验证 v1 的优势是否依赖 first-N 偏置。

数据生成：

```text
source: data/behavior_seed/askable_contrastive_rows.jsonl
output: data/behavior_seed/askable_contrastive_shuffled_rows.jsonl
shuffle_seed: 20260528
total_rows: 2000
first_1200_unique_envs: 396
first_1200_row_types:
  positive_profile: 244
  positive_output_spec: 475
  negative_repeat_profile: 481
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_shuffled_askable/iter_007
train input: data/behavior_seed/askable_contrastive_shuffled_rows.jsonl
limit_rows: 1200
learning_rate: 2e-8
advantage_mode: raw
```

判断标准：

1. 如果 v1_shuffled 接近或超过 v1，说明 v1 配比本身有效，后续应把训练脚本改成 deterministic shuffle/sample-by-env，并以 v1 配比作为主分支。
2. 如果 v1_shuffled 明显退化，说明原始 v1 的收益与前 240 个环境偏置有关，不能把 v1 当作稳健候选。
3. 如果 output coverage 升但 no-evidence 升，说明当前 output-spec 模板仍会诱导外围资源/平台问题，后续要把 no-evidence 负例做成更贴近真实失败分布，而不是笼统的文化兴趣负例。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m unittest discover -s tests -v: 105 tests pass
```

### 18.1 contrastive v1 shuffled iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_shuffled_askable/iter_007
train input: data/behavior_seed/askable_contrastive_shuffled_rows.jsonl
train rows used: 1200
learning_rate: 2e-8
advantage_mode: raw
```

对照：

```text
askable baseline dev:       binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v1 dev:         binary=0.7360 reward_sum=3.3020 output=0.0600 repeated=66 no_evidence=19 repeat_only=47 late_repeat_only=35 late_no_evidence=15
contrastive v1 shuffled dev: binary=0.7560 reward_sum=3.4880 output=0.0350 repeated=74 no_evidence=8 repeat_only=53 late_repeat_only=43 late_no_evidence=5

askable baseline test:       binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v1 test:         binary=0.7920 reward_sum=3.6260 output=0.0550 repeated=48 no_evidence=21 repeat_only=31 late_repeat_only=22 late_no_evidence=13
contrastive v1 shuffled test: binary=0.7440 reward_sum=3.3500 output=0.0300 repeated=62 no_evidence=19 repeat_only=45 late_repeat_only=38 late_no_evidence=13
```

结论：原始 v1 的强 test 收益不能在 shuffled 版本中保留。v1_shuffled 只比 baseline 略好，明显弱于 v1，因此原始 v1 不能作为稳健主候选。

解释：

1. v1_shuffled 证明 first-N 截断/训练覆盖确实会影响结论；原始 v1 前 1200 行只覆盖 `skill_learning + exam_preparation` 的前 240 个环境。
2. v1_shuffled 的 test output coverage 回到 baseline `0.0300`，说明 v1 的 output 提升并不稳。
3. v1_shuffled 的 test late_repeat_only `38` 仍好于 baseline `44`，但远差于原始 v1 的 `22`。
4. v1_shuffled dev no_evidence 很低，但 repeat 变差，说明当前训练信号仍在“少问外围问题”和“少重复”之间摇摆。

工程修复：`scripts/train_precomputed_ppo.py` 增加 `--shuffle-seed`，在 `--limit-rows` 前确定性打乱 rows，并写入 checkpoint metadata。后续 GPU 命令不应再依赖手工预打乱文件。

新的根因补充：v3 的 no-evidence 负例没有覆盖真实失败分布。`negative_no_evidence_rows_per_env=1` 只取 `NO_EVIDENCE_NEGATIVE_QUESTIONS[0]`，也就是文化兴趣类问题；但 shuffled v3 的 late no-evidence 失败主要是资源、平台、教材、工具、泛偏好问题。下一步应修正 no-evidence 负例生成，让每个环境的一条负例也能按 id/index 轮转覆盖不同失败类型。

## 19. contrastive v4 rotated no-evidence 准备

目标：修复 v3/v3_shuffled 的 no-evidence 负例覆盖问题。上一轮发现 `negative_no_evidence_rows_per_env=1` 时，旧实现总是取第一条文化兴趣负例，没有训练到 test 中常见的资源、平台、教材、工具、泛偏好失败模式。

代码修复：

```text
scripts/train_precomputed_ppo.py:
  增加 --shuffle-seed，在 --limit-rows 前确定性 shuffle rows，并写入 checkpoint metadata。

scripts/build_contrastive_behavior_data.py:
  negative_no_evidence rows 按环境 id 后缀轮转负例类型。
  单条 no-evidence 负例也会覆盖文化兴趣、资源/平台/教材/工具、额外动机三类失败模式。
```

数据生成：

```text
input env: data/ppo_train.stratified.askable.jsonl
real profile source: data/rollouts_state_256/iter_005.jsonl
output rows: data/behavior_seed/askable_contrastive_v4_rotated_noevidence_rows.jsonl
rows: 2400
row_type_counts:
  positive_profile: 400
  positive_output_spec: 800
  negative_repeat_profile: 800
  negative_no_evidence: 400
negative_no_evidence question distribution:
  136: 额外兴趣点/动机
  134: 教材/资源/平台/工具
  130: 文化/历史/艺术话题
```

训练截断检查：

```text
--shuffle-seed: 20260528
--limit-rows: 1200
limited_unique_envs: 395
limited_row_types:
  positive_profile: 213
  positive_output_spec: 392
  negative_repeat_profile: 392
  negative_no_evidence: 203
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v4_rotated_noevidence_rows.jsonl
limit_rows: 1200
shuffle_seed: 20260528
learning_rate: 2e-8
advantage_mode: raw
```

判断标准：v4 应重点看 test no_evidence/late_no_evidence 是否从 v3_shuffled 的 `24/17` 回落，同时 repeat_only/late_repeat_only 是否仍明显好于 baseline。若 no-evidence 没有改善，说明单纯负例模板不足以抑制外围问题，需要改 reward/evidence schema 或训练目标，而不是继续堆模板。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_contrastive_behavior_data.py' -v: pass
python3 -m unittest discover -s tests -p 'test_train_precomputed_ppo.py' -v: pass
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m py_compile scripts/train_precomputed_ppo.py scripts/build_contrastive_behavior_data.py: pass
python3 -m unittest discover -s tests -v: 107 tests pass
```

### 19.1 contrastive v4 rotated no-evidence iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v4_rotated_noevidence_rows.jsonl
train rows used: 1200
shuffle_seed: 20260528
learning_rate: 2e-8
advantage_mode: raw
```

对照：

```text
askable baseline dev:          binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v1 shuffled dev:   binary=0.7560 reward_sum=3.4880 output=0.0350 repeated=74 no_evidence=8  repeat_only=53 late_repeat_only=43 late_no_evidence=5
contrastive v3 shuffled dev:   binary=0.7680 reward_sum=3.5180 output=0.0400 repeated=71 no_evidence=15 repeat_only=43 late_repeat_only=36 late_no_evidence=10
contrastive v4 rotated dev:    binary=0.7440 reward_sum=3.3920 output=0.0300 repeated=73 no_evidence=12 repeat_only=52 late_repeat_only=41 late_no_evidence=6

askable baseline test:         binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v1 shuffled test:  binary=0.7440 reward_sum=3.3500 output=0.0300 repeated=62 no_evidence=19 repeat_only=45 late_repeat_only=38 late_no_evidence=13
contrastive v3 shuffled test:  binary=0.7480 reward_sum=3.3440 output=0.0700 repeated=55 no_evidence=24 repeat_only=39 late_repeat_only=28 late_no_evidence=17
contrastive v4 rotated test:   binary=0.7640 reward_sum=3.4880 output=0.0500 repeated=63 no_evidence=16 repeat_only=43 late_repeat_only=35 late_no_evidence=11
```

结论：v4 是目前最稳的 shuffled/robust 候选，但还不能进入长训练。

正向信号：

1. v4 test 主指标高于 askable baseline 和所有 shuffled 对照：binary `0.7640`，reward_sum `3.4880`。
2. output coverage 高于 baseline：`0.0300 -> 0.0500`。
3. repeat 指标优于 baseline：repeat_only `51 -> 43`，late_repeat_only `44 -> 35`。
4. rotated no-evidence 负例有效缓解了 v3_shuffled 的 no-evidence 崩坏：no_evidence `24 -> 16`，late_no_evidence `17 -> 11`。

风险：

1. dev repeat 仍明显偏高：repeat_only `52`、late_repeat_only `41`，差于 baseline。
2. test late_no_evidence `11` 仍差于 baseline `8`。
3. late no-evidence 样例仍包含资源/课程/教材/工具/领域选择问题，说明模板负例有帮助但未彻底解决外围问题。

下一步：只做一个小的 repeat-heavy 对照，不改 no-evidence 轮转、不改 shuffle、不改学习率。把 negative_repeat_profile 从 `2/env` 增到 `3/env`，验证是否能降低 repeat_only/late_repeat_only，同时观察 no_evidence 是否再次恶化。

## 20. contrastive v5 repeat-heavy 准备

目标：在 v4 的基础上只增强 repeat 负例压力，验证能否降低 repeat_only/late_repeat_only。v4 修复了 v3_shuffled 的 no-evidence 崩坏，但 repeat 仍偏高，尤其 dev repeat_only `52`、late_repeat_only `41`。

数据生成：

```text
input env: data/ppo_train.stratified.askable.jsonl
real profile source: data/rollouts_state_256/iter_005.jsonl
output rows: data/behavior_seed/askable_contrastive_v5_repeat_heavy_rows.jsonl
rows: 2800
row_type_counts:
  positive_profile: 400
  positive_output_spec: 800
  negative_repeat_profile: 1200
  negative_no_evidence: 400
```

训练截断检查：

```text
--shuffle-seed: 20260528
--limit-rows: 1200
limited_unique_envs: 392
limited_row_types:
  positive_profile: 183
  positive_output_spec: 359
  negative_repeat_profile: 481
  negative_no_evidence: 177
limited_reward_mean: -0.1729
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint output: checkpoints/pig_qwen7b_contrastive_v5_repeat_heavy_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v5_repeat_heavy_rows.jsonl
limit_rows: 1200
shuffle_seed: 20260528
learning_rate: 2e-8
advantage_mode: raw
```

判断标准：v5 只有在 repeat_only/late_repeat_only 低于 v4 且 no_evidence/late_no_evidence 不明显恶化时才有价值。若 repeat 降低但 no-evidence 上升或 output coverage 下降，说明继续加模板负例是在移动错误类型，不应作为主方向。

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m py_compile scripts/train_precomputed_ppo.py scripts/build_contrastive_behavior_data.py: pass
python3 -m unittest discover -s tests -v: 107 tests pass
```

### 20.1 contrastive v5 repeat-heavy iter_007 结果

GPU 脚本：

```text
scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
checkpoint: checkpoints/pig_qwen7b_contrastive_v5_repeat_heavy_askable/iter_007
train input: data/behavior_seed/askable_contrastive_v5_repeat_heavy_rows.jsonl
train rows used: 1200
shuffle_seed: 20260528
learning_rate: 2e-8
advantage_mode: raw
```

对照：

```text
askable baseline dev:        binary=0.7360 reward_sum=3.2780 output=0.0150 repeated=61 no_evidence=23 repeat_only=43 late_repeat_only=36 late_no_evidence=16
contrastive v4 rotated dev:  binary=0.7440 reward_sum=3.3920 output=0.0300 repeated=73 no_evidence=12 repeat_only=52 late_repeat_only=41 late_no_evidence=6
contrastive v5 repeat dev:   binary=0.7120 reward_sum=3.1400 output=0.0400 repeated=75 no_evidence=22 repeat_only=50 late_repeat_only=40 late_no_evidence=18

askable baseline test:       binary=0.7360 reward_sum=3.3260 output=0.0300 repeated=66 no_evidence=15 repeat_only=51 late_repeat_only=44 late_no_evidence=8
contrastive v4 rotated test: binary=0.7640 reward_sum=3.4880 output=0.0500 repeated=63 no_evidence=16 repeat_only=43 late_repeat_only=35 late_no_evidence=11
contrastive v5 repeat test:  binary=0.7480 reward_sum=3.3800 output=0.0450 repeated=63 no_evidence=18 repeat_only=45 late_repeat_only=36 late_no_evidence=11
```

结论：v5 不采用。增强 repeat 负例没有降低 repeat，反而损害 dev/test 主指标并增加 no-evidence。

解释：

1. test late_repeat_only `35 -> 36`，repeat_only `43 -> 45`，说明增加 repeat 负例没有产生目标收益。
2. dev no_evidence `12 -> 22`，late_no_evidence `6 -> 18`，说明更强的负向模板压力使模型把错误转移到外围问题，而不是学会更好地选择新 evidence。
3. v5 的 limited_reward_mean 是 `-0.1729`，比 v4 更负，可能导致训练整体偏向抑制而非精确选择。
4. v4/v5 late no-evidence 仍集中在资源、课程、教材、工具、领域选择、历史经验等类别。这些问题有时看似合理，但当前 evidence schema 不奖励；继续堆模板负例只是在移动错误类型。

当前决策：保留 v4 作为目前最稳的 shuffled 候选；停止继续做简单负例比例实验。下一步应从 prompt/evidence schema 层面处理外围问题：要么明确禁止无证据资源/平台/工具偏好问题，要么把确实重要的项目主题/资源约束转成可奖励 slot。

### 21. v4 checkpoint + covered-evidence-v2 prompt guard 评估准备

目的：不再继续训练新 checkpoint，先验证现有最稳的 shuffled 候选 v4 在更严格状态提示下是否能减少 late no-evidence。当前主要失败形态不是 repeat 负例数量不足，而是模型在后几轮转向资源、平台、教材、工具、泛兴趣等当前 evidence schema 不奖励的问题。

评估配置：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
policy_state_mode: covered-evidence-v2
reward_mode: shaped
reward_evidence_scope: all
dev output: data/eval_rollouts_contrastive_v4_v2state_askable_dev/iter_007.jsonl
test output: data/test_rollouts_contrastive_v4_v2state_askable/iter_007.jsonl
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
```

决策标准：

```text
采用条件：test reward/output/repeat 至少接近 v4，且 no_evidence/late_no_evidence 明显低于 v4。
拒绝条件：late_no_evidence 不降，或 reward/coverage 明显退化。
```

本地验证：

```text
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: pass
bash -n scripts/run_current_gpu_job.sh: pass
python3 -m py_compile scripts/build_ppo_dataset.py scripts/generate_rollout_batch.py: pass
python3 -m unittest discover -s tests -v: 107 tests pass
```

### 21.1 v4 checkpoint + covered-evidence-v2 prompt guard 结果

GPU 脚本：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
policy_state_mode: covered-evidence-v2
dev output: data/eval_rollouts_contrastive_v4_v2state_askable_dev/iter_007.jsonl
test output: data/test_rollouts_contrastive_v4_v2state_askable/iter_007.jsonl
```

结果对照：

```text
contrastive v4 rotated dev:     binary=0.7440 reward_sum=3.3920 output=0.0300 repeated=73 no_evidence=12 repeat_only=52 late_repeat_only=41 late_no_evidence=6
v4 + covered-evidence-v2 dev:   binary=0.7840 reward_sum=3.6260 output=0.0350 repeated=60 no_evidence=13 repeat_only=41 late_repeat_only=32 late_no_evidence=8

contrastive v4 rotated test:    binary=0.7640 reward_sum=3.4880 output=0.0500 repeated=63 no_evidence=16 repeat_only=43 late_repeat_only=35 late_no_evidence=11
v4 + covered-evidence-v2 test:  binary=0.7680 reward_sum=3.4820 output=0.0100 repeated=52 no_evidence=21 repeat_only=37 late_repeat_only=33 late_no_evidence=11
```

结论：v2 不直接采用为最终配置，但它提供了有价值的方向。它在 dev 上显著提升，并在 test 上显著降低 repeated/repeat_only；问题是 test no_evidence 增多，且 askable output preference coverage 从 v4 的 `0.0500` 降到 `0.0100`。

根因判断：v2 的状态提示更强地驱动模型围绕 profile 槽位补全，降低了重复，但没有明确告诉模型哪些 output preference 仍未覆盖。模型因此更少问方案粒度、输出形式、评价标准、交付物验收等问题，转而继续在 profile 或外围细节上打转。

### 22. covered-evidence-v3 output-aware prompt guard 评估准备

修复思路：不继续训练 checkpoint；只改状态提示。v3 保留 v2 的低价值问题约束，同时显式列出“仍未覆盖的输出偏好类别”，只暴露类别标签，不暴露 hidden answer text。

新增行为：

```text
policy_state_mode: covered-evidence-v3
状态提示新增：仍未覆盖的输出偏好类别：方案粒度、输出形式、评价/自测标准等。
约束：若核心学习者信息已基本明确，优先询问仍未覆盖的输出偏好；不要询问资源、社群、平台或泛兴趣。
```

当前 GPU 脚本：

```text
scripts/run_current_gpu_job.sh
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
policy_state_mode: covered-evidence-v3
dev output: data/eval_rollouts_contrastive_v4_v3state_askable_dev/iter_007.jsonl
test output: data/test_rollouts_contrastive_v4_v3state_askable/iter_007.jsonl
```

判断标准：v3 只有在保持 v2 的 repeat 改善，同时把 test output coverage 拉回接近 v4、且 no_evidence 不继续恶化时才采用。

### 22.1 covered-evidence-v3 output-aware prompt guard 结果

GPU 脚本：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
policy_state_mode: covered-evidence-v3
dev output: data/eval_rollouts_contrastive_v4_v3state_askable_dev/iter_007.jsonl
test output: data/test_rollouts_contrastive_v4_v3state_askable/iter_007.jsonl
```

结果对照：

```text
contrastive v4 rotated dev:     binary=0.7440 reward_sum=3.3920 coverage=0.4255 output=0.0300 repeated=73 no_evidence=12 repeat_only=52 late_repeat_only=41 late_no_evidence=6
v4 + covered-evidence-v2 dev:   binary=0.7840 reward_sum=3.6260 coverage=0.4571 output=0.0350 repeated=60 no_evidence=13 repeat_only=41 late_repeat_only=32 late_no_evidence=8
v4 + covered-evidence-v3 dev:   binary=0.8520 reward_sum=4.0880 coverage=0.5018 output=0.4100 repeated=58 no_evidence=4  repeat_only=33 late_repeat_only=23 late_no_evidence=2

contrastive v4 rotated test:    binary=0.7640 reward_sum=3.4880 coverage=0.4187 output=0.0500 repeated=63 no_evidence=16 repeat_only=43 late_repeat_only=35 late_no_evidence=11
v4 + covered-evidence-v2 test:  binary=0.7680 reward_sum=3.4820 coverage=0.4322 output=0.0100 repeated=52 no_evidence=21 repeat_only=37 late_repeat_only=33 late_no_evidence=11
v4 + covered-evidence-v3 test:  binary=0.8800 reward_sum=4.2620 coverage=0.5256 output=0.5150 repeated=48 no_evidence=3  repeat_only=27 late_repeat_only=21 late_no_evidence=2
```

结论：v3 是当前最强推理配置，显著改善 dev/test 主指标、output preference coverage、repeat 和 no-evidence。它证明前期失败不是 RL 无法学，而是状态提示没有把“可问的 output preference slot”暴露给 policy；v3 只暴露 slot label，不暴露 hidden answer，因此不是答案泄露。

残余风险：v3 会更早询问输出偏好。test 第 1 轮有 20/50 条命中 askable output preference，33/50 条命中 profile field；不是完全失控，但 profile coverage 从 v2 test 的 `0.7062` 降到 `0.5343`。因此 v3 可以作为当前候选，但进入训练前需要确认 train rollout 质量同样稳定。

下一步 GPU 脚本改为只跑 train rollout 质量检查，不训练：

```text
input: data/ppo_train.stratified.askable.jsonl
limit: 256
output: data/train_rollouts_contrastive_v4_v3state_askable_256/iter_007.jsonl
policy_state_mode: covered-evidence-v3
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
```

### 22.2 v3 train rollout 256 质量检查结果

GPU 脚本：

```text
input: data/ppo_train.stratified.askable.jsonl
limit: 256
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
policy_state_mode: covered-evidence-v3
output: data/train_rollouts_contrastive_v4_v3state_askable_256/iter_007.jsonl
```

结果：

```text
records=256
mean_reward_sum=4.3555
mean_binary_reward_per_turn=0.8953
mean_coverage=0.5330
mean_profile_evidence_coverage=0.5328
mean_output_evidence_coverage=0.5332
repeated_turns=223 / 1280
no_evidence_turns=14 / 1280
repeat_only_turns=120 / 1280
late_repeat_only_turns=96
late_no_evidence_turns=9
clean_new_turns=1043 / 1280
```

结论：train rollout 质量通过。它和 dev/test v3 的分布一致：profile/output coverage 基本均衡，no-evidence 很低，repeat 主要集中在第 4-5 轮。可以进入一次保守单步更新，但仍不能开启长训练。

下一步 GPU 脚本：

```text
1. format data/train_rollouts_contrastive_v4_v3state_askable_256/iter_007.jsonl
   -> data/verl_contrastive_v4_v3state_train_256/iter_007.jsonl
2. train_precomputed_ppo.py
   input: data/verl_contrastive_v4_v3state_train_256/iter_007.jsonl
   start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
   output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
   lr: 1e-8
   rows: 1280
   advantage_mode: raw
3. evaluate updated checkpoint on stratified askable dev/test with covered-evidence-v3
```

采用条件：updated checkpoint 必须至少接近 v3 prompt-only dev/test，并且不能明显恶化 no_evidence、late_no_evidence、output coverage。若更新后 dev/test 退化，则停止训练更新，保留 prompt-only v3 作为当前最佳推理配置。

### 22.3 v3 train-rollout 单步更新 iter_008 结果

GPU 脚本：

```text
format input: data/train_rollouts_contrastive_v4_v3state_askable_256/iter_007.jsonl
training rows: data/verl_contrastive_v4_v3state_train_256/iter_007.jsonl
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_rotated_noevidence_askable/iter_007
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
learning_rate: 1e-8
rows: 1280
shuffle_seed: 20260528
advantage_mode: raw
```

训练输入统计：

```text
loaded rows: 1280
reward_mean=0.8711
reward_min=-0.5000
reward_max=1.0000
```

结果对照：

```text
v3 prompt-only dev:      binary=0.8520 reward_sum=4.0880 coverage=0.5018 profile=0.5631 output=0.4100 repeated=58 no_evidence=4 repeat_only=33 late_repeat_only=23 late_no_evidence=2
v3 iter_008 update dev:  binary=0.8840 reward_sum=4.2920 coverage=0.5175 profile=0.5370 output=0.4900 repeated=50 no_evidence=2 repeat_only=27 late_repeat_only=20 late_no_evidence=2

v3 prompt-only test:     binary=0.8800 reward_sum=4.2620 coverage=0.5256 profile=0.5343 output=0.5150 repeated=48 no_evidence=3 repeat_only=27 late_repeat_only=21 late_no_evidence=2
v3 iter_008 update test: binary=0.9040 reward_sum=4.4180 coverage=0.5271 profile=0.5457 output=0.5000 repeated=52 no_evidence=1 repeat_only=23 late_repeat_only=16 late_no_evidence=1
```

结论：采用 `iter_008` 作为当前最佳 checkpoint。单步更新在 dev/test 上都提升主指标，并进一步降低 no-evidence、repeat_only 和 late_repeat_only。test repeated_turns 从 `48` 到 `52` 有小幅上升，但 repeat_only 和 late_repeat_only 同时下降，说明更多是 mixed repeated，不是纯重复恶化。

当前最佳配置：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_evidence_scope: all
output_evidence_mode: askable
```

下一步不直接继续训练。先用 `iter_008 + covered-evidence-v3` 生成全量 400 条 train rollout 并 audit，确认更新后的 train 分布没有被 256 子集带偏。若 400 train rollout 仍稳定，再考虑第二次保守更新。

### 22.4 iter_008 v3 train rollout 400 质量检查结果

GPU 脚本：

```text
input: data/ppo_train.stratified.askable.jsonl
limit: 400
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
output: data/train_rollouts_contrastive_v4_v3state_update_400/iter_008.jsonl
```

结果：

```text
records=400
mean_reward_sum=4.3880
mean_binary_reward_per_turn=0.9005
mean_coverage=0.5314
mean_profile_evidence_coverage=0.5622
mean_output_evidence_coverage=0.4850
repeated_turns=393 / 2000
no_evidence_turns=20 / 2000
repeat_only_turns=179 / 2000
late_repeat_only_turns=129
late_no_evidence_turns=14
clean_new_turns=1587 / 2000
```

结论：400 条 train rollout 质量通过。相对 256 条检查，reward/binary 基本持平略升，profile coverage 更高，output coverage 略低但仍远高于旧分支；no-evidence 仍很低。可以做第二次单步更新，但为了避免连续更新过冲，学习率从 `1e-8` 降到 `5e-9`。

下一步 GPU 脚本：

```text
1. format data/train_rollouts_contrastive_v4_v3state_update_400/iter_008.jsonl
   -> data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl
2. train_precomputed_ppo.py
   input: data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl
   start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
   output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_009
   lr: 5e-9
   rows: 2000
   advantage_mode: raw
3. evaluate iter_009 on stratified askable dev/test with covered-evidence-v3
```

采用条件：iter_009 必须在 dev/test 上至少不低于 iter_008，尤其不能恶化 no_evidence、late_no_evidence 和 output coverage。如果退化，停止第二次更新分支，保留 iter_008。

### 22.5 第二次 v3 单步更新 iter_009 结果

GPU 脚本：

```text
format input: data/train_rollouts_contrastive_v4_v3state_update_400/iter_008.jsonl
training rows: data/verl_contrastive_v4_v3state_update_train_400/iter_008.jsonl
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_009
learning_rate: 5e-9
rows: 2000
shuffle_seed: 20260529
advantage_mode: raw
```

训练输入统计：

```text
loaded rows: 2000
reward_mean=0.8776
reward_min=-0.5000
reward_max=1.0000
```

结果对照：

```text
iter_008 dev: binary=0.8840 reward_sum=4.2920 coverage=0.5175 profile=0.5370 output=0.4900 repeated=50 no_evidence=2 repeat_only=27 late_repeat_only=20 late_no_evidence=2
iter_009 dev: binary=0.8560 reward_sum=4.1180 coverage=0.5021 profile=0.5138 output=0.4850 repeated=59 no_evidence=3 repeat_only=33 late_repeat_only=26 late_no_evidence=1

iter_008 test: binary=0.9040 reward_sum=4.4180 coverage=0.5271 profile=0.5457 output=0.5000 repeated=52 no_evidence=1 repeat_only=23 late_repeat_only=16 late_no_evidence=1
iter_009 test: binary=0.8840 reward_sum=4.2980 coverage=0.5253 profile=0.5252 output=0.5250 repeated=52 no_evidence=1 repeat_only=28 late_repeat_only=22 late_no_evidence=1
```

结论：拒绝 `iter_009`，保留 `iter_008` 为当前最佳。第二次更新虽然保持 no-evidence 很低，并在 test output coverage 上略升，但 dev/test 主指标均下降，repeat_only 和 late_repeat_only 明显回升。这说明继续用高分 rollout 做预计算 PPO 更新已经开始过拟合或改变提问节奏，不应继续做连续训练。

当前最佳配置保持：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_evidence_scope: all
output_evidence_mode: askable
```

当前决策：停止进一步 GPU 训练命令。下一步应转为离线分析 `iter_008` 与 `iter_009` 的差异，尤其是为什么第二次更新使 dev/test 的 learning_preference、learning_goal 重复增加。

### 23. 当前状态汇总：停止 GPU 训练，保留 iter_008

当前最佳配置：

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v3
reward_evidence_scope: all
profile_granularity: field
output_evidence_mode: askable
```

当前最佳指标：

```text
iter_008 dev:  binary=0.8840 reward_sum=4.2920 coverage=0.5175 output=0.4900 repeated=50 no_evidence=2 repeat_only=27 late_repeat_only=20 late_no_evidence=2
iter_008 test: binary=0.9040 reward_sum=4.4180 coverage=0.5271 output=0.5000 repeated=52 no_evidence=1 repeat_only=23 late_repeat_only=16 late_no_evidence=1
```

当前决策：

```text
采用 iter_008。
拒绝 iter_009。
不继续发起 GPU 训练命令。
docs/gpu_commands_current.md 当前应保持：No GPU action is currently required.
```

原因：`covered-evidence-v3` 证明 output preference 的失败主要来自状态/schema 不可见，而不是强化学习原则上无法学。第一次保守更新有效；第二次更新即使学习率降到 `5e-9` 仍然使 dev/test 主指标下降，并提高 repeat_only / late_repeat_only。因此下一步应做离线差异分析，而不是继续加训练轮数。

建议下一步离线分析：比较 `data/eval_rollouts_contrastive_v4_v3state_update_dev/iter_008.jsonl`、`data/test_rollouts_contrastive_v4_v3state_update/iter_008.jsonl` 与 `data/eval_rollouts_contrastive_v4_v3state_update2_dev/iter_009.jsonl`、`data/test_rollouts_contrastive_v4_v3state_update2/iter_009.jsonl`，重点检查 `学习偏好`、`学习目标` 等 broad slot 的重复提问如何从 mixed repeat 转为 repeat_only。

## 24. iter_008 vs iter_009 回归分析

详细分析见：`docs/training/archive/iter008_iter009_regression_analysis.md`。

新增 CPU 分析脚本：

```text
scripts/compare_rollout_regressions.py
tests/test_compare_rollout_regressions.py
```

对齐同一 `id + turn` 后，`iter_009` 相对 `iter_008` 的回归集中在第 4-5 轮：

```text
dev worsened_pos_to_neg=24, improved_neg_to_pos=17
dev worsened_by_turn={2: 1, 3: 5, 4: 6, 5: 12}
dev worsened labels: 学习偏好=12, 学习目标=9, 学习限制=3

test worsened_pos_to_neg=21, improved_neg_to_pos=16
test worsened_by_turn={3: 3, 4: 8, 5: 10}
test worsened labels: 学习偏好=12, 学习目标=6, 学习限制=2
```

第二次更新的训练 rows 审计显示：

```text
rows=2000
reward_counts: 1.0=1801, -0.2=179, -0.5=20
mixed positive repeated labels:
  学习偏好=71
  学习目标=69
  可投入时间=25
  学习限制=24
```

根因判断：`iter_009` 不是 `covered-evidence-v3` 失效，而是训练目标过粗。`mixed_new_repeated` rows 仍拿 `reward_score=1.0`，在 `advantage_mode=raw` 下会被当强正例强化；其中大量问题虽然命中新 output/profile evidence，但同时重复 `学习偏好`、`学习目标` 等 broad profile slots。第二次更新因此把输出偏好提问训练得更含混，重新滑回 profile 细化追问。

当前决策保持：

```text
采用 iter_008。
拒绝 iter_009。
不发起新的 GPU 训练命令。
```

下一步只做 CPU 侧候选训练 row 过滤/重加权分析：优先移除或降权重复槽位包含 `学习偏好` / `学习目标` 的 mixed positive rows，再检查剩余 rows 是否仍保留足够 output-preference 正例。

## 25. iter_008 train row 过滤/重加权候选分析

详细分析见：`docs/training/archive/iter008_train_row_filter_candidate_analysis.md`。

新增 CPU 脚本：

```text
scripts/filter_training_rows.py
tests/test_filter_training_rows.py
data/analysis/iter008_train_row_filter_candidates.json
```

对第二次更新使用的 2000 条 train rows 做候选过滤/重加权分析，风险槽位固定为 `学习偏好` 和 `学习目标`。结果：

```text
baseline:
  rows=2000
  reward_counts: 1.0=1801, -0.2=179, -0.5=20
  risky_mixed_positive_rows=133
  mixed risky repeated: 学习偏好=71, 学习目标=69

drop_broad_mixed:
  rows=1867
  reward_counts: 1.0=1668, -0.2=179, -0.5=20
  risky_mixed_positive_rows=0
  late_positive_rows=586
  output positives remain substantial: plan_granularity=251, evaluation_preference=205, format_preference=121

clean_only_positive:
  rows=1786
  risky_mixed_positive_rows=0
  late_positive_rows=523

downweight_broad_mixed:
  rows=2000
  reward_counts: 1.0=1668, 0.5=133, -0.2=179, -0.5=20
  risky_mixed_positive_rows=133
```

当前建议：如果下一步要尝试新 GPU 单步更新，优先使用 `drop_broad_mixed` 生成候选训练 rows。它直接移除导致 `iter_009` 回归的风险信号，同时只删除 133/2000 rows，并保留足够 output-preference 正例。`clean_only_positive` 适合作为更严格 ablation；`downweight_broad_mixed` 在 `advantage_mode=raw` 下仍会给风险 rows 正向梯度，因此除非同时改为 centered/custom advantage，否则不作为首选。

当前仍不发起 GPU 命令；先只保留 CPU 侧报告和候选选择。

### 25.1 drop_broad_mixed CPU gate 结果

已生成规范候选训练 rows：

```text
data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl
rows=1867
```

CPU gate 结果写入：

```text
data/analysis/iter008_drop_broad_mixed_rows_summary.json
```

关键 gate 指标：

```text
passed=true
failed_checks=[]
rows=1867
risky_mixed_positive_rows=0
late_positive_rows=586
positive output labels:
  plan_granularity=251
  evaluation_preference=205
  format_preference=121
```

解释：`drop_broad_mixed` 通过 CPU gate，可以进入“准备一次 GPU 单步更新命令”的阶段。但当前尚未修改 `docs/gpu_commands_current.md`，也未启动 GPU 训练。下一步若继续，应只准备 dev-only 的单步保守更新命令；dev 不过线则立即拒绝并保留 `iter_008`。

### 25.2 drop_broad_mixed dev-only GPU command prepared

已准备当前 GPU 命令，但尚未运行 GPU 训练。命令入口：

```text
docs/gpu_commands_current.md
scripts/run_current_gpu_job.sh
```

本轮 GPU 脚本只做一件事：从 `iter_008` 出发，用 `iter_008.drop_broad_mixed.jsonl` 做一次保守更新，然后只评估 dev。不会运行 test。

配置：

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rows: data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
learning_rate: 5e-9
advantage_mode: raw
shuffle_seed: 20260529
dev policy_state_mode: covered-evidence-v3
dev output: data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl
```

Dev 接受线仍以 `iter_008 dev` 为准：

```text
mean_binary_reward_per_turn >= 0.8840
mean_reward_sum >= 4.2920
repeat_only_turns <= 27
late_repeat_only_turns <= 20
no_evidence_turns <= 2
late_no_evidence_turns <= 2
mean_output_evidence_coverage >= 0.4900
```

下一步：用户在 GPU 机器运行 `bash scripts/run_current_gpu_job.sh` 后，先回收 dev summarize/audit 结果。dev 不过线则拒绝该 checkpoint，保留 `iter_008`；dev 过线才准备 test 命令。

### 25.3 drop_broad_mixed GPU run interruption and resume command

用户已运行 `bash scripts/run_current_gpu_job.sh`。训练阶段完成，checkpoint 已保存：

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
```

但 dev rollout 阶段中断，原因是 GPU 脚本传入了 `generate_rollout_batch.py` 不支持的参数：

```text
--output-evidence-mode askable
```

根因：`generate_rollout_batch.py` 不接收 `--output-evidence-mode`；askable evidence 已经由输入文件 `data/ppo_dev.stratified.askable.jsonl` 决定，不应在 rollout 命令中再次传入该参数。

已修复：

```text
scripts/run_current_gpu_job.sh
docs/gpu_commands_current.md
tests/test_gpu_current_job_script.py
```

当前 GPU 命令改为只恢复 dev evaluation，不重复训练：

```text
bash scripts/run_current_gpu_job.sh
```

当前仍不运行 test。dev rollout 生成后再按 section 25.2 的接受线判断是否准备 test 命令。



### 25.4 drop_broad_mixed dev result: rejected

用户完成修复后的 dev-only GPU evaluation。候选 checkpoint：

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
```

Dev rollout：

```text
data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_dev/iter_009.jsonl
```

`summarize_rollouts.py` 关键结果：

```text
mean_binary_reward_per_turn=0.8800
mean_reward_sum=4.2620
mean_coverage=0.5396
mean_output_evidence_coverage=0.5350
repeat_only_turns=27
late_repeat_only_turns=18
no_evidence_turns=3
late_no_evidence_turns=3
repeated_turns=48
mixed_new_repeated_turns=21
```

相对 `iter_008 dev` 接受线：

```text
mean_binary_reward_per_turn: 0.8800 < 0.8840  FAIL
mean_reward_sum: 4.2620 < 4.2920            FAIL
repeat_only_turns: 27 <= 27                 PASS
late_repeat_only_turns: 18 <= 20            PASS
no_evidence_turns: 3 > 2                    FAIL
late_no_evidence_turns: 3 > 2               FAIL
mean_output_evidence_coverage: 0.5350 >= 0.4900 PASS
```

`compare_rollout_regressions.py` 对比 `iter_008 dev`：

```text
worsened_pos_to_neg=25
improved_neg_to_pos=24
same_negative=5
worsened_by_turn={2: 4, 3: 3, 4: 9, 5: 9}
improved_by_turn={2: 2, 3: 3, 4: 4, 5: 15}
worsened_repeated_labels: 学习偏好=15, 学习限制=6, 学习目标=4, no_evidence=3
```

结论：`drop_broad_mixed` 过滤确实没有扩大 repeat-only，且 output coverage 更高；但主 reward、binary reward、no-evidence 和 late no-evidence 没有过 dev gate。该 checkpoint 拒绝，不进入 test。当前最佳 checkpoint 仍是：

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
```

当前 GPU 命令已恢复为空闲状态：

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```


### 26. Selected next improvement path: shaped-v2 + centered gate

Based on `docs/training/improve_method.md` and the failed `drop_broad_mixed` update, the next branch should not rely on hard row deletion alone. The selected CPU-side method is:

```text
1.2 fine-grained reward: implement shaped-v2
1.1 centered advantage: use centered advantage for the next update, even though it was not in the user's shortlist
2.1 per-turn quality: keep as analysis/filtering support, not as the sole intervention
2.3 / 5.1 on-policy serial rollout: every accepted update must collect fresh rollout rows from the latest checkpoint
4.2 multi-dev gate: important adoption decisions use repeated dev runs and averaged metrics
4.3 deterministic oracle: keep oracle temperature at 0.0 and make it explicit in commands
5.2 demonstration SFT: deferred until reward/gate behavior is stable
```

Implemented CPU tooling:

```text
scripts/relabel_rollout_rewards.py
scripts/evaluate_rollout_gate.py
scripts/generate_rollout_batch.py --seed
reward_mode=shaped-v2
```

`shaped-v2` keeps clean new evidence at `1.0`, downweights mixed new+repeated evidence, applies stronger repeated-slot penalties for broad profile slots such as `learning_goal` / `learning_preference`, and keeps no-evidence at `-0.5`. This directly addresses the previous failure where mixed positive rows gave full positive gradient to repeated broad-slot behavior.

Next GPU branch, when prepared later, should start from:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training reward: shaped-v2 relabeled current-policy train rollout rows
advantage_mode: centered
policy_state_mode: covered-evidence-v3
oracle_temperature: 0.0
first evaluation: dev repeated runs only
```

Current state: no GPU command is required yet. The CPU artifacts and tests must pass before writing a new GPU command.


### 26.1 shaped-v2 CPU artifact and verification

Generated CPU-side relabeled artifacts from the existing `iter_008` current-policy train rollout:

```text
input rollout: data/train_rollouts_contrastive_v4_v3state_update_400/iter_008.jsonl
env: data/ppo_train.stratified.askable.jsonl
relabeled rollout: data/analysis/iter008_train_shaped_v2_rollouts.jsonl
formatted rows: data/analysis/iter008_train_shaped_v2_rows.jsonl
```

Relabeled rollout summary:

```text
records=400
total_turns=2000
mean_reward_sum=4.0364
mean_reward_per_turn=0.8073
mean_binary_reward_sum=4.5025
mean_binary_reward_per_turn=0.9005
mean_coverage=0.5314
mean_profile_evidence_coverage=0.5622
mean_output_evidence_coverage=0.4850
clean_new_turns=1587
mixed_new_repeated_turns=214
repeat_only_turns=179
no_evidence_turns=20
late_turn_positive_turns=657
late_turn_negative_turns=143
```

Training row reward distribution after `shaped-v2` relabeling:

```text
rows=2000
reward_counts:
  1.0=1587
  0.8=78
  0.6=121
  0.5=3
  0.3=5
  0.1=7
  -0.2=20
  -0.5=134
  -0.7=29
  -0.8=1
  -0.9=15
```

Interpretation: clean-new rows remain full positive examples, while mixed rows no longer receive full reward. Broad-slot mixed/repeat behavior is downweighted or made negative, so the next update should use `advantage_mode=centered`; raw advantage would still treat all positive mixed rewards as positive-gradient rows.

Smoke-tested new gate tool against `iter_008` dev as both baseline and candidate:

```text
scripts/evaluate_rollout_gate.py --baseline data/eval_rollouts_contrastive_v4_v3state_update_dev/iter_008.jsonl --candidate data/eval_rollouts_contrastive_v4_v3state_update_dev/iter_008.jsonl
passed=true
failed_checks=[]
```

Verification:

```text
python3 -m unittest discover -s tests -p 'test_reward_model.py' -v: OK
python3 -m unittest discover -s tests -p 'test_relabel_rollout_rewards.py' -v: OK
python3 -m unittest discover -s tests -p 'test_evaluate_rollout_gate.py' -v: OK
python3 -m unittest discover -s tests -p 'test_generate_rollout_batch.py' -v: OK
python3 -m unittest discover -s tests -p 'test_gpu_current_job_script.py' -v: OK
bash -n scripts/run_current_gpu_job.sh: OK
python3 -m unittest discover -s tests -v: 131 tests OK
```

Current GPU state remains idle. Do not run GPU training until a command is explicitly prepared from these CPU artifacts.

### 26.2 shaped-v2 centered dev-only GPU command prepared

Prepared one conservative GPU round from the current rollback checkpoint. This command has not been run yet.

Configuration:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rows: data/analysis/iter008_train_shaped_v2_rows.jsonl
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_shaped_v2_centered_update/iter_009
learning_rate: 5e-9
advantage_mode: centered
shuffle_seed: 20260529
policy_state_mode for eval: covered-evidence-v3
reward_mode for eval: shaped
oracle_temperature: 0.0
```

Evaluation plan:

```text
Run dev only on data/ppo_dev.stratified.askable.jsonl with seeds 20260529, 20260530, and 20260531.
Average the three candidate dev summaries with scripts/evaluate_rollout_gate.py against iter_008 dev.
Do not run test unless the multi-dev gate is reviewed and accepted.
```

Current GPU command file:

```text
docs/gpu_commands_current.md
command: bash scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
```

GPU keep-alive boundary: the script kills `keep_gpu.py` at start, redirects all run output to `logs/gpu_current_run.log` with overwrite semantics, and restarts four keep-alive processes for `CUDA_VISIBLE_DEVICES=0,1,2,3` on exit via trap cleanup.

Acceptance direction remains conservative: candidate dev averages must not reduce binary reward or output coverage, and must not increase repeat-only, late-repeat-only, no-evidence, or late-no-evidence relative to `iter_008 dev`.

### 26.3 shaped-v2 centered dev-only result: rejected

The prepared GPU round completed training and three seeded dev evaluations. The wrapper wrote the full run output to:

```text
logs/gpu_current_run.log
```

Candidate checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_shaped_v2_centered_update/iter_009
```

Gate report:

```text
data/analysis/shaped_v2_centered_dev_gate_report.json
```

Three-run averaged dev gate result against `iter_008 dev`:

```text
passed=false
failed_checks:
  mean_binary_reward_per_turn
  repeat_only_turns
  late_repeat_only_turns

candidate mean_binary_reward_per_turn=0.8813 vs baseline=0.8840
candidate mean_reward_sum=4.2820 vs baseline=4.2920
candidate mean_coverage=0.5328 vs baseline=0.5175
candidate mean_output_evidence_coverage=0.5283 vs baseline=0.4900
candidate repeat_only_turns=28.67 vs baseline=27
candidate late_repeat_only_turns=20.33 vs baseline=20
candidate no_evidence_turns=1.0 vs baseline=2
candidate late_no_evidence_turns=0.67 vs baseline=2
```

Decision: reject this candidate and do not run test. It improves total coverage, output-preference coverage, and no-evidence behavior, but it misses the conservative gate on binary reward and pure-repeat metrics. Current best checkpoint remains:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
```

Current GPU state:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```

### 26.4 iter_008 same-seed baseline dev command prepared

Prepared a no-training GPU command to make the `shaped-v2 + centered` decision fairer. The previous rejection compared three candidate seeds against a single baseline rollout. This round evaluates the current best `iter_008` checkpoint with the same three seeds, then reruns the multi-dev gate with three baseline runs versus three candidate runs.

Configuration:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
input: data/ppo_dev.stratified.askable.jsonl
policy_state_mode: covered-evidence-v3
reward_mode: shaped
reward_evidence_scope: all
oracle_temperature: 0.0
seeds: 20260529, 20260530, 20260531
```

Expected baseline rollout outputs:

```text
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260529/iter_008.jsonl
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260530/iter_008.jsonl
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260531/iter_008.jsonl
```

Gate report:

```text
data/analysis/shaped_v2_centered_vs_iter008_multiseed_gate_report.json
```

Current GPU command file:

```text
docs/gpu_commands_current.md
command: bash scripts/run_current_gpu_job.sh
log: logs/gpu_current_run.log
```

Decision rule: if the candidate still fails against the same-seed baseline average, keep it rejected and do CPU failure analysis. If it passes, prepare a test-only command; do not start further training yet.

### 26.5 shaped-v2 centered same-seed dev gate: rejected

The no-training same-seed baseline run completed. The wrapper wrote all output to:

```text
logs/gpu_current_run.log
```

Baseline rollouts:

```text
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260529/iter_008.jsonl
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260530/iter_008.jsonl
data/eval_rollouts_contrastive_v4_v3state_iter008_dev_seed20260531/iter_008.jsonl
```

Gate report:

```text
data/analysis/shaped_v2_centered_vs_iter008_multiseed_gate_report.json
```

Three-run averaged same-seed dev gate:

```text
passed=false
failed_checks:
  mean_binary_reward_per_turn
  repeat_only_turns

candidate mean_binary_reward_per_turn=0.8813 vs baseline=0.8920
candidate mean_reward_sum=4.2820 vs baseline=4.3400
candidate mean_coverage=0.5328 vs baseline=0.5292
candidate mean_output_evidence_coverage=0.5283 vs baseline=0.5217
candidate repeat_only_turns=28.67 vs baseline=25.00
candidate late_repeat_only_turns=20.33 vs baseline=20.33
candidate no_evidence_turns=1.00 vs baseline=2.00
candidate late_no_evidence_turns=0.67 vs baseline=1.67
```

Decision: final rejection for `shaped-v2 + centered advantage`. The same-seed comparison confirms that the candidate trades slightly higher coverage and fewer no-evidence turns for lower binary reward and more pure-repeat turns. Do not run test and do not continue training from this candidate. Current best remains:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
```

Next step: CPU failure analysis comparing same-seed baseline/candidate trajectories, especially turns that became repeat-only or lost binary reward.

### 26.6 broad-mixed-zero filtered candidate prepared

After the same-seed rejection, CPU failure analysis was written to:

```text
data/analysis/shaped_v2_centered_failure_analysis.md
data/analysis/shaped_v2_centered_failure_analysis.json
```

Aggregate same-seed regression pattern:

```text
worsened_pos_to_neg=63
improved_neg_to_pos=55
worsened_by_turn={1: 1, 2: 2, 3: 19, 4: 20, 5: 21}
worsened repeated labels: 学习偏好=30, 学习目标=27
```

Interpretation: the failed candidate learned more output/preference-style questions, but many of those questions become broad-slot repeats once `学习偏好` or `学习目标` are already covered. The original shaped-v2 rows still contained 133 risky mixed positive rows, so centered advantage was not enough to remove that pressure.

Generated filtered training-row candidates:

```text
report: data/analysis/iter008_train_filtered_candidate_report.json
rows dir: data/analysis/iter008_train_filtered_candidates/
```

CPU gate results:

```text
baseline: failed risky_mixed_positive_rows_not_zero
clean_only_positive: failed rows_lt_1800, late_positive_rows_lt_550
downweight_mixed: failed late_positive_rows_lt_550
drop_broad_mixed: passed
downweight_broad_mixed: passed
```

Selected next candidate:

```text
strategy: downweight_broad_mixed
training rows: data/analysis/iter008_train_filtered_candidates/downweight_broad_mixed.jsonl
rows=2000
clean positives=1587
risky_mixed_positive_rows=0
late_positive_rows=586
positive output labels: plan_granularity=251, evaluation_preference=205, format_preference=121
centered reward_mean=0.7729, adv_pos=1587, adv_neg=413
```

Rationale: this keeps all rows but changes risky broad-slot mixed rows to reward `0.0`, which is below the centered baseline and therefore gives explicit negative pressure against those responses. It isolates the next GPU experiment to the data/advantage pressure rather than changing prompt, rollout, or evaluation configuration.

Prepared dev-only GPU command:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_broad_mixed_zero_update/iter_009
learning_rate: 5e-9
advantage_mode: centered
shuffle_seed: 20260529
eval seeds: 20260529, 20260530, 20260531
gate report: data/analysis/broad_mixed_zero_vs_iter008_multiseed_gate_report.json
```

Do not run test from this command. Test is only considered if the same-seed three-dev gate passes.

### 26.7 broad-mixed-zero dev-only result: rejected

The prepared GPU round completed training and three seeded dev evaluations. The wrapper wrote output to:

```text
logs/gpu_current_run.log
```

Candidate checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_broad_mixed_zero_update/iter_009
```

Gate report:

```text
data/analysis/broad_mixed_zero_vs_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate:

```text
passed=false
failed_checks:
  no_evidence_turns
  late_no_evidence_turns
  mean_output_evidence_coverage

candidate mean_binary_reward_per_turn=0.8920 vs baseline=0.8920
candidate mean_reward_sum=4.3380 vs baseline=4.3400
candidate mean_coverage=0.5304 vs baseline=0.5292
candidate mean_output_evidence_coverage=0.5117 vs baseline=0.5217
candidate repeat_only_turns=24.67 vs baseline=25.00
candidate late_repeat_only_turns=18.33 vs baseline=20.33
candidate no_evidence_turns=2.33 vs baseline=2.00
candidate late_no_evidence_turns=2.00 vs baseline=1.67
```

Decision: reject `broad_mixed_zero` and do not run test. It fixed the previous pure-repeat problem without hurting binary reward, but its negative pressure on risky broad mixed rows appears too strong: output-preference coverage dropped and no-evidence rose.

Failure analysis:

```text
data/analysis/broad_mixed_zero_failure_analysis.md
data/analysis/broad_mixed_zero_failure_analysis.json
```

Next controlled experiment: try `drop_broad_mixed`, keeping the same start checkpoint, LR, centered advantage, prompt mode, oracle temperature, and three-seed dev gate. This removes risky broad mixed positives instead of turning them into explicit negative-advantage rows.

### 26.8 drop-broad-mixed dev-only GPU command prepared

Prepared a new dev-only GPU command. This command has not been run yet.

Configuration:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rows: data/analysis/iter008_train_filtered_candidates/drop_broad_mixed.jsonl
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
learning_rate: 5e-9
advantage_mode: centered
shuffle_seed: 20260529
policy_state_mode for eval: covered-evidence-v3
reward_mode for eval: shaped
oracle_temperature: 0.0
eval seeds: 20260529, 20260530, 20260531
gate report: data/analysis/drop_broad_mixed_vs_iter008_multiseed_gate_report.json
```

Do not run test from this command. Test is only considered if the same-seed three-dev gate passes.

### 26.9 drop-broad-mixed command path correction

Before running the prepared command, the output path was checked and found to already exist:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_update/iter_009
```

Its metadata shows it is an older 2026-05-29 artifact using `advantage_mode=raw` and `data/verl_contrastive_v4_v3state_update_train_400/iter_008.drop_broad_mixed.jsonl`, not the current centered-advantage filtered-row candidate. To avoid accidentally evaluating or overwriting a stale branch, the current GPU command was moved to unique paths:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_centered_update/iter_009
rollouts: data/eval_rollouts_contrastive_v4_v3state_drop_broad_mixed_centered_dev_seed*/iter_009.jsonl
gate: data/analysis/drop_broad_mixed_centered_vs_iter008_multiseed_gate_report.json
```

The training rows and hyperparameters remain the intended current experiment:

```text
training rows: data/analysis/iter008_train_filtered_candidates/drop_broad_mixed.jsonl
advantage_mode: centered
learning_rate: 5e-9
shuffle_seed: 20260529
```

### 26.10 drop-broad-mixed-centered dev-only result: rejected

The corrected-path GPU round completed training and three seeded dev evaluations. The wrapper wrote output to:

```text
logs/gpu_current_run.log
```

Candidate checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_drop_broad_mixed_centered_update/iter_009
```

Gate report:

```text
data/analysis/drop_broad_mixed_centered_vs_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate:

```text
passed=false
failed_checks:
  mean_binary_reward_per_turn
  repeat_only_turns
  late_repeat_only_turns
  no_evidence_turns
  late_no_evidence_turns
  mean_output_evidence_coverage

candidate mean_binary_reward_per_turn=0.8693 vs baseline=0.8920
candidate mean_reward_sum=4.1980 vs baseline=4.3400
candidate mean_coverage=0.5093 vs baseline=0.5292
candidate mean_output_evidence_coverage=0.4767 vs baseline=0.5217
candidate repeat_only_turns=29.67 vs baseline=25.00
candidate late_repeat_only_turns=22.67 vs baseline=20.33
candidate no_evidence_turns=3.00 vs baseline=2.00
candidate late_no_evidence_turns=2.33 vs baseline=1.67
```

Decision: reject `drop_broad_mixed_centered` and do not run test. Deleting risky broad mixed positives is worse than setting them to zero and worse than the current `iter_008` baseline. It removes useful output-preference learning pressure while not solving broad-slot repetition.

Failure analysis:

```text
data/analysis/drop_broad_mixed_centered_failure_analysis.md
data/analysis/drop_broad_mixed_centered_failure_analysis.json
```

Branch decision: stop the filtered-row GPU branch for now. The current best checkpoint remains:

```text
checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
```

Next step should be CPU-side design/analysis before any new GPU command. The likely next direction is not another filtered-row update; it should address broad-slot/output-preference disambiguation in state/prompt or define a milder row-weighting candidate with a stronger CPU gate before GPU training.

### 26.11 covered-evidence-v4 prompt-only dev command prepared

After rejecting the filtered-row branch, the next experiment moves back to state/prompt visibility rather than another training update. This follows the earlier improvement direction to make output-preference state explicit and reduce broad-slot confusion.

Implemented `policy_state_mode=covered-evidence-v4`:

```text
- keeps covered-evidence-v3 behavior;
- separately lists covered learner profile slots;
- separately lists covered output-preference slots;
- still lists uncovered output-preference slots;
- adds a guard: if 学习目标 or 学习偏好 is covered, do not rephrase it as learning method, material form, interest direction, or target-level questions;
- tells the policy to ask output-preference questions directly around output format, plan granularity, evaluation standard, or deliverable/check criteria.
```

Prepared GPU command:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4
input: data/ppo_dev.stratified.askable.jsonl
seeds: 20260529, 20260530, 20260531
gate baseline: existing iter_008 + covered-evidence-v3 same-seed dev rollouts
gate report: data/analysis/covered_evidence_v4_vs_v3_iter008_multiseed_gate_report.json
```

No training and no test in this command. Test is only considered if the same-seed three-dev gate is reviewed and accepted.



### 26.12 covered-evidence-v4 prompt-only dev result: mixed, not adopted yet

The prompt-only `covered-evidence-v4` dev run completed on the current best `iter_008` checkpoint. This run did not train a new checkpoint.

Gate report:

```text
data/analysis/covered_evidence_v4_vs_v3_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate against existing `iter_008 + covered-evidence-v3` baseline:

```text
passed=false
failed_checks:
  no_evidence_turns

candidate mean_binary_reward_per_turn=0.9000 vs baseline=0.8920
candidate mean_reward_sum=4.3800 vs baseline=4.3400
candidate mean_coverage=0.5582 vs baseline=0.5292
candidate mean_output_evidence_coverage=0.6617 vs baseline=0.5217
candidate repeat_only_turns=21.67 vs baseline=25.00
candidate late_repeat_only_turns=15.00 vs baseline=20.33
candidate no_evidence_turns=3.33 vs baseline=2.00
candidate late_no_evidence_turns=1.67 vs baseline=1.67
```

Interpretation: v4 is promising but not adopted directly. It substantially improved output-preference coverage and late-repeat behavior, but it increased no-evidence turns enough to fail the gate. Sampled failures show that the model interpreted output-preference labels too broadly, asking about learning-material medium, platform/tool choice, paper/electronic materials, social publishing, target audience, or hosting platform. Those questions are often reasonable in ordinary conversation but are not represented by the current reward evidence slots.

Decision: do not run test for v4 and do not train from v4 rollouts yet.

### 26.13 covered-evidence-v4b prompt-only dev command prepared

Prepared a narrower prompt-only follow-up, `policy_state_mode=covered-evidence-v4b`, to keep the v4 gains while addressing the no-evidence failure pattern.

Difference from v4:

```text
- keeps covered learner slots, covered output-preference slots, and uncovered output-preference slots;
- keeps the broad-slot repetition guard for 学习目标 and 学习偏好;
- clarifies that 输出形式 means final plan presentation such as table/checklist/staged structure;
- explicitly says 输出形式 is not learning-material medium, platform, paper/electronic material, or publishing channel;
- clarifies that 交付物形式/验收标准 means what final result should be delivered and how completion is checked;
- explicitly avoids social-media publishing, target audience, code hosting platform, and paper/electronic material preference questions.
```

Prepared GPU command:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4b
input: data/ppo_dev.stratified.askable.jsonl
seeds: 20260529, 20260530, 20260531
gate baseline: existing iter_008 + covered-evidence-v3 same-seed dev rollouts
gate report: data/analysis/covered_evidence_v4b_vs_v3_iter008_multiseed_gate_report.json
```

No training and no test in this command. Test is only considered if the same-seed three-dev gate is reviewed and accepted.


### 26.14 covered-evidence-v4b prompt-only dev result: passed

The prompt-only `covered-evidence-v4b` dev run completed on the current best `iter_008` checkpoint. This run did not train a new checkpoint.

Gate report:

```text
data/analysis/covered_evidence_v4b_vs_v3_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate against existing `iter_008 + covered-evidence-v3` baseline:

```text
passed=true
failed_checks: []

candidate mean_binary_reward_per_turn=0.9373 vs baseline=0.8920
candidate mean_reward_sum=4.6200 vs baseline=4.3400
candidate mean_coverage=0.5684 vs baseline=0.5292
candidate mean_output_evidence_coverage=0.7900 vs baseline=0.5217
candidate repeat_only_turns=15.00 vs baseline=25.00
candidate late_repeat_only_turns=11.00 vs baseline=20.33
candidate no_evidence_turns=0.67 vs baseline=2.00
candidate late_no_evidence_turns=0.00 vs baseline=1.67
```

Interpretation: v4b fixed the v4 no-evidence regression while retaining and strengthening the output-preference coverage and late-repeat gains. It also reduced repeated evidence mentions and total repeated turns. Profile evidence coverage dropped relative to v3, so test validation should check whether the output-coverage gain is not masking a harmful profile coverage tradeoff.

Decision: proceed to test split validation before adopting v4b or using it for new training rollouts.

### 26.15 covered-evidence-v4b prompt-only test command prepared

Prepared a no-training test command. It generates both a fresh `covered-evidence-v3` baseline and a `covered-evidence-v4b` candidate on the stratified askable test split using the same three seeds. This avoids comparing a new candidate against a stale or single-seed baseline.

Prepared GPU command:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
input: data/ppo_test.stratified.askable.jsonl
baseline policy_state_mode: covered-evidence-v3
candidate policy_state_mode: covered-evidence-v4b
seeds: 20260529, 20260530, 20260531
gate report: data/analysis/covered_evidence_v4b_vs_v3_iter008_test_multiseed_gate_report.json
```

No training in this command. It may take longer than the dev prompt-only run because it generates six rollout files: three v3 baseline runs and three v4b candidate runs.


### 26.16 covered-evidence-v4b prompt-only test result: passed, adopt for next collection

The no-training test split validation completed successfully. It generated both fresh `covered-evidence-v3` baseline rollouts and `covered-evidence-v4b` candidate rollouts on the stratified askable test split using the same three seeds.

Gate report:

```text
data/analysis/covered_evidence_v4b_vs_v3_iter008_test_multiseed_gate_report.json
```

Same-seed three-run test gate:

```text
passed=true
failed_checks: []

candidate mean_binary_reward_per_turn=0.9547 vs baseline=0.8827
candidate mean_reward_sum=4.7220 vs baseline=4.2660
candidate mean_coverage=0.5862 vs baseline=0.5205
candidate mean_output_evidence_coverage=0.8083 vs baseline=0.5317
candidate repeat_only_turns=10.33 vs baseline=24.33
candidate late_repeat_only_turns=6.67 vs baseline=18.00
candidate no_evidence_turns=1.00 vs baseline=5.00
candidate late_no_evidence_turns=0.67 vs baseline=3.67
```

Interpretation: v4b generalizes to test and improves every gate dimension. It sharply reduces repeat-only, late-repeat, no-evidence, and late-no-evidence failures while increasing binary reward, shaped reward, total evidence coverage, and output-preference coverage. Profile coverage is still lower than v3, but the total evidence coverage and failure reductions are strong enough to adopt v4b for the next training-data collection round.

Decision: adopt `covered-evidence-v4b` as the current prompt/state mode for rollout collection. The checkpoint remains `checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008`; this is not a new trained checkpoint.

### 26.17 covered-evidence-v4b train 400 rollout command prepared

Prepared a no-training train rollout quality command. It generates 400 train split trajectories from `iter_008` using `covered-evidence-v4b`, then runs summary and audit commands.

Prepared GPU command:

```text
checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
input: data/ppo_train.stratified.askable.jsonl
policy_state_mode: covered-evidence-v4b
reward_mode: shaped
reward_evidence_scope: all
seed: 20260601
limit: 400
output: data/train_rollouts_contrastive_v4_v4bstate_iter008_400/iter_008.jsonl
```

No training in this command. If train rollout quality is acceptable, the next step is to format these rollouts into per-turn PPO rows and prepare one conservative update. Do not skip the train quality review.


### 26.18 covered-evidence-v4b train 400 rollout quality result

The no-training train rollout quality run completed successfully. The wrapper wrote output to:

```text
logs/gpu_current_run.log
```

Train rollout output:

```text
data/train_rollouts_contrastive_v4_v4bstate_iter008_400/iter_008.jsonl
```

Summary:

```text
records=400
mean_binary_reward_per_turn=0.9405
mean_reward_sum=4.6340
mean_coverage=0.5751
mean_profile_evidence_coverage=0.4309
mean_output_evidence_coverage=0.7963
repeat_only_turns=107
late_repeat_only_turns=89
no_evidence_turns=12
late_no_evidence_turns=9
clean_new_turns=1686
mixed_new_repeated_turns=195
```

Compared with the previous `iter_008 + covered-evidence-v3` 400-train rollout, v4b improves binary reward, reward sum, total coverage, output-preference coverage, repeat-only, late-repeat-only, no-evidence, and late-no-evidence. The main tradeoff is lower profile coverage (`0.4309` vs `0.5622`), confirming that v4b shifts collection pressure toward output preferences.

Decision: accept the train rollout quality for one conservative update, but keep the next step dev-only. Do not run test until the updated checkpoint passes a same-seed three-run dev gate against the prompt-only `iter_008 + covered-evidence-v4b` baseline.

### 26.19 v4b centered update dev-only GPU command prepared

Prepared one conservative GPU round. This command has not been run yet.

Configuration:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rollout: data/train_rollouts_contrastive_v4_v4bstate_iter008_400/iter_008.jsonl
training rows: data/verl_contrastive_v4_v4bstate_train_400/iter_008.jsonl
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v4bstate_centered_update/iter_009
learning_rate: 5e-9
advantage_mode: centered
shuffle_seed: 20260601
policy_state_mode for eval: covered-evidence-v4b
reward_mode for eval: shaped
oracle_temperature: 0.0
eval seeds: 20260529, 20260530, 20260531
gate report: data/analysis/v4b_centered_update_vs_v4b_iter008_multiseed_gate_report.json
```

Do not run test from this command. Test is only considered if the same-seed three-dev gate passes and the profile/output tradeoff remains acceptable.


### 26.20 v4b centered update dev-only result: rejected

The prepared GPU round completed training and three seeded dev evaluations. The wrapper wrote output to:

```text
logs/gpu_current_run.log
```

Candidate checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v4bstate_centered_update/iter_009
```

Training metadata:

```text
input: data/verl_contrastive_v4_v4bstate_train_400/iter_008.jsonl
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
rows: 2000
shuffle_seed: 20260601
learning_rate: 5e-9
advantage_mode: centered
```

Gate report:

```text
data/analysis/v4b_centered_update_vs_v4b_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate against prompt-only `iter_008 + covered-evidence-v4b`:

```text
passed=false
failed_checks: mean_binary_reward_per_turn, repeat_only_turns, late_repeat_only_turns

candidate binary=0.9347 vs baseline=0.9373
candidate reward_sum=4.6060 vs baseline=4.6200
candidate coverage=0.5739 vs baseline=0.5684
candidate profile_coverage=0.4281 vs baseline=0.4244
candidate output_coverage=0.7967 vs baseline=0.7900
candidate repeat_only=16.00 vs baseline=15.00
candidate late_repeat_only=12.67 vs baseline=11.00
candidate no_evidence=0.33 vs baseline=0.67
candidate late_no_evidence=0.00 vs baseline=0.00
```

Decision: reject `checkpoints/pig_qwen7b_contrastive_v4_v4bstate_centered_update/iter_009` and do not run test. The update slightly improves total/profile/output coverage and no-evidence, but it lowers binary reward/reward sum and increases pure repeat, especially late repeat. The current best remains prompt-only `iter_008 + covered-evidence-v4b`; do not continue GPU training from this iter_009.

Current GPU state:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```

Next step should be CPU-side failure analysis of v4b prompt-only baseline vs v4b centered-update candidate, focusing on turns that became repeat-only and whether the centered update is over-amplifying output-preference phrasing into repeated broad slots.


### 26.21 v4b centered-update failure analysis and clean-only candidate prepared

CPU failure analysis was written to:

```text
data/analysis/v4b_centered_update_failure_analysis.md
data/analysis/v4b_centered_update_failure_analysis.json
```

Aggregate same-seed regression pattern:

```text
worsened_pos_to_neg=39
improved_neg_to_pos=37
worsened_by_turn={5: 21, 4: 10, 3: 5, 2: 3}
worsened repeated labels: 学习偏好=16, 学习目标=14, evaluation_preference=10, plan_granularity=5
```

Training-row audit for the rejected v4b centered update:

```text
rows=2000
reward_counts: 1.0=1881, -0.2=107, -0.5=12
mixed positive repeated labels: 学习目标=78, 学习偏好=44, 学习限制=24
```

Interpretation: the update failed for the same broad reason as earlier rejected second updates. The prompt-only v4b state is strong, but the training rows still contain many mixed positive examples that get full positive pressure while repeating broad slots.

CPU-filtered v4b candidate report:

```text
report: data/analysis/v4b_train_filtered_candidate_report.json
rows dir: data/analysis/v4b_train_filtered_candidates/
```

Relevant candidates:

```text
drop_broad_mixed: rows=1881, risky_mixed_positive_rows=0, late_positive_rows=636, gate passed
clean_only_positive: rows=1805, risky_mixed_positive_rows=0, late_positive_rows=580, gate passed
```

Selected next candidate: `clean_only_positive + centered`. It removes all mixed positive rows, not only broad-slot mixed rows, because the failed v4b update also regressed on some output-preference repeated labels. This is stricter than `drop_broad_mixed` but still keeps enough rows and late positives under the CPU gate.

Prepared dev-only GPU command:

```text
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
training rows: data/analysis/v4b_train_filtered_candidates/clean_only_positive.jsonl
output checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v4bstate_clean_only_centered_update/iter_009
learning_rate: 5e-9
advantage_mode: centered
shuffle_seed: 20260601
rows: 1805
eval seeds: 20260529, 20260530, 20260531
gate report: data/analysis/v4b_clean_only_centered_vs_v4b_iter008_multiseed_gate_report.json
```

Do not run test from this command. Test is only considered if the same-seed three-dev gate passes.


### 26.22 v4b clean-only centered dev-only result: borderline rejected

The prepared GPU round completed training and three seeded dev evaluations. The wrapper wrote output to:

```text
logs/gpu_current_run.log
```

Candidate checkpoint:

```text
checkpoints/pig_qwen7b_contrastive_v4_v4bstate_clean_only_centered_update/iter_009
```

Training metadata:

```text
input: data/analysis/v4b_train_filtered_candidates/clean_only_positive.jsonl
start checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
rows: 1805
shuffle_seed: 20260601
learning_rate: 5e-9
advantage_mode: centered
```

Gate report:

```text
data/analysis/v4b_clean_only_centered_vs_v4b_iter008_multiseed_gate_report.json
```

Same-seed three-run dev gate against prompt-only `iter_008 + covered-evidence-v4b`:

```text
passed=false
failed_checks: late_no_evidence_turns

candidate binary=0.9373 vs baseline=0.9373
candidate reward_sum=4.6200 vs baseline=4.6200
candidate coverage=0.5747 vs baseline=0.5684
candidate profile_coverage=0.4332 vs baseline=0.4244
candidate output_coverage=0.7900 vs baseline=0.7900
candidate repeat_only=15.00 vs baseline=15.00
candidate late_repeat_only=11.00 vs baseline=11.00
candidate no_evidence=0.67 vs baseline=0.67
candidate late_no_evidence=0.33 vs baseline=0.00
```

Interpretation: this is a borderline rejection. The candidate ties the prompt-only baseline on binary reward, reward sum, output coverage, repeat-only, late-repeat-only, and total no-evidence, while improving total/profile coverage. It fails only because one late no-evidence turn appears across three dev seeds. The offending turn is `edu_000213` turn 5, asking whether writing practice includes reading model essays and imitation writing; the answer is plausible but outside the current evidence schema.

Decision: reject for now under the predeclared conservative gate and do not run test. The current best remains prompt-only `iter_008 + covered-evidence-v4b`. Do not continue GPU training from this iter_009 unless the acceptance rule is explicitly relaxed or a schema-aware CPU analysis justifies a new gate.

Current GPU state:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```

Next step should be CPU-side decision analysis: either keep v4b prompt-only as the current stopping point, or define an explicit borderline policy for single late-no-evidence regressions before preparing any test command.


### 27. Planned next-stage benchmark: final-answer chain

The current experiments only evaluate the proactive question-asking phase. A full paper-style benchmark should also evaluate whether clarification improves the final educational answer. This is now recorded as planned work, not an active GPU action.

Planned chain:

```text
visible o+i
-> clarification dialogue from selected policy/prompt
-> final-answer generator conditions on visible context plus collected dialogue
-> final educational answer
-> checklist evaluation against hidden output_requirements
```

Implementation notes:

```text
- Add final-answer generation over rollout/dialogue artifacts.
- Reuse or update scripts/evaluate_outputs.py for deterministic output_requirements coverage.
- Compare no-clarification final answers against proactive-clarification final answers.
- Keep final-answer evaluation separate from PPO/RFT updates until the question-asking loop is stable.
```

Current status: planned / not implemented. GPU state remains idle.


### 27.1 Final-answer generation plumbing implemented

Implemented the first CPU-side final-answer chain component:

```text
scripts/generate_final_answers.py
tests/test_generate_final_answers.py
```

Capabilities:

```text
- build final-answer prompts from visible o+i and optional rollout dialogue history;
- avoid exposing hidden profile/output_spec or output_requirements in the generation prompt;
- generate no-clarification baseline answers when no rollout file is provided;
- generate proactive-clarification answers when a rollout JSONL is provided;
- support --generator mock for CPU smoke tests and --generator qwen for local checkpoint generation;
- output answer JSONL compatible with scripts/evaluate_outputs.py.
```

Evaluation remains deterministic through `scripts/evaluate_outputs.py`, using an environment built with `output_evidence_mode=requirements`. This is separate from askable output preferences used for question-asking reward.

Current status: implemented plumbing and tests. The corrected GPU final-answer smoke has been run; no GPU action is currently required.




### 27.2 Final-answer smoke attempt invalidated by ID mismatch

The first GPU final-answer smoke run completed successfully at the shell level, but the comparison is invalid. The no-clarification and with-clarification summaries were identical:

```text
mean_coverage: 0.0200 vs 0.0200  unchanged
mean_covered_count: 0.1000 vs 0.1000  unchanged
count: 10 vs 10
```

Root cause: the smoke environment was prepared from `data/tasks.jsonl` dev IDs, while the v4b rollout artifact uses stratified dev IDs. The with-clarification generation therefore did not find matching rollout records and silently fell back to no-clarification behavior.

Fix applied:

```text
- scripts/run_current_gpu_job.sh now builds the smoke environment from data/tasks.stratified.jsonl.
- scripts/generate_final_answers.py supports --require-rollouts.
- the with-clarification branch uses --require-rollouts so future ID mismatches fail fast.
- tests cover the corrected GPU job script and required-rollout behavior.
```

Decision: do not interpret the first smoke metrics. Re-run the corrected GPU smoke before drawing conclusions about final-answer improvement.


### 27.3 Corrected final-answer smoke: valid generation, invalid evaluator signal

The corrected GPU smoke used aligned stratified dev IDs and completed successfully. The with-clarification answer file confirms all 10 records used matched rollout dialogue history:

```text
used_clarification=True: 10 / 10
clarification_turns: 5 for every record
ids: edu_000007, edu_000010, edu_000022, edu_000023, edu_000026, edu_000029, edu_000040, edu_000046, edu_000049, edu_000064
```

Metric table, candidate is `with_v4b_clarification`, baseline is `no_clarification`:

```text
mean_coverage: 0.0000 vs 0.0000  unchanged
mean_covered_count: 0.0000 vs 0.0000  unchanged
count: 10 vs 10  unchanged
```

Interpretation: accept the corrected smoke as a pipeline execution check, but reject the metrics as a useful final-answer quality signal. The generated answers are non-empty and visibly structured, but the current deterministic evaluator only counts exact requirement-text containment after minimal prefix normalization. It therefore misses semantically related wording such as daily task tables or self-test sections unless the hidden checklist phrase appears almost verbatim.

Decision: no further GPU action for this branch right now. Next step is CPU-side evaluator design before any larger final-answer benchmark run. Candidate evaluator options: a deterministic keyword/fuzzy checklist matcher for cheap smoke tests, and a local Qwen judge or rubric evaluator for paper-style reporting.


### 27.4 Deterministic checklist evaluator expanded

Updated `scripts/evaluate_outputs.py` so final-answer smoke evaluation no longer depends only on exact checklist phrase repetition. The evaluator now keeps exact/normalized substring matching as the first pass, then applies a deterministic Chinese keyword/paraphrase matcher over common checklist concepts such as daily arrangements, scenario dialogues, grammar quick-reference cards, self-tests, culture tips, and progress checkpoints.

TDD check added:

```text
tests/test_pipeline.py::test_evaluate_answer_record_matches_keyword_paraphrases
```

Re-evaluated the corrected 10-record GPU smoke outputs on CPU with the updated evaluator. Candidate is `with_v4b_clarification`; baseline is `no_clarification`:

```text
mean_coverage: 0.3167 vs 0.3533  下降
mean_covered_count: 1.7000 vs 1.9000  下降
count: 10 vs 10  unchanged
```

Per-record covered-count deltas:

```text
edu_000007: 4 vs 4  unchanged
edu_000010: 1 vs 0  上升
edu_000022: 2 vs 2  unchanged
edu_000023: 0 vs 2  下降
edu_000026: 2 vs 2  unchanged
edu_000029: 2 vs 2  unchanged
edu_000040: 1 vs 1  unchanged
edu_000046: 1 vs 1  unchanged
edu_000049: 2 vs 3  下降
edu_000064: 2 vs 2  unchanged
```

Interpretation: the final-answer chain now has a usable smoke-test metric, but this tiny sample does not show a positive final-answer effect from v4b clarification. The stricter false-positive guard also changed the direction compared with the first keyword pass, so the deterministic matcher should be treated as a calibration tool rather than a final benchmark metric until sampled human/LLM judgment agreement is checked.

Current GPU state remains idle:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```


### 28. Backup methods before full automatic serial run

Recorded candidate methods that have not been fully tried, or have only been partially approximated:

```text
1. Online PPO / GRPO
   Use policy_k to generate rollouts, update to policy_{k+1}, then immediately regenerate rollouts with policy_{k+1}. This is more principled than the current precomputed PPO-style update, but requires more GPU orchestration around the 7B policy and 72B oracle.

2. Pairwise preference training: DPO / IPO / ORPO
   Construct same-context chosen/rejected pairs: chosen questions cover new evidence without repeating covered broad slots; rejected questions repeat 学习偏好/学习目标 or ask no-evidence resource/platform/generic questions. This targets ranking mistakes more directly than positive-only SFT.

3. Marginal reward relabeling
   Replace full positive pressure for mixed positive rows with reward = new-evidence gain - repeated-evidence penalty - broad-slot repeat penalty - no-evidence penalty. This should reduce reinforcement of questions that both obtain new evidence and repeat broad slots.

4. Episode/turn baseline or value/critic
   Use per-episode baseline, turn-position baseline, reward-to-go, or a value/critic estimate rather than raw row reward. The 5-turn horizon makes late-turn credit assignment especially sensitive.

5. Profile subslot state prompt
   Earlier subslot granularity changed reward/evidence matching but did not fully expose subslot state in the prompt. A future prompt can show, for example, 学习偏好: known video preference, unknown project-vs-exercise preference.

6. Generate-N + rerank / rejection sampling at inference
   Generate multiple candidate questions and select the one that is non-repeated, targets an uncovered slot, and avoids resource/platform/generic-interest failures. If the reranker only sees visible state and covered slot labels, it does not leak hidden answers.

7. Targeted SFT / behavior seeding
   Use curated multi-turn demonstrations: early profile coverage, late output-preference coverage, no broad-slot repetition. This remains the most direct fallback if RL updates remain unstable.
```

Decision: before trying these alternatives one by one, run one deliberately automatic serial experiment from the base model to observe whether a fully regenerated rollout/update/dev loop behaves differently from the manual branch experiments. This is exploratory and should not replace the current best `iter_008 + covered-evidence-v4b` unless it beats the gate.


### 29. Full automatic serial training from base prepared

Prepared an exploratory full automatic serial run from the base local policy model. This run is intended to answer whether a fully regenerated rollout/update/dev loop behaves differently from the manually gated one-step branches.

Important boundary: this is not automatically adopted. The current best remains `checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008 + covered-evidence-v4b` unless the new branch later passes dev/test gates.

Run behavior:

```text
baseline: generate dev rollout with base Qwen2.5-7B-Instruct
for each iteration k up to 10:
  generate train rollouts with checkpoint_k
  summarize train rollouts
  format per-turn rows
  run one conservative precomputed PPO-style update
  save checkpoint_{k+1}
  generate dev rollout with checkpoint_{k+1}
  summarize dev rollout
  update best metric and early-stop state
stop if dev mean_binary_reward_per_turn has no new best for 3 consecutive iterations
```

Configuration:

```text
initial checkpoint: models/Qwen2.5-7B-Instruct
train: data/ppo_train.stratified.askable.jsonl
dev: data/ppo_dev.stratified.askable.jsonl
policy_state_mode: covered-evidence-v4b
reward_mode: shaped
reward_evidence_scope: all
learning_rate: 5e-9
advantage_mode: centered
max_iterations: 10
patience: 3
early_stop_metric: mean_binary_reward_per_turn
checkpoint_root: checkpoints/pig_qwen7b_auto_full_from_base_v4b_20260602
work_dir: data/auto_full_from_base_v4b_20260602
```

Implementation:

```text
scripts/run_auto_serial_training.py
tests/test_run_auto_serial_training.py
scripts/run_current_gpu_job.sh
docs/gpu_commands_current.md
```

GPU command prepared:

```bash
bash scripts/run_current_gpu_job.sh
```

Expected handoff artifacts after completion:

```text
logs/gpu_current_run.log
data/auto_full_from_base_v4b_20260602/metrics.jsonl
data/auto_full_from_base_v4b_20260602/final_summary.json
data/auto_full_from_base_v4b_20260602/summaries/
data/auto_full_from_base_v4b_20260602/dev_rollouts/
checkpoints/pig_qwen7b_auto_full_from_base_v4b_20260602/iter_*/precomputed_ppo_metadata.json
```


### 29.1 Full automatic serial training from base result: early-stopped and rejected

The exploratory automatic serial run completed successfully and stopped by patience. It ran a baseline dev rollout from the base model, then three rollout/update/dev-eval iterations. Keep-alive cleanup completed normally.

Final summary:

```text
completed_iterations: 3
stopped_reason: patience_exhausted
best_metric: 0.9520
best_iteration: -1
best_checkpoint: models/Qwen2.5-7B-Instruct
```

Core dev metrics, candidate is each updated checkpoint and baseline is the base model dev rollout from this same run:

```text
iter_001 binary: 0.9360 vs 0.9520  下降
iter_001 reward_sum: 4.6040 vs 4.7060  下降
iter_001 coverage: 0.5781 vs 0.5819  下降
iter_001 output_coverage: 0.7800 vs 0.8400  下降
iter_001 repeat_only: 14 vs 11  变多
iter_001 late_repeat: 9 vs 6  变多
iter_001 no_evidence: 2 vs 1  变多
iter_001 late_no_evidence: 1 vs 0  变多

iter_002 binary: 0.9320 vs 0.9520  下降
iter_002 reward_sum: 4.5860 vs 4.7060  下降
iter_002 coverage: 0.5672 vs 0.5819  下降
iter_002 output_coverage: 0.7750 vs 0.8400  下降
iter_002 repeat_only: 16 vs 11  变多
iter_002 late_repeat: 10 vs 6  变多
iter_002 no_evidence: 1 vs 1  持平
iter_002 late_no_evidence: 0 vs 0  持平

iter_003 binary: 0.9280 vs 0.9520  下降
iter_003 reward_sum: 4.5620 vs 4.7060  下降
iter_003 coverage: 0.5794 vs 0.5819  下降
iter_003 output_coverage: 0.7750 vs 0.8400  下降
iter_003 repeat_only: 17 vs 11  变多
iter_003 late_repeat: 11 vs 6  变多
iter_003 no_evidence: 1 vs 1  持平
iter_003 late_no_evidence: 0 vs 0  持平
```

Checkpoint metadata confirms each update used freshly generated training rows from the previous checkpoint:

```text
iter_001 input=data/auto_full_from_base_v4b_20260602/verl/iter_000.jsonl model_path=models/Qwen2.5-7B-Instruct rows=2000 lr=5e-9 advantage=centered
iter_002 input=data/auto_full_from_base_v4b_20260602/verl/iter_001.jsonl model_path=checkpoints/pig_qwen7b_auto_full_from_base_v4b_20260602/iter_001 rows=2000 lr=5e-9 advantage=centered
iter_003 input=data/auto_full_from_base_v4b_20260602/verl/iter_002.jsonl model_path=checkpoints/pig_qwen7b_auto_full_from_base_v4b_20260602/iter_002 rows=2000 lr=5e-9 advantage=centered
```

Interpretation: a fully regenerated rollout/update/dev loop still degrades under the current precomputed PPO-style update. The regression appears immediately after the first update and compounds through iter_003: binary reward and output coverage decline, while repeat-only and late-repeat failures increase. This supports the conclusion that the bottleneck is the update objective/reward signal, not merely stale rollout reuse.

Decision: reject the automatic-from-base branch and do not run test. Current best remains `checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008 + covered-evidence-v4b`. Next GPU work should not be another identical PPO-style serial run; use one of the recorded backup methods, preferably pairwise preference training or marginal-reward relabeling.

Current GPU state:

```text
docs/gpu_commands_current.md: No GPU action is currently required.
```

### 30. Handoff checkpoint, DOLOMITES generalization smoke, and LLM judge prepared

The current best result is frozen for handoff:

```text
checkpoint symlink: checkpoints/best_proactive_questioner
actual checkpoint: checkpoints/pig_qwen7b_contrastive_v4_v3state_rollout_update/iter_008
policy_state_mode: covered-evidence-v4b
manifest: checkpoints/best_proactive_questioner_manifest.json
handoff summary: docs/training/final_training_summary.md
```

Decision: preserve `iter_008 + covered-evidence-v4b` as the current best proactive-questioning result. It is not a proof of final-answer benchmark quality, but it is the strongest current model/prompt state on the local education-domain asking metrics. Later update branches and the automatic serial run remain rejected.

Implemented next-stage evaluation plumbing:

```text
scripts/convert_dolomites_dataset.py
scripts/evaluate_outputs_llm_judge.py
tests/test_convert_dolomites_dataset.py
tests/test_evaluate_outputs_llm_judge.py
```

External generalization setup:

```text
official DOLOMITES tasks: data/external/dolomites/dolomites_tasks_anon.jsonl
official DOLOMITES dev examples: data/external/dolomites/dolomites_examples/dolomites_examples.dev.public.jsonl
converted smoke environments: data/external/dolomites/dolomites_dev20.environments.jsonl
```

Prepared GPU smoke:

```text
1. Use best-v4b checkpoint to generate clarification rollouts on DOLOMITES dev20.
2. Use fixed local Qwen2.5-72B writer to generate no-clarification final answers.
3. Use the same fixed local Qwen2.5-72B writer to generate with-clarification final answers.
4. Use fixed local Qwen2.5-72B checklist judge to score both answer sets.
5. Compare final-answer checklist coverage with clarification vs without clarification.
```

This is evaluation-only and does not train or alter the saved best checkpoint. The command is now staged in `docs/gpu_commands_current.md` through the standard wrapper:

```bash
bash scripts/run_current_gpu_job.sh
```

### 30.1 DOLOMITES dev20 smoke result: rollout weak and final-answer prompt confounded

The prepared DOLOMITES dev20 evaluation-only GPU run completed successfully. It generated 20 clarification rollouts, 20 no-clarification final answers, 20 with-clarification final answers, and Qwen72B checklist-judge summaries. Keep-alive cleanup completed normally.

Rollout summary on official DOLOMITES dev20:

```text
records: 20
total_turns: 100
mean_reward_sum: 0.8150
mean_reward_per_turn: 0.1630
mean_binary_reward_per_turn: 0.3900
mean_coverage: 0.5312
mean_profile_evidence_coverage: 0.0000
mean_output_evidence_coverage: 0.5683
reward_negative_turns: 61
binary_reward_zero_turns: 61
repeated_turns: 38
no_evidence_turns: 35
repeat_only_turns: 26
late_repeat_only_turns: 15
late_no_evidence_turns: 17
```

Final-answer judge comparison, candidate is `with_best_v4b_clarification`, baseline is `no_clarification`:

```text
mean_coverage:      0.0917 vs 0.0167  上升
mean_covered_count: 0.4000 vs 0.0500  上升
count:              20     vs 20      持平
```

Per-record final-answer result:

```text
improved: dolomites_351, dolomites_1329
regressed: dolomites_323
unchanged: 17 records
```

Interpretation: the run shows a weak positive signal that clarification can improve final-answer checklist score on some DOLOMITES cases, but it is not a valid final benchmark result. The absolute final-answer scores are extremely low, and inspection found the main confound: `scripts/generate_final_answers.py` used an education-specific final writer prompt (`教育规划助手` / `学习方案`) even though official DOLOMITES dev examples are general tasks such as accounting statements, medical interaction analysis, campaign planning, and history reports. Judge reasons explicitly show some no-clarification answers were evaluated as learning-plan outputs rather than task completions.

Decision: do not treat this final-answer metric as the official generalization result. Keep the rollout metrics as evidence that the education-trained question policy has weak zero-shot transfer to official DOLOMITES under the current Chinese education prompt/state. Fix the final-answer writer prompt first, then rerun final-answer generation and judge using the same existing rollout.

Implemented fix:

```text
scripts/generate_final_answers.py now supports --prompt-mode education|general
default remains education for the project dataset
general mode is used for official DOLOMITES final-answer generation
```

Prepared next GPU action:

```bash
bash scripts/run_current_gpu_job.sh
```

This next command reuses `data/external/dolomites/rollouts_best_v4b_dev20/iter_008.jsonl`, regenerates final answers with `--prompt-mode general`, and reruns the Qwen72B checklist judge. It does not train and does not regenerate policy rollouts.

### 30.2 Corrected DOLOMITES dev20 final-answer rerun: no final-answer gain

The corrected evaluation-only rerun completed successfully using `--prompt-mode general`. It reused the existing best-v4b clarification rollout and regenerated final answers with a general task-completion writer prompt rather than the education-specific learning-plan prompt.

Candidate is `with_best_v4b_clarification.general_qwen72b`; baseline is `no_clarification.general_qwen72b`:

```text
mean_coverage:      0.6717 vs 0.7550  下降
mean_covered_count: 2.3500 vs 2.8000  下降
count:              20     vs 20      持平
```

Per-record direction:

```text
improved:  dolomites_1228, dolomites_189, dolomites_1329, dolomites_1139
regressed: dolomites_696, dolomites_1062, dolomites_281, dolomites_1522, dolomites_1319, dolomites_133, dolomites_897, dolomites_323
unchanged: 8 records
```

Decision: reject the claim that the current best-v4b clarification policy improves final-answer checklist quality on official DOLOMITES dev20. Under the corrected general final-answer prompt, the fixed Qwen72B writer performs better without the clarification dialogue than with the current clarification dialogue.

Interpretation: the current checkpoint remains a strong education-domain proactive-questioning result, but it has not demonstrated zero-shot final-answer generalization to the original DOLOMITES task distribution. The likely causes are domain/schema mismatch and weak official-DOLOMITES rollout quality: many turns are no-evidence or repeated under the converted evidence schema, and the policy prompt is still tuned for Chinese education assistance.

Current GPU state: no GPU action is currently required. Further work should be CPU-side analysis/design before another GPU run, especially whether official DOLOMITES should use an English/general prompt-state policy, a better converted evidence schema, or a separate preference/reranking setup.

### 31. Staged final dev50 benchmark: local positive, DOLOMITES not improved

Ran the frozen current best checkpoint through the final-answer benchmark chain on two dev50 sets:

```text
checkpoint: checkpoints/best_proactive_questioner
policy_state_mode: covered-evidence-v4b
writer: local Qwen2.5-72B-Instruct
judge: local Qwen2.5-72B-Instruct checklist judge
local prompt_mode: education
DOLOMITES prompt_mode: general
```

Local Chinese education dev50, candidate is `with_best_v4b_clarification`, baseline is `no_clarification`:

```text
final mean_coverage:      0.6415 vs 0.4501  上升
final mean_covered_count: 3.7000 vs 2.5400  上升
record direction:         21 improved / 10 regressed / 19 unchanged
```

Local rollout summary:

```text
binary_per_turn=0.9240
reward_sum=4.5320
coverage=0.5689
profile_cov=0.4404
output_cov=0.7650
no_evidence=2
repeat_only=17
late_repeat=15
late_no_evidence=2
```

DOLOMITES dev50, candidate is `with_best_v4b_clarification`, baseline is `no_clarification`:

```text
final mean_coverage:      0.6959 vs 0.7146  下降
final mean_covered_count: 2.0600 vs 2.1800  下降
record direction:         7 improved / 11 regressed / 32 unchanged
```

DOLOMITES rollout summary:

```text
binary_per_turn=0.4000
reward_sum=0.8060
coverage=0.5212
profile_cov=0.0000
output_cov=0.5834
no_evidence=99
repeat_only=51
late_repeat=33
late_no_evidence=45
```

Decision: accept the local education final-answer result as the current staged final effect: clarification improves final checklist coverage on the project dev set. Reject any claim that the same model has passed the official DOLOMITES final-answer generalization benchmark: on DOLOMITES dev50, clarification slightly lowers final checklist coverage.

Saved result files:

```text
data/final_benchmark/staged_final_dev50_benchmark_summary.json
docs/training/final_dev50_benchmark_results.md
```

