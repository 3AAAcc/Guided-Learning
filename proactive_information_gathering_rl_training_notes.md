# 强化学习论文训练细节总结：Teaching Language Models To Gather Information Proactively

## 1. 论文关注的问题

这篇论文研究的是如何训练大语言模型在面对信息不完整、任务要求不明确的用户输入时，不是直接生成答案，而是主动提出有价值的问题，去收集隐藏的、对完成任务有帮助的信息。

论文将这种能力称为 **proactive information gathering**，也就是“主动信息收集”或“主动澄清”。它和普通澄清问题的区别在于：普通澄清通常是在已有上下文中消除歧义，而主动信息收集要求模型进一步发现当前上下文没有提到、但完成任务所必需的信息。

例如，用户只说“帮我写一份教学计划”，普通模型可能直接写，也可能问“你想要什么主题？”；而主动信息收集模型应该进一步判断：是否需要知道学生年级、已有基础、教学目标、课堂活动形式、评估方式、输出结构等隐藏要求。

---

## 2. 任务中的两类信息：显式信息 E 和隐式信息 I

论文将任务信息分成两类。

### 2.1 显式信息 E

显式信息是用户已经明确提供给模型的信息。论文中把它定义为：

- task objective，即任务目标；
- input section，即输入材料、事实、约束或上下文。

形式上：

```text
E = <task objective, input section>
```

在实验中，Assistant LLM 只能看到这部分信息。

### 2.2 隐式信息 I

隐式信息是用户没有直接提供，但完成高质量输出所需要的信息。论文中把它定义为：

- task procedure，即完成任务需要遵循的步骤、领域知识或方法提示；
- output specification，即最终输出需要满足的格式、结构、风格、子部分等要求。

形式上：

```text
I = <task procedure, output specification>
```

这部分信息对 Assistant LLM 是隐藏的，但 User Oracle 可以看到。

---

## 3. 数据构造：基于 DOLOMITES 的 masking scheme

论文使用 DOLOMITES 数据集。该数据集中的每个样本可以表示为一个四元组：

```text
<o, p, i, s>
```

其中：

- `o`：task objective，任务目标；
- `p`：task procedure，任务过程或领域提示；
- `i`：input section，输入内容；
- `s`：output specification，输出要求。

论文为了模拟真实用户经常给出不完整 prompt 的情况，故意隐藏一部分信息：

```text
Assistant 可见：E = <o, i>
Assistant 不可见：I = <p, s>
```

也就是说，模型一开始只能看到任务目标和输入材料，看不到具体完成步骤和最终输出要求。它必须通过向模拟用户提问来获取这些隐藏信息。

---

## 4. 训练环境：Synthetic Conversation Engine

论文设计了一个合成对话环境，用来训练和评估模型的主动提问能力。

### 4.1 两个角色

#### Assistant LLM

Assistant 是被训练的模型。它只能看到显式信息 E，需要主动提出问题。

#### User Oracle

User Oracle 是模拟用户。它可以看到完整任务信息，包括显式信息 E 和隐式信息 I。因此，当 Assistant 提问时，Oracle 可以根据隐藏信息 I 给出回答。

### 4.2 多轮对话流程

对于每个任务样本，流程如下：

```text
1. Assistant 看到显式信息 E。
2. Assistant 提出澄清问题 q1。
3. User Oracle 根据 E 和 I 回答 a1。
4. Assistant 基于 E 和已有对话历史继续提出 q2。
5. Oracle 回答 a2。
6. 重复该过程，最多 5 轮。
7. 形成对话历史 D_t = {(q1,a1), ..., (qt,at)}。
```

论文实验中设定的 turn budget 是 5，也就是每个 episode 最多允许问 5 轮。

---

## 5. 强化学习训练的关键：reward 设计

论文的核心不是直接奖励最终文章写得好不好，而是奖励模型提出的问题是否真正获取了隐藏信息。

### 5.1 为什么不直接用最终答案作为 reward？

如果直接让模型生成 500+ token 的长文，再根据最终文章质量给 reward，reward 会非常稀疏，而且很难判断到底是哪一个问题带来了提升。

因此论文使用更细粒度的 reward：每一轮问题都可以被检查，看它是否触发了隐藏信息。

### 5.2 Evidence-sentence reward

论文将隐式信息 I 拆成多个句子：

```text
I = {s1, s2, ..., s|I|}
```

当模型提出问题 `q_t` 时，User Oracle 会判断：回答这个问题时需要引用隐式信息中的哪些句子。

形式上：

```text
A(q_t) = LLM(q_t, I) ⊆ {1, ..., |I|}
```

如果问题 `q_t` 能够命中至少一个隐藏信息句子，那么 reward 为 1；否则 reward 为 0：

```text
r_t(q_t) = 1, if A(q_t) ∩ H ≠ ∅
r_t(q_t) = 0, otherwise
```

其中 H 表示隐藏字段中的 evidence sentence 索引集合。

### 5.3 什么问题会得到 reward？

会得到 reward 的问题通常满足两个条件：

1. 它不是重复已经提供的显式信息；
2. 它能从隐藏信息 I 中引出新的、有用的信息。

例如，用户已经给出“写一份 Year 2 数学教学计划”，模型再问“这是数学教学计划吗？”就没有价值。

但如果模型问“是否需要包含分层练习和课堂即时测验？”这可能命中隐藏的 output specification，因此会得到 reward。

---

## 6. PPO 训练过程

论文使用 PPO，即 Proximal Policy Optimization，在 actor-critic 框架下训练模型。

### 6.1 被训练的模型

论文训练的是 Qwen-2.5-7B 模型，使它学会更好地提出主动澄清问题。

### 6.2 Actor 和 Critic

#### Actor

Actor 是负责生成问题的策略模型。它学习的是：

```text
在当前显式信息和对话历史下，应该提出什么问题？
```

#### Critic

Critic 负责估计当前状态或动作的未来收益。它学习的是：

```text
当前这个问题或当前这个对话状态，未来大概能获得多少 reward？
```

### 6.3 训练不是边输出边实时改参数

一个容易误解的点是：模型并不是在同一个对话中一边提问一边实时修改参数。

更准确的过程是：

```text
1. 使用当前 policy 跑一批 episodes。
2. 每个 episode 中模型最多问 5 轮。
3. 每轮问题都根据 evidence-sentence reward 得到 r_t。
4. 收集完整 trajectories。
5. 使用 PPO 根据这些 trajectories 更新 actor 和 critic 参数。
6. 更新后的模型进入下一批 episodes。
```

也就是说，在一个 episode 内模型参数通常是固定的；模型会根据前几轮 Oracle 的回答改变后续问题，但这是上下文内推理，不是参数更新。

真正的“越训越聪明”发生在多个 batch、多个 PPO update 之后。

### 6.4 论文中的实现细节

论文给出的训练设置包括：

- 模型：Qwen-2.5-7B；
- 训练轮数：3 epochs；
- 框架：verl 的 PPO 实现；
- GPU：8 张 A100；
- 每个 episode 最多 5 轮；
- batch size：256 episodes；
- minibatch size：16；
- PPO clipping parameter：0.2；
- actor learning rate：2 × 10^-5；
- critic learning rate：1 × 10^-4；
- gradient norm clipping：1.0。

---

## 7. 从提问到最终写作：Draft Phase

提问阶段本身只产生对话历史：

```text
D_t = {(q1,a1), ..., (qt,at)}
```

论文将这个对话历史视为模型对隐式信息 I 的估计：

```text
D_t ≈ I_hat
```

也就是说，Assistant 通过提问得到的回答，相当于把原来隐藏的隐式要求转化成了可见的对话内容。

在 Draft Phase 中，模型会基于这些信息生成最终输出。论文明确说明：

- conversation 会在生成最终回答前被 incorporated；
- 实验中固定 vanilla GPT-4o 作为 writer。

需要注意的是，论文没有完整公开 final writer prompt 的模板。根据论文的任务定义，最终输出理论上依赖：

```text
E + I_hat
```

而 `I_hat` 由对话历史 `D_t` 表示。因此可以理解为：最终写作阶段会利用原始显式任务信息和澄清对话中获取的信息。但论文没有展示具体 prompt 是原样拼接、摘要拼接，还是其他格式。

---

## 8. 训练 reward 与最终评估 score 的区别

这篇论文中有两个容易混淆的评价概念：

### 8.1 训练阶段 reward

训练阶段 reward 评价的是每一轮问题：

```text
这个问题是否问到了隐藏信息 I 中的 evidence sentence？
```

它的结果是每轮 0 或 1。

### 8.2 最终评估的 checklist-based score

最终评估评价的是模型生成的最终 response 或 outline：

```text
最终输出是否满足 output specification 中的要求？
```

论文将 output specification 蒸馏成若干 checklist items：

```text
s = {c1, c2, ..., cm}
```

然后用冻结的 LLM judge 检查最终输出是否满足每个 checklist item：

```text
MATCH(cj, y_hat) ∈ {0, 1}
```

最终得分是：

```text
Score(y_hat) = 满足的 checklist item 数量 / checklist item 总数量
```

所以，checklist-based score 不是直接统计模型问到了多少隐藏信息，而是统计最终答案满足了多少隐藏的输出要求。

---

## 9. Checklist item 的来源和使用方式

论文明确说明 checklist items 来自 output specification，但没有给出生成 checklist 的具体 prompt。

更准确地说：

```text
output specification 被 distilled 成 checklist items。
```

这意味着 checklist 不是简单逐句切分，而是把输出要求转化为可检查的评分点。

例如，隐藏的 output specification 可能是：

```text
最终教学计划需要包含：
1. step-by-step teaching plan；
2. in-lesson interactive quizzes；
3. reasoning and problem-solving activities for students of different levels。
```

对应的 checklist items 可以是：

```text
c1: 是否包含 Teaching 部分？
c2: Teaching 部分是否是 step-by-step 的教学流程？
c3: 是否包含课堂即时测验？
c4: 是否包含 reasoning activities？
c5: 是否包含 problem-solving activities？
c6: 是否考虑不同能力水平的学生？
```

评估时，LLM judge 根据 checklist 逐项判断最终输出是否满足要求。

论文提供的是使用 checklist 进行评分的 judge prompt，而不是 checklist generation prompt。因此，如果复现，需要自己设计从 output specification 到 checklist 的生成方式。

---

## 10. 验证集与测试集问题

论文中给出了训练过程中的 Validation Reward 曲线，但没有清楚披露标准的 train / validation / test split 细节，例如：

```text
训练集多少条？
验证集多少条？
测试集多少条？
是否按任务模板或领域划分？
最终自动评测是否完全 held-out？
```

因此需要谨慎表述。

从论文内容可以确定的是，它至少使用了两类验证或评估方式：

### 10.1 Validation Reward

附录中的 Validation Reward 更像是验证模型在提问阶段是否越来越能命中隐藏信息。它对应 evidence-sentence reward，而不是最终文章 checklist score。

### 10.2 最终 Writing Score

最终模型效果评估则是：

```text
提问 → 获得回答 → 生成最终 response / outline → 用 checklist-based score 打分
```

所以，如果自己复现，建议同时设置两种验证方式：

```text
Validation-A: Question Reward
验证模型提问是否命中隐藏信息。

Validation-B: End-task Score
验证模型问完后生成的最终内容是否满足 checklist。
```

这样可以分别判断：

1. 模型是否会问；
2. 问出来的信息是否真的改善最终任务完成质量。

---

## 11. 实验中的 baseline

论文比较了多种方法。

### 11.1 GPT-4o Direct

不进行澄清提问，直接根据显式信息生成最终答案。

### 11.2 Vanilla LLMs with QA

普通模型可以进行多轮问答，然后把对话 incorporated before final response。包括 GPT-4o、o3-mini、Qwen-2.5-7B-Instruct 等。

### 11.3 SFT LLMs on Emulated Conversations

使用合成多轮对话进行监督微调。论文发现 SFT 并没有稳定提升主动提问能力，甚至低于对应 base model。

### 11.4 GPT-4o Indirectly Supervised

使用人类头脑风暴或会议类数据进行间接训练，效果有提升，但仍低于 RFT 方法。

### 11.5 Qwen-2.5-RFT

论文提出的方法，使用 evidence-sentence reward 和 PPO 进行强化微调。

---

## 12. 主要实验结果

论文报告的 writing task score 中，Qwen-2.5-RFT 表现最好：

```text
GPT-4o Direct: 0.51
GPT-4o-SFT: 0.47
GPT-4o-Indirect: 0.57
o3-mini: 0.55
Qwen-2.5: 0.50
Qwen-2.5-SFT: 0.46
Qwen-2.5-RFT: 0.65
```

这说明，通过强化学习训练主动提问策略，可以明显提升最终任务完成质量。

论文还按领域报告了结果：

```text
Direct:
Social Science: 0.46
Technology: 0.41
Humanity: 0.40

Qwen-RFT:
Social Science: 0.83
Technology: 0.53
Humanity: 0.71
```

提升最大的是社会科学和人文任务，因为这些任务更开放，更依赖隐含背景、输出结构和细粒度要求。

---

## 13. 人工评估

论文还进行人工评估，比较 RFT-Qwen 和 o3-mini。

### 13.1 澄清问题质量

```text
RFT-Qwen vs o3-mini:
Win: 62%
Tie: 18%
Lose: 20%
```

### 13.2 最终大纲质量

```text
RFT-Qwen vs o3-mini:
Win: 50%
Tie: 28%
Lose: 22%
```

这表明人类标注者更偏好 RFT-Qwen 生成的澄清问题和最终大纲。

---

## 14. 这篇论文训练细节的核心总结

这篇论文的训练过程可以概括为：

```text
1. 从 DOLOMITES 中构造任务样本 <o,p,i,s>。
2. 只给 Assistant 暴露 E=<o,i>。
3. 隐藏 I=<p,s>，只给 User Oracle 可见。
4. Assistant 最多进行 5 轮主动提问。
5. Oracle 根据隐藏信息回答。
6. 每一轮问题根据是否命中隐藏 evidence sentence 得到 reward。
7. 收集一批 trajectories 后，用 PPO 更新 Qwen-2.5-7B 的提问策略。
8. 训练后，模型更倾向于提出能获取隐藏 procedure 和 output specification 的问题。
9. 最终评估时，把提问得到的对话信息 incorporated before final response，由固定 GPT-4o writer 生成最终内容。
10. 使用从 output specification 得到的 checklist items 检查最终输出是否满足要求。
```

核心思想是：

```text
训练时优化“问问题是否能获取隐藏信息”；
评估时检查“最终输出是否满足隐藏输出要求”。
```

这使得模型从被动回答者变成更主动的协作伙伴。

