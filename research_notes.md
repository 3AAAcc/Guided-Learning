# 引导学习 / Proactive Information Gathering 研究笔记

## 一、研究方向定义

**核心问题**：让 LLM 从"被动回答者"变成"主动提问者"，在用户请求模糊时，模型知道自己缺少哪些维度的信息，并主动通过多轮提问获取，从而给出更高质量的回答。

**准确学术术语**：
- Proactive Information Gathering（主动信息收集）
- Clarifying Question Generation（澄清性提问生成）
- LLM as Active Collaborator（主动协作型 LLM）

---

## 二、核心论文

### 1. Teaching Language Models To Gather Information Proactively
- **来源**：EMNLP 2025 Findings | arXiv: 2507.21389
- **作者**：Tenghao Huang（USC）等，Microsoft 合作
- **代码**：**暂未开源**（GitHub: github.com/tenghaohuang，无对应仓库）
- **联系作者**：tenghaoh@usc.edu

#### 核心方法（三层）

**① 任务形式化**
- 显式信息 E = 用户实际提供的内容（任务目标 o + 输入 i）
- 隐式信息 I = 用户未说出的关键信息（任务流程 p + 输出规范 s）← 训练时遮蔽
- 目标：最小化 alignment gap，即 ŷ = f(E, Î) 与 y* = f(E, I) 之间的差距

**② 合成对话引擎（Synthetic Conversation Engine）**
- 基于 DOLOMITES 数据集，对每个任务实例进行 Masking
- 双 LLM 框架：
  - Assistant LLM（被训练模型）：只看到 E，需要主动提问
  - User Oracle LLM（GPT-4o）：持有完整 (E, I)，根据问题从 I 中回答
- 最多 5 轮对话，累积对话历史 Dt 作为 Î

**③ Reinforcement Fine-Tuning（RFT / PPO）**
- 奖励信号：Evidence-Sentence Reward
  - 把隐式信息 I 拆分为句子集合
  - 若问题 qt 的回答引用了隐式信息中的任意句子 → reward = 1，否则 = 0
  - 避免 span-level 标注，信号密集且清晰
- 训练配置：Qwen-2.5-7B，8×A100，PPO（verl框架），3 epoch

#### 关键实验结论
- RFT（0.65）> 直接回答（0.51）> SFT（0.46，比 base model 更差）
- SFT 效果差的原因：只学会了表面问题模式，没学会"为什么这个问题有价值"
- 在社会科学和人文领域提升最大（+0.37, +0.31）
- 人工评估：问题质量胜 o3-mini 62% vs 20%

---

### 2. CollabLLM（ICML 2025 Outstanding Paper）
- 通过模拟未来对话轮次估计响应的长期影响
- 综合奖励平衡任务成功与用户体验，用 PPO/DPO 微调
- 结果：任务表现提升 18.5%，用户满意度提升 17.6%
- 代码：https://github.com/Wuyxin/collabllm

### 3. Modeling Future Conversation Turns（ICLR 2025）
- 提出"双轮偏好标注"：让标注者实际与 LLM 交互后再打分
- 在三个基础模型上带来稳定 4-5% F1 提升

---

## 三、关键数据集

### DOLOMITES（论文核心数据集）
- **链接**：https://dolomites-benchmark.github.io
- **规模**：266 位专业人士，25 个领域，519 个任务模板，1857 个任务示例
- **结构**：每条数据为四元组 ⟨o, p, i, s⟩
  - o：任务目标（Task Objective）
  - p：任务流程/领域专业知识（Task Procedure）← 隐式信息
  - i：输入内容（Input Section）
  - s：输出规范（Output Specification）← 隐式信息
- **特点**：目前结构化专业长文本任务方向最完整的数据集，其他数据集难以替代

### NewsInterview
- **链接**：论文 https://arxiv.org/abs/2411.13779 | 数据集 https://www.convokit.cornell.edu/documentation/interview.html
- **规模**：40,000 条 NPR/CNN 两人信息访谈对话（ConvoKit 子集约16K条）
- **价值**：真实人类如何用策略性问题引导对方透露信息，可作为"提问策略"参考数据

### WildBench（ICLR 2025）
- **链接**：https://huggingface.co/datasets/allenai/WildBench | https://github.com/allenai/WildBench
- **规模**：1024 个真实用户复杂任务，任务专属 checklist 评分
- **特点**：真实用户请求，结构自由，与 DOLOMITES 互补

### CLAMBER
- **链接**：https://github.com/zt991211/CLAMBER
- **规模**：约 12K 条，含用户 query、歧义标签、澄清问题
- **价值**：可作为评测基准

---

## 四、教育场景迁移方案

### 核心思路
将 Proactive Information Gathering 迁移到教育辅导场景：
- **训练目标**：模型学会在用户提出模糊学习请求时，主动提问获取用户背景/目标/基础等隐式信息，而非直接给泛泛的回答
- **不是**：让模型学会引导学生解题（那用 prompt 工程就够了）
- **是**：让模型知道"我缺少哪些维度的用户信息才能给出好答案"

### 教育场景四元组设计
```
o（任务目标）= "为用户制定个性化学习计划"
i（显式信息）= 用户的模糊请求，如"我想学Python"  ← 模型可见
p（隐式信息）= 用户画像：基础/目标/时间/应用场景/学习风格  ← 遮蔽
s（输出规范）= 好的学习方案需覆盖：难度匹配、时间规划、项目建议
```

### 数据合成 Pipeline
1. **定义任务类型池**：学科学习、考试备考、技能提升、项目驱动等
2. **GPT-4 生成四元组**：给定任务类型，生成完整的 (o, i, p, s)，其中 p 包含用户画像的多个维度
3. **合成对话轨迹**：双 LLM 框架（同论文），Assistant 只看 (o,i)，Oracle 持有完整 p
4. **奖励设计**：Evidence-Sentence Reward + 覆盖率奖励（对话结束后 user_profile 被覆盖字段越多额外奖励越高）

### 建议数据规模
| 任务类型 | 条数 |
|---------|------|
| 学科学习（数学/编程/语言） | 200 |
| 考试备考 | 100 |
| 技能提升 | 100 |
| 项目驱动学习 | 100 |
| **合计** | **500** |

### 创新点包装
> 将 Proactive Information Gathering 方法迁移到教育辅导场景，构建了面向教育的结构化任务数据集，训练出能主动了解用户学习背景、个性化引导的 LLM 教育助手。

---

## 五、训练框架

- **PPO 实现**：verl（论文使用）https://github.com/volcengine/verl
- **基础模型建议**：Qwen-2.5-7B-Instruct
- **SFT vs RFT**：优先 RFT，SFT 在此任务上泛化差（实验证明）

---

## 六、待确认事项
- [ ] 论文代码是否会开源（可邮件询问作者 tenghaoh@usc.edu）
- [ ] DOLOMITES 数据集格式是否完全满足需求
- [ ] 教育场景数据合成的具体 prompt 设计
