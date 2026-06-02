# 个性化学习 Web Demo 设计

## 背景

当前仓库已有一个阶段性可用的主动信息收集模型：

```text
checkpoint: checkpoints/best_proactive_questioner
policy_state_mode: covered-evidence-v4b
final answer model: models/Qwen2.5-72B-Instruct
```

该模型已验证的是教育场景中的澄清提问能力，不是完整的最终学习方案 benchmark。第一版系统应把它定位为自然对话中的“提问助手”，再用本地 Qwen2.5-72B-Instruct 判断信息是否足够并生成最终方案。

## 目标

构建一个最小可用的网页 Demo，让用户输入学习需求后，系统通过自然多轮对话主动收集用户信息，并在信息足够时生成个性化学习方案。

第一版目标：

- 用户能在浏览器里完成一次学习规划对话。
- 7B best checkpoint 负责提出下一条高价值澄清问题。
- 72B 负责判断是否已经足够生成方案。
- 72B 负责生成最终个性化学习方案。
- Web 应用代码与训练代码分开，避免污染 PPO/RFT 实验脚本。

## 非目标

第一版不做：

- 账号、登录、多用户权限。
- 数据库和长期历史会话。
- 多用户并发优化。
- 训练、评估、reward、rollout 管线改造。
- 固定 5 轮 episode 式体验。
- 论文式最终答案自动评测。

## 部署形态

第一版采用 GPU 单机 Web Demo：

```text
用户电脑浏览器
-> SSH tunnel
-> GPU 机器 FastAPI 服务
-> GPU 本机 7B 提问模型
-> GPU 本机 72B readiness/final-answer 模型
```

GPU 服务只监听本机地址：

```text
127.0.0.1:8080
```

用户电脑通过 SSH 端口转发访问：

```bash
ssh -L 18080:127.0.0.1:8080 root@183.242.150.6 -p 32259
```

浏览器打开：

```text
http://127.0.0.1:18080
```

GPU 机器不需要公网访问。只要求模型、代码和 Python 依赖已经在 GPU 机器本地可用。

## 目录边界

新增独立应用目录，训练代码保持原状：

```text
learning_web/
  app.py
  model_clients.py
  dialogue_state.py
  prompts.py
  static/
    index.html
    styles.css
    app.js
  README.md
```

训练相关脚本仍留在：

```text
scripts/
docs/training/
data/rollouts*
checkpoints/pig_qwen7b_*
```

`learning_web/` 可以读取模型 checkpoint 和复用少量已有函数，但不得把 Web 会话逻辑写回训练脚本。若需要复用 prompt 构建，优先通过导入稳定函数完成；如果训练函数过于实验化，则在 `learning_web/prompts.py` 中保留一份面向产品 Demo 的简化 prompt。

## 用户体验

页面是一个简单聊天界面：

1. 用户输入学习需求。
2. 系统提出一个澄清问题。
3. 用户回答。
4. 系统判断信息是否足够。
5. 如果不足，继续提出下一条自然澄清问题。
6. 如果足够，系统提示即将生成方案，并输出最终个性化学习方案。

页面控件：

- 输入框。
- 发送按钮。
- 生成方案按钮。
- 重新开始按钮。
- 对话消息列表。
- 最终方案显示区。

第一版不显示 reward、coverage、evidence index 等研究指标，保持普通用户体验。

## 对话控制

线上系统不照搬训练时固定 5 轮。系统采用自然停止机制：

```text
min_turns: 1
soft_target: 3-6
max_turns: 10
```

每次用户回答后，后端调用 72B readiness judge。若 readiness judge 返回 `ready=true`，则进入最终方案生成；否则调用 7B 生成下一条澄清问题。

达到 `max_turns` 时，系统强制生成最终方案，避免无限追问。用户也可以随时点击“生成方案”提前结束。

## 模型职责

### 7B 提问模型

使用：

```text
checkpoints/best_proactive_questioner
policy_state_mode: covered-evidence-v4b
```

职责：

- 根据用户原始需求和已有对话，提出一个最有价值的澄清问题。
- 避免重复询问已回答内容。
- 优先补足学习背景、已有基础、学习目标、时间预算、限制、学习偏好、输出形式、评价标准等信息。
- 不生成最终学习方案。

### 72B Readiness Judge

使用：

```text
models/Qwen2.5-72B-Instruct
```

输入：

- 用户原始学习需求。
- 当前问答历史。

输出严格 JSON：

```json
{
  "ready": false,
  "reason": "还缺少用户每周可投入时间和目标成果形式。",
  "missing": ["可投入时间", "目标成果形式"]
}
```

判断原则：

- 信息足以生成有用、具体、可执行方案时返回 `ready=true`。
- 如果只缺少边缘信息，不继续追问。
- 如果继续追问会明显重复，返回 `ready=true`。

### 72B 最终方案生成

输入：

- 用户原始学习需求。
- 已收集的澄清问答。

输出：

- 个性化学习方案。
- 阶段目标。
- 时间安排。
- 练习或任务。
- 检查/自测方式。
- 根据用户限制和偏好的适配说明。

最终生成不再继续提问。

## 后端 API

第一版 API：

```text
GET  /
GET  /api/health
POST /api/start
POST /api/answer
POST /api/finalize
POST /api/reset
```

### POST /api/start

请求：

```json
{
  "user_input": "我想学 Python，帮我规划一下"
}
```

响应：

```json
{
  "session_id": "default",
  "assistant_message": "你现在的编程基础大概是什么情况？",
  "status": "asking",
  "turn_count": 1
}
```

### POST /api/answer

请求：

```json
{
  "answer": "学过一点 C，但没有做过项目"
}
```

响应分两类。

继续追问：

```json
{
  "assistant_message": "你希望用 Python 达成什么目标，比如项目、办公自动化、数据分析还是考试？",
  "status": "asking",
  "turn_count": 2
}
```

准备生成方案：

```json
{
  "assistant_message": "我了解得差不多了，下面给你生成一份个性化学习方案。",
  "status": "ready",
  "turn_count": 4
}
```

### POST /api/finalize

响应：

```json
{
  "status": "final",
  "final_answer": "..."
}
```

## 状态管理

第一版只支持单会话内存状态：

```text
session_id: default
user_input
history: [{question, answer}]
turn_count
readiness
final_answer
```

刷新页面或调用 `/api/reset` 会清空状态。这样能避免数据库依赖，也适合 GPU 机器离线运行。

## 错误处理

- 模型未加载成功：`/api/health` 返回不可用，并在页面显示服务未就绪。
- 7B 输出空问题：改由 72B readiness 判断；若仍未 ready，则用保守 fallback 问题。
- readiness JSON 解析失败：按 `ready=false` 处理一次，并记录原始输出；连续失败则允许用户手动生成方案。
- 最终方案生成失败：页面显示错误并允许重试。

## 测试策略

第一版测试重点：

- 后端 API 状态流转测试。
- readiness JSON 解析测试。
- prompt 构建测试。
- 使用 mock model client 的端到端 CPU smoke。
- GPU 上再运行真实模型 smoke。

实现后应至少运行：

```bash
python3 -m unittest discover -s tests -v
```

如果新增测试只覆盖 `learning_web/`，也可先运行对应测试文件。

## 验收标准

第一版完成时应满足：

- GPU 机器上能用一条命令启动 Web Demo。
- 用户电脑能通过 SSH tunnel 打开页面。
- 页面能完成“输入需求 -> 多轮澄清 -> 生成最终方案”的闭环。
- 应用代码主要位于 `learning_web/`。
- 不修改训练 checkpoint，不启动新训练，不改 GPU 当前训练命令文档，除非明确需要记录 Web Demo 启动方式。

