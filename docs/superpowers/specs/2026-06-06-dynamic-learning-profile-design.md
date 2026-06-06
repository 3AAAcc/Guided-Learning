# 动态学习画像与可解释路线图设计

## 背景

当前 Web Demo 已经具备主动澄清问答、Planner 判断、最终方案生成和单会话内状态管理能力。最新活动链路是：

```text
Question model: checkpoints/best_proactive_questioner
Strong model: models/Qwen3.6-35B-A3B
Planner: in-process, reused through --planner-use-answer-model
Frontend: learning_web/static/
Backend: learning_web/app.py + learning_web/service.py
```

现有界面已经能完成一次个性化学习对话，但“模型为什么问这个问题”“用户画像如何被补全”“最终计划如何使用这些信息”仍不够可见。完整教育知识图谱暂不适合作为第一版目标，因为当前系统没有长期学习记录、课程知识点标准库、题库和多会话反馈数据。第一版应聚焦单页面、单会话内的动态画像构建展示。

## 目标

构建一个面向展示和答辩的增强版 Web Demo：用户每回答一个问题，页面同步展示学习画像如何被确认、推断、补全或停止追问；最终方案生成后，再把 Markdown 方案拆成可视化学习路线图，并显示每个阶段使用了哪些画像依据。

第一版目标：

- 单次会话内展示动态学习画像，不接数据库，刷新即重置。
- 对话区具备加载状态和逐字输出效果，接近网页版 AI 助手体验。
- 画像面板展示已确认、模型推断、仍缺失、不再追问四类状态。
- 时序轨迹展示每轮问答带来的信息增益和下一问目标。
- 最终方案同时保留 Markdown 正文，并额外展示可视化路线图。
- 默认用产品语言展示，展开后可查看研究细节，例如槽位、证据、缺失项和 do-not-ask 约束。

## 非目标

第一版不做：

- 数据库、账号、多用户或长期记忆。
- 完整知识图谱、图数据库、课程知识点标准库。
- 多会话学习历史和真实掌握程度跟踪。
- 训练脚本、PPO/RFT reward、rollout 或 checkpoint 修改。
- 暴露模型真实思维链或内部推理过程。
- 把 Demo 的 Web 启动命令写入 `docs/gpu_commands_current.md`。

## 关键口径

界面中展示的“思考过程”应定义为可解释决策摘要，而不是模型真实 chain-of-thought。后端可以生成或整理如下内容：

```text
本轮识别到的信息
本轮推断出的画像状态
仍缺少的信息
哪些方向不应继续追问
下一轮问题目标
```

前端可以把这些内容展示为“分析中”“我了解到”“下一步我会确认”等产品化文案，但不要使用“模型思维链”“内部推理”等说法。

## 视觉方向

Visual thesis:

```text
一个克制、清晰、有状态感的学习画像工作台，重点不是装饰，而是让观众看到对话如何逐步变成个性化方案。
```

Content plan:

```text
1. 顶部状态栏：当前会话阶段、已收集信息数量、最终方案状态。
2. 左侧画像面板：六类画像字段和状态标签。
3. 中间对话区：流式输出、加载动画、输入框和最终 Markdown 方案。
4. 右侧时序轨迹：每轮信息增益、下一问目标、可展开研究细节。
5. 最终路线图：阶段节点、任务重点、个性化依据。
```

Interaction thesis:

```text
1. 用户发送后立即进入等待状态，显示轻量加载动画和“正在分析回答...”。
2. 系统回复采用逐字输出，先输出可解释摘要，再输出下一条问题或最终方案提示。
3. 每次画像更新时，相关字段短暂高亮；时序轨迹新增一个 turn 节点。
4. 最终方案生成后，路线图节点依次出现，并可展开查看对应画像依据。
```

## 页面结构

桌面布局采用三栏工作台：

```text
+--------------------------------------------------------------------------------+
| 顶部状态栏：动态学习画像 | 当前阶段 | 已确认 4/6 | 缺失 1 | 已准备生成方案       |
+----------------------+--------------------------------+------------------------+
| 左侧画像面板          | 中间对话区                     | 右侧时序解释轨迹        |
| - 学习目标            | user / assistant messages       | Turn 1 识别主题         |
| - 已有基础            | loading + typewriter response   | Turn 2 确认目标         |
| - 时间预算            | input composer                  | Turn 3 确认时间         |
| - 学习偏好            | final markdown answer           | Turn 4 不再追问技术方向 |
| - 约束/风险           |                                | expandable details      |
| - 输出偏好            |                                |                        |
+----------------------+--------------------------------+------------------------+
| 最终态追加：可视化路线图，按阶段展示任务、依据和检查点                       |
+--------------------------------------------------------------------------------+
```

移动端布局改为单列分段：

```text
顶部状态栏
对话区
画像摘要
时序轨迹
最终路线图
```

移动端不强制同时显示三栏，避免信息拥挤。画像和时序可以通过 tabs 切换。

## 动态学习画像

第一版固定六类画像字段：

```text
learning_goal       学习目标
prior_knowledge     已有基础
time_budget         时间预算
learning_preference 学习偏好
constraints         约束/风险
output_preference   输出偏好
```

每个字段包含：

```json
{
  "key": "learning_goal",
  "label": "学习目标",
  "status": "confirmed",
  "value": "希望未来从事 CV 相关工作",
  "evidence": "用户回答：我想以后从事相关工作",
  "updated_turn": 2
}
```

状态枚举：

```text
confirmed    用户明确确认
inferred     模型从上下文推断
missing      仍缺失
do_not_ask   不应继续追问
```

展示规则：

- `confirmed` 使用稳定强调样式，代表可以直接用于最终方案。
- `inferred` 使用次级强调样式，并标明“模型推断”。
- `missing` 使用低饱和提示样式，不制造错误感。
- `do_not_ask` 用于新手不知道方向、用户表示不了解、继续追问会造成负担的情况。

## 时序解释轨迹

每轮用户回答后，后端返回一个解释事件：

```json
{
  "turn": 3,
  "event_type": "profile_update",
  "title": "确认学习节奏",
  "summary": "用户表示每天大约可投入 1 小时，因此后续计划应采用轻量、连续的小任务。",
  "confirmed": ["time_budget"],
  "inferred": [],
  "missing": ["output_preference"],
  "do_not_ask": ["technical_subfield_choice"],
  "next_question_goal": "确认希望最终得到怎样的学习安排",
  "evidence_quotes": ["1h 左右"]
}
```

默认卡片只显示：

```text
Turn 3 确认学习节奏
已记录每天约 1 小时。下一步确认最终方案形式。
```

展开后显示：

```text
confirmed: time_budget
missing: output_preference
do_not_ask: technical_subfield_choice
evidence: "1h 左右"
```

这样同时满足产品体验和研究展示。

## 对话区体验

用户发送消息后：

1. 前端立即禁用输入，显示 `正在等待模型响应...`。
2. 如果后端返回耗时较长，保留已有 AbortController 超时逻辑。
3. 收到响应后，前端逐字输出 `assistant_explanation`。
4. 再逐字输出 `question` 或 `final_answer` 的开头。
5. 画像面板和时序轨迹同步更新。

响应内容拆分为：

```json
{
  "assistant_explanation": "我已记录你的目标偏就业，目前先确认可投入时间，而不是让你选择复杂技术方向。",
  "question": "你接下来一个月每天大概能投入多少时间？",
  "status": "asking"
}
```

若状态为 `ready`，中间区显示：

```text
信息已经足够，我会基于当前画像生成一份入门路线。
```

随后沿用现有自动 finalize 逻辑。

## 最终路线图

最终答案生成后，除了 Markdown 正文，还生成结构化路线图：

```json
{
  "roadmap": [
    {
      "stage": "阶段 1",
      "title": "建立 CV 直觉",
      "duration": "第 1 周",
      "tasks": ["看 2 个图像识别案例", "完成一次图片分类体验"],
      "rationale": ["用户零基础", "用户不了解技术方向"],
      "checkpoints": ["能说清 CV 常见任务类型"]
    }
  ]
}
```

展示规则：

- 路线图节点按时间从左到右或从上到下排列。
- 每个节点显示阶段名、时间、任务和检查点。
- “个性化依据”默认显示 1-2 条，更多依据可展开。
- 如果后端暂时无法稳定生成结构化路线图，前端回退为从 final answer 中抽取标题生成简单节点，Markdown 正文仍完整显示。

## 后端数据流

当前服务已经有 Planner 决策、信息面板和最终答案生成。增强版在不改训练代码的前提下扩展 Web API 响应：

```text
POST /api/start
  -> 初始化 DialogueState
  -> 返回第一条问题
  -> 返回初始 profile_summary 和 timeline

POST /api/answer
  -> 写入用户回答
  -> Planner 分析回答
  -> 更新 slot_states / do_not_ask / next_question_goal
  -> 生成 assistant_explanation
  -> 若未 ready，调用问题模型生成下一问
  -> 返回 profile_summary、timeline_event、timeline

POST /api/finalize
  -> 生成 Markdown final_answer
  -> 生成或抽取 roadmap
  -> 返回 final_answer、roadmap、final_profile_summary
```

建议响应 schema：

```json
{
  "status": "asking",
  "message": "你接下来一个月每天大概能投入多少时间？",
  "assistant_explanation": "我已记录你的目标偏就业，目前先确认可投入时间。",
  "info_summary": [],
  "timeline_event": {},
  "timeline": [],
  "roadmap": null,
  "final_answer": null
}
```

## 组件边界

后端建议新增或整理以下边界：

```text
learning_web/explainers.py
  - build_explanation_event()
  - build_assistant_explanation()
  - normalize_profile_status()

learning_web/roadmap.py
  - build_roadmap_prompt()
  - parse_roadmap_json()
  - fallback_extract_roadmap()

learning_web/service.py
  - 继续负责会话编排
  - 调用 explainer 和 roadmap helper
```

前端建议按区域组织函数，不引入复杂框架：

```text
learning_web/static/app.js
  - renderInfoSummary()
  - renderTimeline()
  - renderRoadmap()
  - typeAssistantText()
  - setBusyState()

learning_web/static/styles.css
  - workspace layout
  - profile status styles
  - timeline styles
  - roadmap styles
  - reduced-motion fallback
```

## 错误处理和回退

必须保证增强展示失败时不影响主流程：

- Planner JSON 解析失败：保留原问答流程，解释事件显示“本轮已记录回答，结构化分析暂不可用”。
- 路线图 JSON 解析失败：显示 Markdown final answer，并使用 fallback 抽取阶段标题。
- 逐字输出被用户重置打断：停止当前动画，清空本轮 pending 状态。
- 后端超时或断开：沿用现有错误提示，输入框恢复可用。
- 用户刷新页面：状态重置，这是第一版预期行为。

## 测试计划

单元测试：

- `test_learning_web_explainers.py`
  - confirmed / inferred / missing / do_not_ask 状态归一化。
  - timeline event 生成。
  - 不泄露真实思维链字段。
- `test_learning_web_roadmap.py`
  - roadmap JSON 解析。
  - malformed JSON fallback。
  - final answer 标题抽取。
- 更新 `test_learning_web_service.py`
  - `/api/start` 和 `/api/answer` 返回 timeline/info_summary。
  - beginner 不知道方向时出现 do_not_ask。
  - ready/finalize 后返回 roadmap。
- 更新 `test_learning_web_static_ui.py`
  - 前端源码包含 typewriter、timeline、roadmap、duplicate-submit guard。

功能 smoke：

```text
Mock mode:
1. 输入“我想学 CV”
2. 回答“想以后从事相关工作”
3. 回答“每天 1h 左右”
4. 回答“不知道技术方向”
5. 验证状态进入 ready 或 finalize
6. 验证页面存在画像状态、时序轨迹和路线图
```

Playwright 验证：

- 桌面 1600x900：三栏布局无重叠，画像和时序均可读。
- 移动 390x844：单列/tabs 布局可操作，输入框不被遮挡。
- 流式输出期间：输入框禁用，加载状态可见。
- final 状态：Markdown 正文和路线图都可见。
- 快速双击发送：不会产生重复请求。

## 验收标准

第一版完成后应满足：

- 用户能在一个页面完成学习需求输入、澄清问答、画像更新和最终方案生成。
- 每轮问答后，至少一个区域能体现画像状态变化或解释事件更新。
- 解释内容是安全摘要，不包含真实内部推理或英文思维过程。
- 最终方案能展示为 Markdown 正文和路线图两种形式。
- 刷新页面后会话重置，不依赖任何数据库。
- Web Demo 启动方式仍为：

```bash
bash learning_web/run_gpu_web_demo_with_planner.sh
```

- PPO/RFT 训练命令文件保持 idle，不因 Web Demo 功能改变。

## 后续可选扩展

第一版稳定后再考虑：

- 多会话本地 JSON 存档。
- 用户手动修正画像字段。
- 从最终计划反向生成 checklist，并让用户勾选完成情况。
- 将路线图节点映射到轻量知识点标签。
- 用离线评测比较“有画像可视化解释”和“普通聊天界面”的用户理解效果。
