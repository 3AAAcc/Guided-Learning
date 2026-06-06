from __future__ import annotations

from learning_web.dialogue_state import DialogueState, DialogueTurn


CORE_INFO_CATEGORIES = (
    "学习者背景/身份",
    "已有基础",
    "学习目标",
    "可投入时间",
    "学习限制",
    "学习偏好",
    "输出形式",
    "方案粒度",
    "评价/自测标准",
)


def format_history(history: list[DialogueTurn]) -> str:
    if not history:
        return "无"
    lines: list[str] = []
    for index, turn in enumerate(history, start=1):
        lines.append(f"第{index}轮 Assistant 问：{turn.question}")
        lines.append(f"第{index}轮 User 答：{turn.answer}")
    return "\n".join(lines)


def _format_readiness_guidance(state: DialogueState) -> str:
    readiness = state.readiness if isinstance(state.readiness, dict) else None
    if not readiness:
        return "无"
    reason = str(readiness.get("reason", "")).strip() or "未提供原因"
    missing = readiness.get("missing", [])
    if not isinstance(missing, list):
        missing = []
    missing_text = "、".join(str(item).strip() for item in missing if str(item).strip()) or "无"
    return f"原因：{reason}\n仍缺信息：{missing_text}"


def _format_schema_fields(state: DialogueState) -> str:
    schema = state.info_schema if isinstance(state.info_schema, list) else []
    if not schema:
        if getattr(state, "mode", "education_plan") == "education_plan":
            return "、".join(CORE_INFO_CATEGORIES)
        return "由当前请求类型判断最关键的 4-6 个信息缺口"
    lines: list[str] = []
    for item in schema:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label", "")).strip()
        desc = str(item.get("description", "")).strip()
        if label and desc:
            lines.append(f"- {label}：{desc}")
        elif label:
            lines.append(f"- {label}")
    return "\n".join(lines) or "由当前请求类型判断最关键的 4-6 个信息缺口"

def _format_slot_states(state: DialogueState) -> str:
    slot_states = getattr(state, "slot_states", {})
    if not isinstance(slot_states, dict) or not slot_states:
        return "无"
    lines: list[str] = []
    for slot, info in slot_states.items():
        if not isinstance(info, dict):
            continue
        status = str(info.get("status", "")).strip() or "unknown"
        value = str(info.get("value", "")).strip() or "未记录具体值"
        reason = str(info.get("reason", "")).strip()
        suffix = f"；依据：{reason}" if reason else ""
        lines.append(f"- {slot}：{status}；{value}{suffix}")
    return "\n".join(lines) or "无"


def _format_do_not_ask(state: DialogueState) -> str:
    items = getattr(state, "do_not_ask", [])
    if not isinstance(items, list) or not items:
        return "无"
    return "\n".join(f"- {str(item).strip()}" for item in items if str(item).strip()) or "无"


def build_planner_prompt(state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> str:
    mode = getattr(state, "mode", "education_plan")
    task_label = getattr(state, "task_label", "学习规划")
    final_output = getattr(state, "final_output_label", "个性化学习方案")
    fields = _format_schema_fields(state)
    slot_states = _format_slot_states(state)
    do_not_ask = _format_do_not_ask(state)
    route_note = (
        "教育类：可以使用目标、基础、时间、限制、偏好、输出形式这套信息体系，但必须根据用户回答动态跳过不适合的问题。"
        if mode == "education_plan"
        else "通用类：不要套用学习字段，按当前请求类型动态判断要收集的信息。"
    )
    return f'''你是个性化助手的强模型对话规划器。你不直接对用户说话，只负责判断状态、抽取信息、规划下一步。

当前请求类型：{task_label}
最终输出类型：{final_output}
模式：{mode}
当前已完成澄清轮数：{state.turn_count}
{route_note}

用户原始需求：{state.user_input}

已有对话：
{format_history(state.history)}

建议关注的信息字段：
{fields}

当前已收集/已推断槽位：
{slot_states}

当前禁止再问：
{do_not_ask}

决策原则：
1. 对用户每一句话先做信息抽取。即使用户答非所问，只要包含有效约束，也要记录为 slot_updates 或 inferred_updates。
2. 不要重复追问已经回答过、已经隐含回答过、或用户明确表示不知道的问题。
3. 如果用户是新手、零基础、小白，且说不知道方向/成果/能力等级，把这些视为画像信息；不要继续问专业方向、具体项目成果、解决什么实际问题、能力等级。
4. 对新手优先规划入门探索路径；如还要问，只问时间、设备环境、是否愿意从低门槛小练习开始这类能直接回答的问题。
5. 不要问用户希望先从哪些基础概念或技术概念开始；这些应由助手替新手选择合理的入门起点。
6. 如果已知道目标/用途、期限或进展期待、每天/每周可投入时间，并且用户表示不了解领域，当前轮数达到 4 时应 ready。
7. 当前轮数少于 {min_turns} 时，一般继续问一个关键问题；但如果继续问会重复或用户已经明显无法回答，可以 ready。
8. 当前轮数达到 {max_turns} 时必须 ready。
9. 非学习请求要优雅处理通用个性化需求；不要硬追教育字段。
10. 如果请求或回答进入不适合继续协助的范围，next_action 用 stop，并给出简短 message。

只输出严格 JSON，不要 Markdown，不要解释。JSON 中所有字符串值必须使用简体中文；CV、Python、OpenCV 这类英文缩写或专有名词可以保留。字段如下：
{{
  "route": "education_plan 或 general_adaptive",
  "slot_updates": [{{"slot": "已有基础", "status": "collected", "value": "新手", "source": "用户说自己是小白", "reason": "明确回答基础"}}],
  "inferred_updates": [{{"slot": "学习阶段", "status": "inferred", "value": "需要入门探索", "source": "多次不知道方向", "reason": "用户缺少领域概念"}}],
  "do_not_ask": ["不要再问专业方向或具体项目成果"],
  "next_action": "ask | ready | stop",
  "next_question_goal": "如果 next_action=ask，用一句话描述下一问的目的，不要直接写完整问题",
  "question_style": "自然、简短、用户能直接回答",
  "ready_reason": "如果 next_action=ready，说明为什么足够",
  "stop_reason": "如果 next_action=stop，说明停止原因",
  "message": "如果 next_action=stop，给用户看的简短回复",
  "missing": ["仍缺的信息槽位"],
  "final_plan_mode": "normal | beginner_exploration | general"
}}
'''


def build_adaptive_schema_prompt(user_input: str) -> str:
    return f"""你是一个通用个性化助手的信息结构设计器。
请根据用户请求判断要完成这个请求前最需要收集哪些信息。

用户请求：{user_input}

要求：
1. 不要套用学习规划字段，除非用户请求本身就是学习/教育。
2. 生成 4-6 个用户能直接回答的信息字段。
3. 字段名要短，适合显示在左侧“已收集信息”面板。
4. 只输出 JSON，不要 Markdown，不要解释。
5. JSON 中所有字段名、标签、描述和值必须使用简体中文；必要英文缩写或专有名词可以保留。

格式：
{{
  "task_label": "旅行规划",
  "final_output_label": "个性化旅行方案",
  "fields": [
    {{"key": "destination", "label": "目的地", "description": "想去哪里或备选地点"}},
    {{"key": "time", "label": "时间", "description": "日期、天数或时间范围"}}
  ]
}}
"""


def build_question_prompt(state: DialogueState, max_turns: int = 5) -> str:
    readiness_guidance = _format_readiness_guidance(state)
    fields = _format_schema_fields(state)
    mode = getattr(state, "mode", "education_plan")
    task_label = getattr(state, "task_label", "学习规划")
    mode_note = (
        "这是学习/教育类请求，可以围绕目标、基础、时间、限制和输出偏好自然追问。"
        if mode == "education_plan"
        else "这是通用个性化请求，不要强行套用学习规划措辞，要按当前请求类型追问。"
    )
    return f"""你是一个自然、克制的主动信息收集助手。你的任务不是填表，而是在对话里顺着用户的话补一个真正有用的信息缺口。

当前请求类型：{task_label}
{mode_note}

用户原始需求：{state.user_input}

已有对话：
{format_history(state.history)}

上一轮信息完整性判断：
{readiness_guidance}
如果上面列出仍缺信息，优先围绕这些缺口自然追问，但不要机械复述字段名。

建议关注的信息字段：
{fields}

Planner 给出的下一问目标：
{getattr(state, "next_question_goal", "") or "无"}

Planner 已收集/已推断的信息：
{_format_slot_states(state)}

Planner 禁止再问：
{_format_do_not_ask(state)}

要求：
1. 必须使用简体中文，只输出一个自然的追问，不要加编号、解释或候选清单。
2. 承接用户上一句话来问，像真实助手在继续聊天。
3. 避免像表单一样逐项盘问，例如少用“请问你的……是什么”。
4. 用户说不知道、不清楚或看不懂选项时，这本身就是有效信息；说明用户需要入门探索型方案。
5. 对新手，不要继续要求新手选择专业方向、项目成果或能力等级，也不要问“想解决什么实际问题”。
6. 不要问用户希望先从哪些基础概念或技术概念开始；如果缺基础概念，由助手替新手选择合理的入门起点。
7. 如果用户已经表示不了解方向，最多只补问时间、设备/环境、是否愿意做小练习这类能回答的现实约束。
8. 如果已经有目标/用途、期限或进展期待、时间投入、基础水平，就不要再追问，应该让上层进入方案生成。
9. 不要输出最终方案，也不要提前给建议。
10. 不要重复询问用户已经回答过的内容。
11. 问题要简短，通常一句话即可。
12. 当前最多允许 {max_turns} 轮澄清；如果信息已经比较充分，也只问一个最关键的问题。
"""


def build_readiness_prompt(state: DialogueState, min_turns: int = 1, max_turns: int = 10) -> str:
    task_label = getattr(state, "task_label", "学习规划")
    final_output = getattr(state, "final_output_label", "个性化学习方案")
    fields = _format_schema_fields(state)
    return f"""你是个性化助手的对话状态判断器。
请判断当前信息是否已经足够生成一份有用、具体、可执行的{final_output}。

当前请求类型：{task_label}
用户原始需求：{state.user_input}

建议关注的信息字段：
{fields}

已有澄清对话：
{format_history(state.history)}

判断原则：
1. 当前澄清轮数少于 {min_turns} 时，除非用户原始需求已经非常完整，否则 ready 应为 false。
2. 当前澄清轮数达到 {max_turns} 时，ready 应为 true，避免无限追问。
3. 如果已经知道完成该请求所需的核心信息中的大部分，ready 可以为 true。
4. 如果只缺少边缘信息，不要继续追问，ready 应为 true。
5. 如果继续追问会明显重复，ready 应为 true。
6. 如果用户是新手，并且已经表示“不知道/不清楚/不了解方向或成果”，这不是信息缺失，而是画像信息；不要继续追问专业方向，ready 应为 true。
7. 如果已知道目标/用途、期限或进展期待、每天/每周可投入时间，并且用户表示不了解领域，ready 应为 true。
8. 不要把“基础概念/技术概念选择”当作必须向新手追问的信息；应由最终方案直接安排入门起点。

只输出 JSON，不要输出 Markdown，不要解释。JSON 中 reason 和 missing 必须使用简体中文。格式如下：
{{"ready": true, "reason": "信息已经足够生成方案。", "missing": []}}
或：
{{"ready": false, "reason": "还缺少每周可投入时间。", "missing": ["可投入时间"]}}
"""


def build_final_answer_prompt(state: DialogueState) -> str:
    mode = getattr(state, "mode", "education_plan")
    final_output = getattr(state, "final_output_label", "个性化学习方案")
    task_label = getattr(state, "task_label", "学习规划")
    if mode == "education_plan":
        structure = """请输出最终的个性化学习方案，至少包含：
1. 学习目标和适用对象判断。
2. 阶段安排。
3. 时间或节奏建议。
4. 练习、项目或任务。
5. 检查/自测方式。
6. 根据用户限制和偏好的适配说明。
7. 如果用户是新手且不知道方向或成果，请不要批评或继续要求选择；直接设计入门探索路径，用低门槛样例帮助用户认识方向。"""
    else:
        structure = f"""请输出最终的{final_output}，不要写成学习方案。
结构应贴合“{task_label}”本身，至少包含：
1. 对用户目标和关键约束的理解。
2. 分阶段或分步骤安排。
3. 具体建议、取舍和注意事项。
4. 可执行清单或下一步行动。"""
    return f"""你是一名严谨的中文个性化方案助手。请根据用户原始需求和已经收集到的澄清信息，生成最终的{final_output}。
必须全程使用简体中文；不要输出英文段落、英文标题或英文解释。英文缩写或专有名词可以保留，例如 CV、Python、OpenCV，但需要用中文解释。
不要输出思考过程、分析过程、草稿、推理步骤、角色分析、约束分析或元说明；不要出现 “thinking process”、“Analyze User Input”、“Role”、“Constraint” 等内容。
只能使用用户原始需求和澄清对话中已经明示的信息；不要假设未出现的信息。

当前请求类型：{task_label}
用户原始需求：{state.user_input}

已收集的澄清信息：
{format_history(state.history)}

{structure}

请直接输出最终方案正文，不要继续提问，不要解释你如何制定方案，不要展示任何中间思考。最终输出必须是简体中文。
"""
