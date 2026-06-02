#!/usr/bin/env python3
"""Generate the first-stage education DOLOMITES-style task dataset.

The default `local` mode is deterministic and requires no network access.
The `llm` mode is intentionally provider-neutral: fill a copied API config
for DeepSeek, Qwen, or another OpenAI-compatible chat-completions service.
"""

from __future__ import annotations

import argparse
import http.client
import json
import random
import socket
import time
from collections import Counter
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


SEED = 20260523

TASK_COUNTS = {
    "skill_learning": 200,
    "exam_preparation": 100,
    "project_based": 100,
    "diagnosis_remediation": 100,
}

PROFILE_KEYS = [
    "learner_background",
    "prior_knowledge",
    "learning_goal",
    "time_budget",
    "constraints",
    "learning_preference",
    "assessment_context",
]

SPLIT_COUNTS_BY_TYPE = {
    "skill_learning": {"train": 160, "dev": 20, "test": 20},
    "exam_preparation": {"train": 80, "dev": 10, "test": 10},
    "project_based": {"train": 80, "dev": 10, "test": 10},
    "diagnosis_remediation": {"train": 80, "dev": 10, "test": 10},
}

DIFFICULTIES = ["beginner", "intermediate", "advanced"]

DOMAIN_POOLS = {
    "skill_learning": [
        "programming",
        "mathematics",
        "english",
        "machine_learning",
        "statistics",
        "academic_writing",
        "data_analysis",
        "public_speaking",
        "physics",
        "economics",
        "chinese_writing",
        "research_methods",
    ],
    "exam_preparation": [
        "cet4",
        "cet6",
        "postgraduate_math",
        "postgraduate_english",
        "final_exam",
        "ielts",
        "toefl",
        "computer_rank_exam",
        "teacher_certification",
        "civil_service_exam",
    ],
    "project_based": [
        "web_development",
        "nlp_project",
        "data_visualization",
        "recommendation_system",
        "course_project",
        "portfolio_project",
        "mobile_app",
        "research_replication",
        "database_project",
        "machine_learning_project",
    ],
    "diagnosis_remediation": [
        "calculus",
        "linear_algebra",
        "english_reading",
        "code_debugging",
        "algorithm_learning",
        "academic_writing",
        "listening_comprehension",
        "study_planning",
        "statistics",
        "physics_problem_solving",
    ],
}

DOMAIN_LABELS = {
    "programming": "Python 编程",
    "mathematics": "高等数学",
    "english": "英语",
    "machine_learning": "机器学习",
    "statistics": "统计学",
    "academic_writing": "学术写作",
    "data_analysis": "数据分析",
    "public_speaking": "公开表达",
    "physics": "大学物理",
    "economics": "经济学",
    "chinese_writing": "中文写作",
    "research_methods": "研究方法",
    "cet4": "大学英语四级",
    "cet6": "大学英语六级",
    "postgraduate_math": "考研数学",
    "postgraduate_english": "考研英语",
    "final_exam": "期末考试",
    "ielts": "雅思",
    "toefl": "托福",
    "computer_rank_exam": "计算机等级考试",
    "teacher_certification": "教师资格证",
    "civil_service_exam": "公务员考试",
    "web_development": "Web 应用开发",
    "nlp_project": "NLP 项目",
    "data_visualization": "数据可视化项目",
    "recommendation_system": "推荐系统项目",
    "course_project": "课程大作业",
    "portfolio_project": "作品集项目",
    "mobile_app": "移动应用项目",
    "research_replication": "论文复现实验",
    "database_project": "数据库项目",
    "machine_learning_project": "机器学习项目",
    "calculus": "高数",
    "linear_algebra": "线性代数",
    "english_reading": "英语阅读",
    "code_debugging": "代码调试",
    "algorithm_learning": "算法学习",
    "listening_comprehension": "听力理解",
    "study_planning": "学习规划",
    "physics_problem_solving": "物理题目分析",
}

DOMAIN_NORMALIZATION = {
    "数学": "mathematics",
    "数学辅导": "mathematics",
    "英语": "language_learning",
    "英语学习": "language_learning",
    "历史": "history",
    "物理": "physics",
    "化学": "chemistry",
    "编程": "programming",
    "编程入门": "programming",
    "艺术创作": "art",
    "科学实验": "science_experiment",
    "English": "language_learning",
    "math": "mathematics",
    "high_school_math": "mathematics",
    "english": "language_learning",
    "english_language": "language_learning",
    "english_learning": "language_learning",
    "foreign_language": "language_learning",
    "language": "language_learning",
    "arts": "art",
    "drawing": "art_drawing",
    "art_and_design": "design",
    "culinary": "cooking",
    "college_physics": "physics",
}

BACKGROUNDS = [
    "高一学生",
    "高三学生",
    "大一学生",
    "大二学生",
    "大三学生",
    "跨专业考研学生",
    "研一学生",
    "准备转码的在职学习者",
    "刚入职的新人",
    "自学能力较强的成人学习者",
    "基础一般但执行力不错的本科生",
    "时间紧张的在职学习者",
]

PRIOR_KNOWLEDGE = [
    "只了解少量基础概念",
    "学过入门内容但没有系统练习",
    "能听懂课堂讲解但独立做题困难",
    "有相邻学科基础但没有接触过该主题",
    "掌握零散知识点，缺少完整框架",
    "做过一些练习，但错误类型比较集中",
    "基础概念比较熟，但迁移到实际任务时不稳定",
    "以前学过一遍，现在遗忘较多",
]

TIME_BUDGETS = [
    "每天 30 分钟",
    "每天 1 小时",
    "每天 90 分钟",
    "每周 3 小时",
    "每周 5 小时",
    "每周 7 小时",
    "工作日晚上学习，周末可集中 3 小时",
    "只有碎片时间，平均每周 4 小时",
    "接下来 3 周可以高强度复习",
    "未来 10 周每周能安排两到三次学习",
]

CONSTRAINTS = [
    "容易在长篇理论材料中走神",
    "遇到难题时容易放弃",
    "没有稳定的学习环境",
    "经常拖延，复盘不够及时",
    "对考试压力比较敏感",
    "缺少同伴反馈",
    "不喜欢只看视频不动手",
    "基础漏洞多，直接刷题挫败感强",
    "表达能力弱，知道答案但写不清楚",
    "时间安排容易被课程和实习打断",
]

PREFERENCES = [
    "偏好项目式学习",
    "喜欢先看例子再总结规律",
    "希望用清单推进",
    "偏好短周期反馈",
    "喜欢图示和类比解释",
    "适合番茄钟式学习",
    "希望通过错题和复盘提升",
    "喜欢先做小任务再逐步加难",
    "更能接受苏格拉底式追问",
    "希望每一步都有可交付成果",
]

ASSESSMENT_CONTEXTS = {
    "skill_learning": [
        "希望能独立完成一个小作品",
        "需要在课程展示中说明学习成果",
        "想为后续进阶课程打基础",
        "希望能把知识应用到真实问题中",
    ],
    "exam_preparation": [
        "目标是在下一次考试中明显提分",
        "需要在有限时间内优先补齐高频薄弱点",
        "希望通过模考判断复习是否有效",
        "目标是达到申请或毕业要求的分数线",
    ],
    "project_based": [
        "需要按课程截止日期提交可演示成果",
        "希望项目能写进简历或作品集",
        "需要最终展示技术路线和结果分析",
        "希望项目过程能沉淀成报告或演示材料",
    ],
    "diagnosis_remediation": [
        "希望先找出卡住的真正原因",
        "需要把薄弱环节拆成可训练的小目标",
        "希望减少重复犯错",
        "需要恢复学习信心并建立稳定节奏",
    ],
}

OUTPUT_REQUIREMENTS = {
    "skill_learning": [
        "包含阶段性学习目标",
        "包含时间安排",
        "列出核心知识点",
        "设计练习任务",
        "给出资源建议",
        "包含复习机制",
        "说明难度适配方式",
        "设置进度检查点",
    ],
    "exam_preparation": [
        "包含诊断步骤",
        "明确目标分数或目标水平",
        "安排复习阶段",
        "区分高频考点",
        "设计刷题计划",
        "包含模考安排",
        "设计错题复盘方法",
        "说明临考调整策略",
    ],
    "project_based": [
        "拆分项目里程碑",
        "明确最终交付物",
        "列出必要前置知识",
        "建议技术路线",
        "安排实现步骤",
        "包含调试和风险处理",
        "设置验收标准",
        "说明展示或报告产出",
    ],
    "diagnosis_remediation": [
        "包含问题诊断方法",
        "分析可能原因",
        "设计针对性练习",
        "安排反馈循环",
        "设置短期改进目标",
        "包含复盘方式",
        "说明鼓励和动机维持方法",
        "提供进度监测指标",
    ],
}

INPUT_STYLES = {
    "skill_learning": [
        "我想学{subject}，但不知道该从哪儿开始。",
        "最近想把{subject}补起来，有没有适合我的学习路线？",
        "{subject}我一直断断续续学，感觉没形成体系，想重新规划一下。",
        "能不能帮我安排一个{subject}学习计划？我现在有点没头绪。",
        "我想认真学一下{subject}，希望别只是列一堆资料。",
    ],
    "exam_preparation": [
        "我准备考{subject}，现在有点慌，不知道怎么复习。",
        "{subject}快考试了，想要一个更靠谱的备考安排。",
        "能帮我规划一下{subject}复习吗？我怕自己抓不住重点。",
        "我想冲一下{subject}成绩，但现在复习很乱。",
        "{subject}备考时间不算多了，想知道该怎么取舍。",
    ],
    "project_based": [
        "我想做一个{subject}，但不知道怎么拆任务。",
        "课程要求做{subject}，我现在只知道大概方向。",
        "能不能帮我规划一个{subject}的学习和实现路线？",
        "我想把{subject}做得像样一点，不想只堆代码。",
        "{subject}这个项目我有兴趣，但不知道先学什么、先做什么。",
    ],
    "diagnosis_remediation": [
        "我在{subject}上总是卡住，想知道该怎么补。",
        "{subject}学得很吃力，感觉问题不只是刷题少。",
        "能帮我分析一下{subject}为什么一直提不上去吗？",
        "我想把{subject}的薄弱点补起来，但不知道怎么开始。",
        "{subject}越学越乱，想要一个能坚持下去的补弱计划。",
    ],
}

OPENING_PHRASES = [
    "",
    "最近有点焦虑，",
    "说实话我有点迷茫，",
    "我不太确定自己方法对不对，",
    "想趁这段时间认真处理一下，",
    "之前试过几次但没坚持住，",
]

CLOSING_PHRASES = [
    "",
    "最好能具体一点。",
    "希望计划不要太空。",
    "我想要能执行的安排。",
    "如果能分阶段就更好了。",
    "也想知道该先问清楚哪些信息。",
]

DUPLICATE_INPUT_VARIANTS = [
    "我现在主要想先理清路线。",
    "希望这个安排能更贴近真实学习情况。",
    "最好能帮我判断该先补哪里。",
    "我想先把最重要的步骤定下来。",
    "希望不要只是泛泛列资料。",
    "我更想要能执行的节奏。",
    "如果能分阶段会更好。",
    "我也想知道需要先问清哪些信息。",
    "最好能考虑到我可能坚持不稳定。",
    "我希望计划别太死板。",
    "我想先建立一个清楚的框架。",
    "希望能有检查进度的方法。",
    "我比较担心自己学着学着就乱了。",
    "最好能兼顾基础和练习。",
    "我想要一个现实一点的方案。",
]


def choose(rng: random.Random, values: list[str]) -> str:
    return values[rng.randrange(len(values))]


def build_split_sequence(task_type: str) -> list[str]:
    sequence: list[str] = []
    for split, count in SPLIT_COUNTS_BY_TYPE[task_type].items():
        sequence.extend([split] * count)
    return sequence


def build_record(record_id: int, task_type: str, split: str, rng: random.Random) -> dict[str, Any]:
    domain = choose(rng, DOMAIN_POOLS[task_type])
    subject = DOMAIN_LABELS[domain]
    difficulty = choose(rng, DIFFICULTIES)
    background = choose(rng, BACKGROUNDS)
    prior = choose(rng, PRIOR_KNOWLEDGE)
    time_budget = choose(rng, TIME_BUDGETS)
    constraint = choose(rng, CONSTRAINTS)
    preference = choose(rng, PREFERENCES)
    assessment = choose(rng, ASSESSMENT_CONTEXTS[task_type])
    selected_requirements = rng.sample(OUTPUT_REQUIREMENTS[task_type], 6)

    goal_templates = {
        "skill_learning": [
            f"在 6 到 10 周内建立{subject}的入门框架",
            f"能用{subject}完成一个可展示的小任务",
            f"为后续深入学习{subject}打下稳定基础",
        ],
        "exam_preparation": [
            f"在下一轮{subject}考试中稳定提升成绩",
            f"用剩余复习时间优先突破{subject}高频薄弱点",
            f"建立适合自己的{subject}模考和复盘节奏",
        ],
        "project_based": [
            f"完成一个可演示的{subject}",
            f"把{subject}推进到能写入作品集的程度",
            f"按截止日期提交结构完整的{subject}",
        ],
        "diagnosis_remediation": [
            f"找出{subject}长期卡住的原因并形成补弱计划",
            f"把{subject}薄弱点拆成可练习的小目标",
            f"恢复学习{subject}的信心并稳定提高正确率",
        ],
    }
    learning_goal = choose(rng, goal_templates[task_type])

    profile_fields = {
        "learner_background": background,
        "prior_knowledge": prior,
        "learning_goal": learning_goal,
        "time_budget": time_budget,
        "constraints": constraint,
        "learning_preference": preference,
        "assessment_context": assessment,
    }

    profile_items = list(profile_fields.values())
    rng.shuffle(profile_items)
    p = "；".join(profile_items) + "。"

    s = "输出应" + "、".join(selected_requirements) + "，并根据学习者的基础、时间预算和约束条件进行个性化调整。"

    objectives = {
        "skill_learning": f"为学习者制定个性化{subject}学习计划。",
        "exam_preparation": f"为学习者制定个性化{subject}备考方案。",
        "project_based": f"为学习者规划{subject}的学习与实施路径。",
        "diagnosis_remediation": f"为学习者诊断{subject}学习困难并制定补弱方案。",
    }

    i_template = choose(rng, INPUT_STYLES[task_type])
    opening = choose(rng, OPENING_PHRASES)
    closing = choose(rng, CLOSING_PHRASES)
    i = f"{opening}{i_template.format(subject=subject)}{closing}"

    return {
        "id": f"edu_{record_id:06d}",
        "task_type": task_type,
        "domain": domain,
        "difficulty": difficulty,
        "o": objectives[task_type],
        "i": i,
        "p": p,
        "s": s,
        "profile_fields": profile_fields,
        "output_requirements": selected_requirements,
        "metadata": {
            "language": "zh",
            "source": "synthetic",
            "split": split,
        },
    }


def generate_local_records() -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    records: list[dict[str, Any]] = []
    seen_inputs: set[str] = set()
    record_id = 1
    for task_type, count in TASK_COUNTS.items():
        splits = build_split_sequence(task_type)
        rng.shuffle(splits)
        for split in splits[:count]:
            for _ in range(100):
                record = build_record(record_id, task_type, split, rng)
                if record["i"] not in seen_inputs:
                    seen_inputs.add(record["i"])
                    records.append(record)
                    break
            else:
                raise RuntimeError(f"could not create a unique user input for {task_type}")
            record_id += 1
    return records


def build_llm_prompt(task_type: str, count: int, start_id: int) -> str:
    return f"""你要生成 {count} 条中文教育领域 DOLOMITES-style 数据。

每条数据必须是一个 JSON object，字段为：
id, task_type, domain, difficulty, o, i, p, s, profile_fields, output_requirements, metadata。

严格 schema：
- difficulty 只能是 "beginner", "intermediate", "advanced" 三者之一，不要输出中文难度，也不要输出 elementary。
- p 必须是中文字符串，不要输出 object，不要输出 array。
- s 必须是中文字符串，不要输出 object，不要输出 array。
- profile_fields 必须是 object，不能是 list。必须至少包含这些 key 中的 5 个：
  learner_background, prior_knowledge, learning_goal, time_budget, constraints, learning_preference, assessment_context。
- profile_fields 的每个 value 必须是中文字符串，并且必须能在 p 中找到相同文字。
- output_requirements 必须是中文字符串数组，至少 5 条。
- output_requirements 的每条内容必须能在 s 中找到相同或几乎相同的文字。
- metadata 必须包含 language, source, split。split 先填 train。

要求：
- id 从 edu_{start_id:06d} 开始递增。
- task_type 固定为 {task_type}。
- i 是用户显式请求，必须自然、多样、口语化，不能泄露完整 p 或完整 s。
- p 是隐藏学习者画像，至少覆盖 5 个画像维度。
- s 是隐藏输出规范。
- profile_fields 必须和 p 一致。
- output_requirements 必须和 s 一致，至少 5 条。
- metadata.language 为 zh，metadata.source 为 synthetic。
- 只输出 JSON array，不要输出 Markdown，不要解释。

单条格式示例：
{{
  "id": "edu_{start_id:06d}",
  "task_type": "{task_type}",
  "domain": "programming",
  "difficulty": "beginner",
  "o": "为学习者制定个性化 Python 入门学习计划。",
  "i": "我想学 Python，但不知道从哪里开始，能不能帮我规划一下？",
  "p": "大一学生；只学过一点 C 语言；目标是在 8 周内完成数据分析课程项目；每周可学习 6 小时；容易在纯语法学习中失去兴趣；偏好项目式学习。",
  "s": "输出应包含阶段性学习目标、每周学习安排、核心知识点、练习任务、项目建议和进度检查点。",
  "profile_fields": {{
    "learner_background": "大一学生",
    "prior_knowledge": "只学过一点 C 语言",
    "learning_goal": "目标是在 8 周内完成数据分析课程项目",
    "time_budget": "每周可学习 6 小时",
    "constraints": "容易在纯语法学习中失去兴趣",
    "learning_preference": "偏好项目式学习"
  }},
  "output_requirements": [
    "包含阶段性学习目标",
    "包含每周学习安排",
    "包含核心知识点",
    "包含练习任务",
    "包含项目建议",
    "包含进度检查点"
  ],
  "metadata": {{"language": "zh", "source": "synthetic", "split": "train"}}
}}
"""


TASK_TYPE_BOUNDARIES = {
    "exam_preparation": (
        "必须是考试/测评/证书/升学/竞赛备考场景。"
        "o/i/p/s 中至少要明确考试、备考、复习、模考、目标分数、考试日期、证书或竞赛之一。"
        "不能写成普通技能学习计划。"
    ),
    "project_based": (
        "必须是项目驱动学习场景。"
        "o/i/p/s 中必须明确一个可交付产出，例如成果、作品、交付物、原型、系统、工具、网站、小程序、应用、可视化、实验报告、展板、展览、演示视频、研究报告或课程大作业。"
        "不能只写“项目计划”四个字，必须说明学习者最终要做出什么东西，以及项目里程碑或验收方式。"
        "不能写成普通复习计划或泛泛学习路线。"
    ),
    "diagnosis_remediation": (
        "必须是学习诊断/补弱/补救场景。"
        "o/i/p/s 中至少要明确薄弱点、知识漏洞、卡住、跟不上、错误类型、诊断、补救、补弱或针对性提升之一。"
        "不能写成普通入门学习计划。"
    ),
}


def build_repair_prompt(record: dict[str, Any]) -> str:
    task_type = record["task_type"]
    boundary = TASK_TYPE_BOUNDARIES.get(task_type, "保持 task_type 语义一致。")
    return f"""请修复下面这条教育数据集样本，使它严格符合 task_type={task_type} 的语义边界。

语义边界：
{boundary}

修复要求：
- 保持 id、task_type、metadata 不变。
- domain 必须是英文 snake_case slug。
- difficulty 只能是 beginner/intermediate/advanced。
- o/i/p/s/profile_fields/output_requirements 必须整体重写为同一个合理教育场景。
- i 必须是自然、口语化、信息不完整的用户请求，不能泄露完整 p 或 s。
- p 必须是中文字符串，至少覆盖学习者背景、已有基础、目标、时间、约束、偏好中的 5 个维度。
- profile_fields 必须是 object，每个 value 必须逐字出现在 p 中。
- s 必须是中文字符串，描述高质量输出规范。
- output_requirements 必须至少 5 条，每条必须能在 s 中找到相同文字。
- 只输出一个 JSON object，不要 Markdown，不要解释。

原始样本：
{json.dumps(record, ensure_ascii=False, indent=2)}
"""


def load_api_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    required = ["base_url", "api_key", "model"]
    missing = [key for key in required if not str(config.get(key, "")).strip()]
    if missing:
        raise ValueError(
            f"API config is missing {missing}. Copy config/api_config.example.json, "
            "fill your provider endpoint, key, and model, then rerun --mode llm."
        )
    return config


def call_chat_completions(config: dict[str, Any], prompt: str) -> str:
    """Call an OpenAI-compatible chat-completions API with stdlib urllib."""
    payload = {
        "model": config["model"],
        "messages": [
            {"role": "system", "content": "你是严格的数据集生成器，只输出可解析 JSON。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": config.get("temperature", 0.9),
        "max_tokens": config.get("max_tokens", 4096),
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        config["base_url"],
        data=data,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config['api_key']}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=int(config.get("timeout_seconds", 60))) as response:
            raw = response.read().decode("utf-8")
    except (urllib.error.URLError, http.client.IncompleteRead, socket.timeout) as exc:
        raise RuntimeError(f"LLM API request failed: {exc}") from exc

    body = json.loads(raw)
    try:
        return body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(f"Unexpected API response shape: {body}") from exc


def parse_llm_records(text: str) -> list[dict[str, Any]]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    records = json.loads(stripped)
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("LLM output must be a JSON array of objects")
    return records


def parse_llm_record(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = [line for line in stripped.splitlines() if not line.strip().startswith("```")]
        stripped = "\n".join(lines).strip()
    record = json.loads(stripped)
    if not isinstance(record, dict):
        raise ValueError("LLM repair output must be a JSON object")
    return record


def split_clauses(text: str) -> list[str]:
    normalized = (
        text.replace("；", "。")
        .replace("，", "。")
        .replace("、", "。")
        .replace("\n", "。")
    )
    return [part.strip(" 。;；") for part in normalized.split("。") if part.strip(" 。;；")]


def stringify_field(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return "；".join(str(item).strip() for item in value.values() if str(item).strip()) + "。"
    if isinstance(value, list):
        return "；".join(str(item).strip() for item in value if str(item).strip()) + "。"
    return str(value).strip()


def normalize_record(record: dict[str, Any], task_type: str, record_id: int) -> dict[str, Any]:
    record = dict(record)
    record["id"] = f"edu_{record_id:06d}"
    record["task_type"] = task_type
    domain = str(record.get("domain", "")).strip()
    record["domain"] = DOMAIN_NORMALIZATION.get(domain, domain).strip().lower().replace(" ", "_")
    record["difficulty"] = {
        "初级": "beginner",
        "入门": "beginner",
        "elementary": "beginner",
        "easy": "beginner",
        "中级": "intermediate",
        "medium": "intermediate",
        "高级": "advanced",
        "困难": "advanced",
        "hard": "advanced",
    }.get(str(record.get("difficulty", "")).strip(), record.get("difficulty", "beginner"))
    if record["difficulty"] not in DIFFICULTIES:
        record["difficulty"] = "beginner"

    p_source = record.get("p", "")
    s_source = record.get("s", "")
    record["p"] = stringify_field(p_source)
    record["s"] = stringify_field(s_source)

    profile_fields = record.get("profile_fields")
    if isinstance(profile_fields, dict):
        normalized_profile = {
            str(key): stringify_field(value).rstrip("。")
            for key, value in profile_fields.items()
            if stringify_field(value).rstrip("。")
        }
    elif isinstance(p_source, dict):
        normalized_profile = {
            str(key): stringify_field(value).rstrip("。")
            for key, value in p_source.items()
            if stringify_field(value).rstrip("。")
        }
    else:
        clauses = split_clauses(record["p"])
        normalized_profile = {
            PROFILE_KEYS[index]: value
            for index, value in enumerate(clauses[: len(PROFILE_KEYS)])
        }
    record["profile_fields"] = normalized_profile

    s_clauses = split_clauses(record["s"])
    output_requirements = record.get("output_requirements")
    if len(s_clauses) >= 5:
        requirements = s_clauses
    elif isinstance(output_requirements, list):
        requirements = [stringify_field(item).rstrip("。") for item in output_requirements]
    elif isinstance(s_source, dict):
        requirements = [stringify_field(value).rstrip("。") for value in s_source.values()]
    else:
        requirements = s_clauses
    record["output_requirements"] = [item for item in requirements if item][:8]

    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
    metadata["language"] = "zh"
    metadata["source"] = "synthetic"
    metadata.setdefault("split", "train")
    record["metadata"] = metadata
    return record


def generate_llm_records(config_path: Path, batch_size: int, sleep_seconds: float) -> list[dict[str, Any]]:
    config = load_api_config(config_path)
    records: list[dict[str, Any]] = []
    start_id = 1
    for task_type, total in TASK_COUNTS.items():
        remaining = total
        while remaining > 0:
            count = min(batch_size, remaining)
            prompt = build_llm_prompt(task_type, count, start_id)
            content = call_chat_completions(config, prompt)
            batch = parse_llm_records(content)
            if len(batch) < count:
                raise ValueError(f"Expected {count} records for {task_type}, got {len(batch)}")
            if len(batch) > count:
                print(f"received {len(batch)} records, keeping first {count}", flush=True)
                batch = batch[:count]
            records.extend(
                normalize_record(record, task_type, start_id + offset)
                for offset, record in enumerate(batch)
            )
            start_id += count
            remaining -= count
            if sleep_seconds:
                time.sleep(sleep_seconds)
    return records


def generate_llm_records_limited(
    config_path: Path,
    batch_size: int,
    sleep_seconds: float,
    max_records: int,
    checkpoint_output: Path | None = None,
    initial_records: list[dict[str, Any]] | None = None,
    retries: int = 2,
) -> list[dict[str, Any]]:
    config = load_api_config(config_path)
    records: list[dict[str, Any]] = list(initial_records or [])
    start_id = len(records) + 1
    existing_counts = Counter(record.get("task_type") for record in records)
    for task_type, total in TASK_COUNTS.items():
        remaining_for_type = max(0, total - existing_counts.get(task_type, 0))
        remaining = min(remaining_for_type, max_records - len(records))
        while remaining > 0:
            count = min(batch_size, remaining)
            print(f"requesting {count} {task_type} records starting at edu_{start_id:06d}", flush=True)
            prompt = build_llm_prompt(task_type, count, start_id)
            last_error: Exception | None = None
            for attempt in range(1, retries + 2):
                try:
                    content = call_chat_completions(config, prompt)
                    break
                except (RuntimeError, socket.timeout, http.client.IncompleteRead) as exc:
                    last_error = exc
                    print(f"timeout on attempt {attempt}; retrying", flush=True)
                    time.sleep(min(5 * attempt, 20))
            else:
                raise RuntimeError("LLM API request timed out while reading response") from last_error
            batch = parse_llm_records(content)
            if len(batch) < count:
                raise ValueError(f"Expected {count} records for {task_type}, got {len(batch)}")
            if len(batch) > count:
                print(f"received {len(batch)} records, keeping first {count}", flush=True)
                batch = batch[:count]
            records.extend(
                normalize_record(record, task_type, start_id + offset)
                for offset, record in enumerate(batch)
            )
            print(f"received {len(records)} records total", flush=True)
            if checkpoint_output is not None:
                write_jsonl(records, checkpoint_output)
            start_id += count
            remaining -= count
            if sleep_seconds:
                time.sleep(sleep_seconds)
        if len(records) >= max_records:
            break
    return records


def repair_records_with_llm(
    records: list[dict[str, Any]],
    suspicious_ids: set[str],
    config_path: Path,
    checkpoint_output: Path,
    sleep_seconds: float,
    retries: int,
) -> list[dict[str, Any]]:
    config = load_api_config(config_path)
    repaired: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if record["id"] not in suspicious_ids:
            repaired.append(record)
            continue

        print(f"repairing {record['id']} ({record['task_type']})", flush=True)
        prompt = build_repair_prompt(record)
        last_error: Exception | None = None
        for attempt in range(1, retries + 2):
            try:
                content = call_chat_completions(config, prompt)
                fixed = parse_llm_record(content)
                fixed["id"] = record["id"]
                fixed["task_type"] = record["task_type"]
                fixed["metadata"] = record["metadata"]
                fixed = normalize_record(fixed, record["task_type"], int(record["id"].split("_")[1]))
                repaired.append(fixed)
                break
            except Exception as exc:
                last_error = exc
                print(f"repair attempt {attempt} failed for {record['id']}: {exc}", flush=True)
                time.sleep(min(5 * attempt, 20))
        else:
            raise RuntimeError(f"failed to repair {record['id']}") from last_error

        write_jsonl(repair_records(repaired + records[index:]), checkpoint_output)
        if sleep_seconds:
            time.sleep(sleep_seconds)
    return repair_records(repaired)


def assign_splits(records: list[dict[str, Any]]) -> None:
    counters = {task_type: build_split_sequence(task_type) for task_type in TASK_COUNTS}
    for record in records:
        task_type = record["task_type"]
        split = counters[task_type].pop(0)
        metadata = record.setdefault("metadata", {})
        metadata["language"] = "zh"
        metadata["source"] = "synthetic"
        metadata["split"] = split


def repair_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen_inputs: dict[str, int] = {}
    for record in records:
        domain = str(record.get("domain", "")).strip()
        record["domain"] = DOMAIN_NORMALIZATION.get(domain, domain).strip().lower().replace(" ", "_")

        profile_fields = record.get("profile_fields")
        p_text = stringify_field(record.get("p", "")).rstrip("。")
        if isinstance(profile_fields, dict):
            missing_values = [
                stringify_field(value).rstrip("。")
                for value in profile_fields.values()
                if stringify_field(value).rstrip("。") and stringify_field(value).rstrip("。") not in p_text
            ]
            if missing_values:
                p_text = "；".join([p_text] + missing_values)
                record["p"] = p_text + "。"

        current_input = stringify_field(record.get("i", "")).rstrip("。")
        original_input = current_input
        duplicate_index = seen_inputs.get(original_input, 0)
        if duplicate_index:
            variant = DUPLICATE_INPUT_VARIANTS[(duplicate_index - 1) % len(DUPLICATE_INPUT_VARIANTS)]
            current_input = f"{current_input} {variant}"
            record["i"] = current_input
        seen_inputs[original_input] = duplicate_index + 1
    return records


def write_jsonl(records: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_existing_records(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate data/tasks.jsonl")
    parser.add_argument("--output", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--mode", choices=["local", "llm", "repair"], default="local")
    parser.add_argument("--api-config", type=Path, default=Path("config/api_config.json"))
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--max-records", type=int, default=500)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--input", type=Path, default=Path("data/tasks.jsonl"))
    parser.add_argument("--ids-file", type=Path, default=Path("data/suspicious_ids.txt"))
    args = parser.parse_args()

    if args.mode == "local":
        records = generate_local_records()
    elif args.mode == "llm":
        initial_records = load_existing_records(args.output) if args.resume and args.output.exists() else []
        records = generate_llm_records_limited(
            args.api_config,
            args.batch_size,
            args.sleep_seconds,
            args.max_records,
            args.output,
            initial_records,
            args.retries,
        )
        if args.max_records == 500:
            assign_splits(records)
    else:
        records = load_existing_records(args.input)
        suspicious_ids = {
            line.strip()
            for line in args.ids_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        records = repair_records_with_llm(
            records,
            suspicious_ids,
            args.api_config,
            args.output,
            args.sleep_seconds,
            args.retries,
        )

    records = repair_records(records)
    write_jsonl(records, args.output)
    print(f"wrote {len(records)} records to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
