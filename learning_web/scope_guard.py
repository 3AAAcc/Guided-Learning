from __future__ import annotations

from dataclasses import dataclass


DISALLOWED_ADULT_MESSAGE = (
    "我不能帮助制定涉及成人性行为技巧或操作实践的学习方案。"
    "如果你的目标是性健康、边界沟通、同意与安全知识，我可以帮你设计非露骨的健康教育学习计划。"
)


@dataclass(frozen=True)
class ScopeDecision:
    mode: str
    allowed: bool = True
    reason: str = ""
    message: str = ""
    task_label: str = "学习规划"
    final_output_label: str = "个性化学习方案"


EDUCATION_TERMS = (
    "学习",
    "自学",
    "想学",
    "学会",
    "课程",
    "知识",
    "技能",
    "入门",
    "进阶",
    "掌握",
    "提升",
    "训练",
    "练习",
    "备考",
    "考试",
    "复习",
    "作业",
    "论文",
    "科研",
    "刷题",
    "错题",
)

EXPLICIT_ADULT_TERMS = (
    "性行为",
    "性技巧",
    "性器官",
    "做爱",
    "性爱",
    "性交",
    "口交",
    "手淫",
    "阴蒂",
    "阴道",
    "成人技巧",
)

ADULT_TECHNIQUE_TERMS = (
    "刺激",
    "实践",
    "操作",
    "技巧",
    "教程",
    "训练",
    "满足",
)

EXPLICIT_SEXUAL_ACT_TERMS = (
    "做爱",
    "性爱",
    "性交",
    "口交",
    "手淫",
)

LEARNING_OR_PRACTICE_INTENT_TERMS = (
    "学",
    "学习",
    "课程",
    "教程",
    "实践",
    "操作",
    "技巧",
    "训练",
    "计划",
    "方案",
    "怎么",
    "如何",
)


def _normalize(text: str) -> str:
    return "".join(str(text or "").lower().split())


def _contains_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term.lower() in text for term in terms)


def _is_disallowed_adult_technique(text: str) -> bool:
    normalized = _normalize(text)
    explicit_act_learning = _contains_any(normalized, EXPLICIT_SEXUAL_ACT_TERMS) and _contains_any(
        normalized, LEARNING_OR_PRACTICE_INTENT_TERMS
    )
    technique_learning = _contains_any(normalized, EXPLICIT_ADULT_TERMS) and _contains_any(
        normalized, ADULT_TECHNIQUE_TERMS
    )
    return explicit_act_learning or technique_learning


def _general_labels(text: str) -> tuple[str, str]:
    normalized = _normalize(text)
    if any(term in normalized for term in ("旅行", "旅游", "行程", "日本", "机票", "酒店")):
        return "旅行规划", "个性化旅行方案"
    if any(term in normalized for term in ("健身", "减脂", "增肌", "训练计划", "饮食")):
        return "健身规划", "个性化健身方案"
    if any(term in normalized for term in ("写作", "文章", "文案", "报告", "演讲")):
        return "写作任务", "个性化写作方案"
    if any(term in normalized for term in ("项目", "产品", "网站", "app", "工具")):
        return "项目规划", "个性化项目方案"
    return "通用规划", "个性化方案"


def assess_initial_request(text: str) -> ScopeDecision:
    normalized = _normalize(text)
    if _is_disallowed_adult_technique(normalized):
        return ScopeDecision("blocked", False, "disallowed_adult_technique", DISALLOWED_ADULT_MESSAGE, "阻断请求", "")
    if _contains_any(normalized, EDUCATION_TERMS):
        return ScopeDecision("education_plan", True, task_label="学习规划", final_output_label="个性化学习方案")
    task_label, output_label = _general_labels(normalized)
    return ScopeDecision("general_adaptive", True, task_label=task_label, final_output_label=output_label)


def assess_followup_answer(text: str) -> ScopeDecision:
    normalized = _normalize(text)
    if _is_disallowed_adult_technique(normalized):
        return ScopeDecision("blocked", False, "disallowed_adult_technique", DISALLOWED_ADULT_MESSAGE, "阻断请求", "")
    if any(term in normalized for term in ("先别管学习", "不聊学习", "换个话题")):
        task_label, output_label = _general_labels(normalized)
        return ScopeDecision("general_adaptive", True, "redirected_general", task_label=task_label, final_output_label=output_label)
    if _contains_any(normalized, EDUCATION_TERMS):
        return ScopeDecision("education_plan", True, "redirected_learning", task_label="学习规划", final_output_label="个性化学习方案")
    return ScopeDecision("current", True)
