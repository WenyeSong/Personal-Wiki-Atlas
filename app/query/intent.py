"""判断用户是否想查找文件或 Wiki 页面，并从问题中提取检索主题。"""

import re
from typing import Literal

from app.query.documents import lookup_topic

LookupMode = Literal["lookup", "wiki", "documents"]


# 分析用户问题，能识别查找意图时返回查找模式与关键词，否则返回 None。
def lookup_intent(question: str) -> tuple[LookupMode, str] | None:
    text = question.strip().strip("？?！!。 ")
    # 明确要求原文时，仅查找原始文档。
    only = r"(?:只要|只看|仅看|仅要|仅查找|只查找|只返回|仅返回|只提供|仅提供)"
    original_target = r"(?:文档原文|原文|原始文档|原始文件|原文件|文档|文件)"
    original = re.fullmatch(
        rf"(?:请)?{only}(?:与|和|跟|关于)?(.*?)(?:有关|相关)?的?\s*{original_target}", text, re.I,
    )
    if original:
        return "documents", original[1].strip()
    original = re.fullmatch(rf"(.+?)[，,、\s]*{only}\s*{original_target}", text)
    if original:
        topic = original[1].strip()
        return "documents", lookup_topic(topic) or topic

    if re.search(r"为什么|为何|如何|怎么|分析|比较|区别|总结一下|解释一下|并说明|并解释", text):
        return None
    target = r"(?:wiki\s*)?(?:知识对象|知识页面|页面)|wiki"
    for pattern in (
        rf"(?:有哪些|哪些)?(?:{target})(?:与|和|跟|关于|涉及|包含)(.+?)(?:有关|相关)?",
        rf"(?:请)?(?:帮我)?(?:查找|搜索|列出|找一下|有哪些|哪些)?(?:与|和|跟|关于)?(.+?)(?:有关|相关)的?\s*(?:{target})(?:有哪些|是什么)?",
        rf"(?:请)?(?:帮我)?(?:查找|搜索|列出|找一下|有哪些|哪些)?(?:关于)?(.+?)(?:\s*的\s*|\s+)(?:{target})(?:有哪些)?",
    ):
        match = re.fullmatch(pattern, text, re.I)
        if match and match[1].strip():
            return "wiki", match[1].strip()
    if re.fullmatch(rf"(?:列出|有哪些|所有)?(?:{target})(?:有哪些)?", text, re.I):
        return "wiki", ""

    topic = lookup_topic(question)
    return ("lookup", topic) if topic is not None else None
