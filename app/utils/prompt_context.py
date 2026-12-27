"""根据模型输入长度限制选取可放入提示词的内容，完整保留选中条目的标识和引用。"""

import json
from collections.abc import Callable, Iterator
from itertools import zip_longest
from typing import Any

from app.models import Chunk, WikiPage


# 将模型上下文序列化为紧凑的 JSON。
# 直接保留 Unicode 字符以控制输入字节数。
def context_json(data: dict[str, Any]) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


# 根据预算和单条长度限制裁剪输入证据，返回可放入提示词的上下文字典。
# 为固定上下文和各组证据分配输入预算。
# 必要时裁剪正文，并保留能独立回查的标识和引用。
def evidence_context(
    base: dict[str, Any], *, budget: int, item_limit: int | None = None,
    focus_content: Callable[[str, str], str] | None = None, **groups: list[dict[str, Any]],
) -> dict[str, Any]:
    """按各组的原有顺序轮流纳入证据，超长正文可裁剪，证据标识保留。"""
    result = {**base, **{name: [] for name in groups}}
    if len(context_json(result).encode()) > budget:
        raise ValueError("固定上下文已超出模型输入预算")
    items = [[(name, row) for row in rows] for name, rows in groups.items()]
    item_cap = item_limit or (budget if sum(map(len, groups.values())) == 1 else max(256, budget // 4))
    for round_items in zip_longest(*items):
        for item in round_items:
            if item is None:
                continue
            name, row = item
            remaining = budget - len(context_json(result).encode()) - 1
            # 给其它条目留出空间，同时保留能独立回查的来源。
            content_budget = min(remaining, item_cap)
            if len(context_json(row).encode()) > content_budget and "content" in row:
                content = row["content"]
                if focus_content is not None:
                    content = focus_content(name, content)
                encoded = content.encode()
                low, high = 0, min(len(encoded), max(0, content_budget))
                while low < high:
                    midpoint = (low + high + 1) // 2
                    excerpt = {**row, "content": encoded[:midpoint].decode(errors="ignore"), "truncated": True}
                    if len(context_json(excerpt).encode()) <= content_budget:
                        low = midpoint
                    else:
                        high = midpoint - 1
                excerpt_text = encoded[:low].decode(errors="ignore")
                if not excerpt_text:
                    continue
                row = {**row, "content": excerpt_text, "truncated": True}
            if len(context_json(row).encode()) <= remaining:
                result[name].append(row)
    return result


# 提取模型所需的页面 ID、标题、类型和正文。
# 将来源引用同时转换为可用于 JSON 的字段。
def page_context(page: WikiPage) -> dict[str, Any]:
    return {
        "page_id": page.page_id, "title": page.title, "page_type": page.page_type,
        "content": page.content, "sources": [source.model_dump(mode="json") for source in page.sources],
    }


# 将原文片段转换为可序列化的字典。
# 保留其正文及知识库、文档和片段标识。
def chunk_context(chunk: Chunk) -> dict[str, Any]:
    return chunk.model_dump(mode="json")


# 将证据记录按预算拆分成批次，返回每批包含的记录列表。
# 按 JSON 字节预算将证据记录分成多个批次。
# 超长正文拆成多段，各段沿用原来源标识。
def pack_evidence_batches(
    records: list[dict[str, Any]], *, budget: int,
) -> list[list[dict[str, Any]]]:
    """分组保留全部证据。单条过长时，仅切分请求内的内容并沿用原标识。"""
    batches: list[list[dict[str, Any]]] = []
    batch: list[dict[str, Any]] = []
    size = 2
    for record in records:
        for item in _split_record(record, budget - 2):
            cost = len(context_json(item).encode())
            if batch and size + cost + 1 > budget:
                batches.append(batch)
                batch = []
                size = 2
            size += cost + bool(batch)
            batch.append(item)
    if batch:
        batches.append(batch)
    return batches


# 逐段产出符合预算的证据，并为拆出的片段编号。
# 若元数据已占满预算，抛出异常。
def _split_record(record: dict[str, Any], budget: int) -> Iterator[dict[str, Any]]:
    if len(context_json(record).encode()) <= budget:
        yield record
        return
    text = record["content"]
    part = 0
    while text:
        part += 1
        fragment = {**record, "part": part, "content": ""}
        available = budget - len(context_json(fragment).encode()) + 2
        excerpt = fit_json_text(text, available)
        if not excerpt:
            raise ValueError("单条证据元数据超过编译分批预算")
        yield {**fragment, "content": excerpt}
        text = text[len(excerpt):]
    if not part:
        raise ValueError("单条证据元数据超过编译分批预算")


# 用二分查找确定符合 JSON 字节预算的最长文本前缀。
# 按字符切片，并将 JSON 的引号和转义计入预算。
def fit_json_text(text: str, budget: int) -> str:
    """限制 JSON 字符串的 UTF-8 字节数，保留完整字符与转义序列。"""
    low, high = 0, min(len(text), max(0, budget - 2))
    while low < high:
        middle = (low + high + 1) // 2
        if len(json.dumps(text[:middle], ensure_ascii=False).encode()) <= budget:
            low = middle
        else:
            high = middle - 1
    return text[:low]
