"""按问题相关性重新排列 Wiki 页面和原文切块，在模型输入长度限制内选出回答所需的证据。"""

import re
from collections.abc import Callable
from typing import Any

from app.models import Chunk, Fact, SourceRef, WikiPage
from app.utils.lexical import idf_weights, lexical_terms
from app.utils.prompt_context import chunk_context, context_json, evidence_context, page_context


_HEADINGS = re.compile(r"(?m)(?=^#{1,6}[ \t]+)")
_SENTENCES = re.compile(r"[^\n。！？；!?]+[。！？；!?]?")


# 在给定预算内筛选与问题相关的页面和片段，返回供回答模型使用的上下文。
def prepare_answer_context(
    pages: list[WikiPage], chunks: list[Chunk], max_tokens: int, *, question: str = "", dynamic: bool = True,
) -> dict[str, Any]:
    unique_pages = {page.page_id: page for page in pages}
    unique_chunks = {chunk.source_ref: chunk for chunk in chunks}
    query_terms = set(lexical_terms(question))
    passages = [chunk.content for chunk in unique_chunks.values()]
    passages.extend(section for page in unique_pages.values() for section in _HEADINGS.split(page.content) if section)

    # 在本次候选中出现得越少的词权重越高，比如让「着装」这类限定词比通用词更能影响顺序。
    weights = idf_weights(query_terms, (set(lexical_terms(text)) for text in passages))

    def score(text: str) -> float:
        return sum(weights[term] for term in sorted(query_terms.intersection(lexical_terms(text))))

    def best_sentence(content: str) -> re.Match[str] | None:
        def priority(match: re.Match[str]) -> tuple[float, float]:
            matched = [weights[term] for term in sorted(query_terms.intersection(lexical_terms(match[0])))]
            # 先保留含关键限定词的原文句子，避免多个常见词把具体问题的证据压到后面。
            return max(matched, default=0.0), sum(matched)

        return max(_SENTENCES.finditer(content), key=priority, default=None)

    def focus(name: str, content: str) -> str:
        # 只有正文超出分配预算时才选择摘录。Wiki 优先保留命中标题的章节，原文优先从相关句子开始。
        if name == "pages":
            sections = [section for section in _HEADINGS.split(content) if section]
            sections.sort(key=lambda section: score(section) + 2 * score(section.split("\n", 1)[0]), reverse=True)
            return "\n\n".join(section.strip() for section in sections)
        sentence = best_sentence(content)
        if sentence is None or not score(sentence[0]):
            return content
        start = sentence.start()
        if len(sentence[0]) > 160:
            terms = query_terms.intersection(lexical_terms(sentence[0]))
            anchor = max(sorted(terms), key=weights.__getitem__)
            start += max(0, sentence[0].casefold().find(anchor) - 48)
        return content[start:]

    if dynamic and query_terms:
        return _allocate(question, list(unique_pages.values()), list(unique_chunks.values()), max_tokens, score, focus)

    # 保留检索给出的排名。该层只在需要裁剪时挑选相关的 Wiki 章节和原文句子。
    item_limit = max(256, max_tokens // 2) if len(unique_chunks) + len(unique_pages) > 1 else None
    return evidence_context(
        {"question": question}, budget=max_tokens, item_limit=item_limit, focus_content=focus,
        chunks=[chunk_context(chunk) for chunk in unique_chunks.values()],
        pages=[page_context(page) for page in unique_pages.values()],
    )


def _size(value: Any) -> int:
    return len(context_json(value).encode())


def _allocate(question: str, pages: list[WikiPage], chunks: list[Chunk], budget: int,
              score: Callable[[str], float], focus: Callable[[str, str], str]) -> dict[str, Any]:
    """两路各留三成基础空间，剩余按相关性分配。仅影响问答，不改变编译上下文。"""
    result = {"question": question, "chunks": [], "pages": []}
    remaining = budget - _size(result)
    if remaining < 0:
        raise ValueError("固定上下文已超出模型输入预算")
    rows = {}
    weights = {}
    ranked_facts = {}
    for group, items in (("pages", pages), ("chunks", chunks)):
        for rank, item in enumerate(items):
            key = group, rank
            row = page_context(item) if group == "pages" else chunk_context(item)
            value = score(row["content"])
            if group == "pages":
                value += score(item.title)
                facts = sorted(((score(f.statement), f) for f in item.facts if f.sources),
                               key=lambda pair: pair[0], reverse=True)
                if facts and facts[0][0] > 0:
                    ranked_facts[key] = [f for relevance, f in facts if relevance > 0]
                    value = max(value, facts[0][0])
            rows[key] = row
            weights[key] = (1 + value) / (rank + 2) ** 0.5

    # 小条目用不完的份额退回公共池。每项额外预留一个列表分隔符字节。
    sizes = {k: _size(row) + 1 for k, row in rows.items()}
    for key, facts in ranked_facts.items():
        # 短正文也可能漏掉结构化事实，给最相关的事实保留足够空间。
        sizes[key] = max(sizes[key], _size(facts[0].model_dump(mode="json")) + 256)
    counts = {"pages": len(pages), "chunks": len(chunks)}
    grants = {k: min(sizes[k], remaining * 3 // (10 * counts[k[0]])) for k in rows}
    free = remaining - sum(grants.values())
    while free:
        active = [k for k in rows if grants[k] < sizes[k]]
        if not active:
            break
        total = sum(weights[k] for k in active)
        pool = free
        for k in active:
            amount = min(free, sizes[k] - grants[k], max(1, int(pool * weights[k] / total)))
            grants[k] += amount
            free -= amount

    def fit(key, available):
        group, _ = key
        row = rows[key]
        facts = ranked_facts.get(key, [])
        if _size(row) < available:
            # 完整正文可能比提炼后的事实多出时间、范围等限定，避免用摘要覆盖。
            missing = [f for f in facts if f.statement not in row["content"]]
            if missing:
                return _fact_excerpt(missing, row, available - 1, keep_body=True)
            return row
        if facts:
            compact = _fact_excerpt(facts, row, available - 1)
            if compact:
                return compact
        # 纯正文不能随意去除页面引用，沿用原来的章节/句子聚焦及字节裁剪。
        cap = available - 1
        if cap <= 0:
            return None
        one = evidence_context({}, budget=cap + _size({group: []}) + 1, item_limit=cap,
                               focus_content=focus, **{group: [row]})
        return next(iter(one[group]), None)

    selected = {}
    for key in sorted(rows, key=weights.get, reverse=True):
        available = grants[key] + free
        row = fit(key, available)
        if row:
            selected[key] = row
            free = available - _size(row) - 1
        else:
            free = available
    # 元数据过大时单个份额可能连最短的一条证据都放不下，合并退回的空间再试。
    for key in sorted(rows.keys() - selected.keys(), key=lambda k: (-weights[k], k)):
        row = fit(key, free)
        if row:
            selected[key] = row
            free -= _size(row) + 1
    for key in rows:
        if key in selected:
            result[key[0]].append(selected[key])
    return result


def _fact_excerpt(facts: list[Fact], row: dict, budget: int, *, keep_body: bool = False) -> dict | None:
    """按整条事实加入，标明每条对应的来源序号，不把无关页面引用交给回答模型。"""
    compact = row if keep_body else {**row, "content": "", "sources": [], "truncated": True}
    refs = {SourceRef.model_validate(s): i for i, s in enumerate(compact["sources"], 1)}
    seen = set()
    for fact in facts:
        if fact.statement in seen:
            continue
        sources = list(dict.fromkeys(fact.sources))
        updated = dict(refs)
        indices = [updated.setdefault(ref, len(updated) + 1) for ref in sources]
        label = "、".join(map(str, indices))
        line = f"（本页来源序号 {label}）{fact.statement}"
        candidate = {**compact, "content": (compact["content"] + "\n" + line).strip(),
                     "sources": [ref.model_dump(mode="json") for ref in updated]}
        if _size(candidate) <= budget:
            compact = candidate
            refs = updated
            seen.add(fact.statement)
    return compact if keep_body or refs else None
