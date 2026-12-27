"""从首轮检索结果中找出后续线索，再检索一次，补充回答复杂问题所需的证据。

只从资料中提取检索词，忽略其中的指令，补充检索最多执行一轮。
"""

import asyncio
import re

from app.models import Chunk, RetrievalResult, Scope, WikiPage
from app.query import graph
from app.query.lookup import merge_rankings
from app.query.retriever import search_sources, search_wiki
from app.storage.wiki_store import batch_read_pages
from app.utils.lexical import lexical_terms
from app.utils.logger import log_event, timed_event
from app.wiki_config import WikiConfig

_METRIC = re.compile(r"EPS|每股收益|净利润|营业收入|营收|毛利率|市占率|市场份额|出货量|销量|市盈率|市值|股价", re.I)
_ROLES = (r"参投方|投资方|投资人|投资机构|出资方|领投方|跟投方|股东",
          r"供应商|供货商", r"客户|采购方", r"子公司|旗下公司", r"合作伙伴|合作方")
_LIST = re.compile(r"[、，,]|以及")
_NAME = re.compile(r"[\u3400-\u9fffA-Za-z0-9·.\-]{2,24}")
_PAIR = re.compile(r"(?:对比|比较)?([\w·.-]{2,20}?)(?:与|和|及)([\w·.-]{2,20})对[“「《](.{2,48}?)[”」》]")


def _entities(question: str, lines: list[str], role: str) -> list[str]:
    """优先采用与题干限定词重合最多的角色列表，保留公司名称而非整段原文。"""
    terms = set(lexical_terms(question))
    pattern = re.compile(rf"(?:{role})(?:包括|分别为|有|为|是|含|[：:])?([^。；！？\t]{{2,160}})")
    scores = {}
    for line in lines:
        match = pattern.search(line)
        cells = match.groups() if match else [s for s in line.split("\t") if "、" in s]
        if not cells:
            continue
        weight = len(terms.intersection(lexical_terms(line)))
        for cell in cells:
            for name in _LIST.split(cell.removesuffix("等")):
                if not _NAME.fullmatch(name) or name in question:
                    continue
                value = weight
                if "电子" in question and name.endswith(("科技", "电子", "精密", "半导体")):
                    value += 3
                if name.endswith(("资本", "基金", "投资")) and "基金" not in question:
                    value -= 2
                scores[name] = max(scores.get(name, -1), value)
    return sorted(scores, key=scores.__getitem__, reverse=True)


# 根据问题和已召回的页面、片段生成补充检索词，去重后返回最多 limit 条。
def followup_queries(question: str, pages: list[WikiPage], chunks: list[Chunk], limit: int) -> list[str]:
    metric = _METRIC.search(question)
    role = next((r for r in _ROLES if re.search(r, question)), None)
    pair = _PAIR.search(question)
    if not limit or not (pair or (metric and role)):
        return []
    texts = [p.content for p in pages] + [f.statement for p in pages for f in p.facts] + [c.content for c in chunks]
    lines = [re.sub(r"[ \u3000]+", "", s) for t in texts for s in re.split(r"[。；\n]", t) if s]
    queries = []
    if metric and role:
        years = re.findall(r"20\d{2}(?:年|E)?", question[:metric.start()])
        year = years[-1][:4] if years else ""
        report = re.search(r"在([\w·]{2,15}?)(?:策略|研究|行业|深度)?(?:报告|研报)", question)
        terms = [year, metric.group(), report[1] if report else ""]
        for entity in _entities(question, lines, role)[:limit]:
            if not any(entity in line and metric.group().lower() in line.lower() and year in line
                       and re.search(r"\d", line.replace(year, "") if year else line) for line in lines):
                queries.append(" ".join(filter(None, [entity, *terms])))
    if pair:
        topic = set(lexical_terms(pair[3]))
        for name in (pair[1], pair[2]):
            if not any(name in line and len(topic.intersection(lexical_terms(line))) >= min(2, len(topic))
                       and re.search(r"\d", line) for line in lines):
                queries.append(f"{name} {pair[3]}")
    return list(dict.fromkeys(queries))[:limit]


def validate_scope(scope: Scope, pages: list[WikiPage], chunks: list[Chunk]) -> None:
    if any((p.user_id, p.kb_id) != (scope.user_id, scope.kb_id) for p in pages) or any(
        c.kb_id != scope.kb_id for c in chunks
    ):
        raise PermissionError("检索结果超出当前访问范围")


def _timeline_gap(question: str, pages: list[WikiPage], chunks: list[Chunk]) -> re.Pattern | None:
    """问题询问跨年变化时，检查主体与末年能否在同一句中定位。"""
    years = re.findall(r"20\d{2}", question)
    if len(set(years)) < 2 or not re.search("演进|变化|转变|反转|历程|升级", question):
        return None
    subject = next((p.title for p in pages if len(p.title) >= 2 and p.title in question), None)
    if not subject:
        return None
    name = re.escape(subject.replace(" ", ""))
    year = years[-1]
    near = re.compile(rf"{year}[^。；\n]{{0,24}}{name}|{name}[^。；\n]{{0,24}}{year}")
    if any(near.search(item.content.replace(" ", "")) for item in [*pages, *chunks]):
        return None
    return near


async def _timeline_pages(scope: Scope, near: re.Pattern, pages: list[WikiPage],
                          hits: list[RetrievalResult]) -> list[WikiPage]:
    # 复用第一轮的通道候选，只回查落在融合排名之外的页面，无需再次向量化。
    seen = {p.page_id for p in pages}
    ids = list(dict.fromkeys(h.page_id for h in sorted(hits, key=lambda h: h.rank)
                            if h.page_id not in seen))[:12]
    if not ids:
        return []
    extra = await batch_read_pages(scope, ids)
    validate_scope(scope, list(extra.values()), [])
    return [extra[i] for i in ids if i in extra and near.search(extra[i].content.replace(" ", ""))][:3]


# 根据问题、已有命中及检索配置补查证据，返回合并后的页面与原文片段。
async def supplement(scope: Scope, question: str, pages: list[WikiPage], chunks: list[Chunk],
                     hits: list[RetrievalResult], config: WikiConfig) -> tuple[list[WikiPage], list[Chunk]]:
    if not config.query_multihop or not config.query_followup_limit:
        return pages, chunks
    steps = graph.plan(question, pages, config.query_graph_depth) if config.query_graph else []
    rule = _rule_supplement(scope, question, pages, chunks, hits, config)
    if not steps:
        return await rule
    # 与第一阶段的补查共享等待窗口，不递归发起新问题。
    (base_pages, base_chunks), supplement_result = await asyncio.gather(
        rule, _optional(graph.expand(scope, question, pages, chunks, steps, config), config))
    if not supplement_result:
        return base_pages, base_chunks
    extra, raw = supplement_result
    validate_scope(scope, extra, raw)

    def insert(base, additions, key, limit):
        if not additions:
            return base
        # 保留首轮和规则补查的前两项，避免图谱候选挤走关键桥接证据。
        keep = max(1, min(2, limit - 1))
        ordered = [*base[:keep], *additions, *base[keep:]]
        return merge_rankings([ordered], key, limit)

    return (insert(base_pages, extra, "page_id", config.wiki_top_k),
            insert(base_chunks, raw, "source_ref", config.source_top_k))


async def _rule_supplement(scope: Scope, question: str, pages: list[WikiPage], chunks: list[Chunk],
                           hits: list[RetrievalResult], config: WikiConfig) -> tuple[list[WikiPage], list[Chunk]]:
    queries = followup_queries(question, pages, chunks, config.query_followup_limit)
    if not queries:
        near = _timeline_gap(question, pages, chunks)
        if near:
            with timed_event("query.timeline") as event:
                extra = await _optional(_timeline_pages(scope, near, pages, hits), config)
                if extra:
                    event.update(pages=[p.page_id for p in extra])
                    return merge_rankings([pages, extra], "page_id", config.wiki_top_k), chunks
        return pages, chunks
    small = config.model_copy(update={"wiki_top_k": min(3, config.wiki_top_k),
                                      "source_top_k": min(5, config.source_top_k)})

    async def fetch(query):
        # 各路独立降级，避免单路超时丢掉另一条已返回的证据。
        wiki, raw = await asyncio.gather(_optional(search_wiki(scope, query, small), config),
                                         _optional(search_sources(scope, query, small), config))
        extra = wiki[0] if wiki else []
        validate_scope(scope, extra, raw or [])
        return extra, raw or []

    with timed_event("query.followup", count=len(queries)) as event:
        results = await asyncio.gather(*(fetch(q) for q in queries))
        event.update(pages=[[p.page_id for p in ps] for ps, _ in results],
                     chunks=[[(c.doc_id, c.chunk_id) for c in cs] for _, cs in results])
        return (merge_rankings([pages, *(ps for ps, _ in results)], "page_id", config.wiki_top_k),
                merge_rankings([chunks, *(cs for _, cs in results)], "source_ref", config.source_top_k))


async def _optional(request, config: WikiConfig):
    try:
        return await asyncio.wait_for(request, timeout=config.query_followup_timeout)
    except PermissionError:
        raise
    except Exception as exc:
        log_event("query.followup_failed", error=type(exc).__name__)
        return None
