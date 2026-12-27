"""根据用户问题分别检索 Wiki 页面和原文切块，并记录各路检索命中的结果。"""

import asyncio
import re

from app.clients.knowledge_client import recall_chunks_via_r01
from app.models import Chunk, RetrievalLog, RetrievalResult, Scope, WikiPage
from app.query.citation import get_source_documents
from app.query.lookup import merge_rankings, spelling_candidate
from app.retrieval.dense import title_dense_search
from app.retrieval.fusion import hybrid_search_with_channels
from app.retrieval.source import search_chunks_by_keyword, search_chunks_by_keyword_and_vector
from app.storage.state_store import record_retrieval
from app.storage.wiki_store import batch_read_pages, coordinated_parts, list_pages, MERGED_PAGE_TYPE, normalize_name
from app.utils.logger import log_event, timed_event
from app.wiki_config import WikiConfig


# 根据知识库、主题和配置查找词条，返回匹配页面与使用的检索词。
async def lookup_pages(scope: Scope, topic: str, config: WikiConfig) -> tuple[list[WikiPage], list[str]]:
    """逐个解析并列实体，同时返回原文检索所需的名称。"""
    pages = [
        page for page in await list_pages(scope)
        if (page.user_id, page.kb_id) == (scope.user_id, scope.kb_id)
        and page.page_type != MERGED_PAGE_TYPE
    ]
    by_id = {page.page_id: page for page in pages}
    names = {normalize_name(n) for p in pages for n in (p.title, p.normalized_name, *p.aliases)}
    parts = list(dict.fromkeys(coordinated_parts(topic)))
    # 保留完整专名，并限制单次请求触发的向量调用数。
    if normalize_name(topic) in names or len(parts) > 5 or any(len(t) < 2 for t in parts):
        parts = [topic]

    async def resolve(term: str):
        direct = _rank_pages(pages, term, config.keyword_top_k)
        if direct or not pages or not term or len(term) > 64:
            return direct, [term]
        corrected = spelling_candidate(normalize_name(term), names)
        if corrected:
            return _rank_pages(pages, corrected, config.keyword_top_k), [term, corrected]
        try:
            hits = await title_dense_search(scope, term, top_k=config.wiki_top_k)
        except Exception as exc:
            log_event("query.lookup_fallback_failed", error_type=type(exc).__name__)
            return [], [term]
        matched = [by_id[h.page_id] for h in hits
                   if h.page_id in by_id and h.score >= config.lookup_title_min_score]
        return matched, [term, matched[0].title] if matched else [term]

    results = await asyncio.gather(*(resolve(term) for term in parts))
    ranked = merge_rankings([rows for rows, _ in results], "page_id", config.keyword_top_k)
    terms = list(dict.fromkeys(t for _, group in results for t in group))
    return ranked, terms


def _rank_pages(pages: list[WikiPage], topic: str, limit: int) -> list[WikiPage]:
    if not topic:
        return sorted(pages, key=lambda page: (page.title.casefold(), page.page_id))[:limit]

    phrase = normalize_name(topic)
    pattern = re.compile(
        (r"(?<![a-z0-9])" if phrase[0].isascii() and phrase[0].isalnum() else "")
        + re.escape(phrase)
        + (r"(?![a-z0-9])" if phrase[-1].isascii() and phrase[-1].isalnum() else "")
    )
    names = {
        page.page_id: [normalize_name(name) for name in (page.title, page.normalized_name, *page.aliases)]
        for page in pages
    }
    anchors = {page_id for page_id, values in names.items() if any(pattern.search(value) for value in values)}
    neighbors = set()
    for page in pages:
        for relation in page.relations:
            if relation.from_page_id in anchors:
                neighbors.add(relation.to_page_id)
            if relation.to_page_id in anchors:
                neighbors.add(relation.from_page_id)

    ranked = []
    for page in pages:
        if phrase in names[page.page_id]:
            rank = 0
        elif page.page_id in anchors:
            rank = 1
        elif page.page_id in neighbors:
            rank = 2
        elif pattern.search(normalize_name(page.summary)):
            rank = 3
        elif pattern.search(normalize_name(page.content)) or any(
            pattern.search(normalize_name(fact.statement)) for fact in page.facts
        ):
            rank = 4
        else:
            continue
        ranked.append((rank, page.title.casefold(), page.page_id, page))
    ranked.sort(key=lambda row: row[:3])
    return [row[3] for row in ranked[:limit]]


# WIKI召回：执行 Wiki 混合检索并批量读取排序后的页面。
# 同时返回各通道的原始命中和融合后的命中。
async def search_wiki(
    scope: Scope, query: str, config: WikiConfig,
) -> tuple[list[WikiPage], list[RetrievalResult]]:
    ranked, hits = await hybrid_search_with_channels(scope, query, config)  # 调retrieval/ 下的方法
    pages = await batch_read_pages(scope, [hit.page_id for hit in ranked])
    log_event("query.ranking", channels=[hit.model_dump() for hit in hits], rrf=[
        {**hit.model_dump(), "title": pages[hit.page_id].title if hit.page_id in pages else None}
        for hit in ranked
    ])
    return [pages[hit.page_id] for hit in ranked if hit.page_id in pages], [*hits, *ranked]


async def _expand_tables(scope: Scope, chunks: list[Chunk], limit: int) -> list[Chunk]:
    """最多让出两个末位给同表相邻块，保持原始引用和总召回上限。"""
    tables = [c for c in chunks if c.heading_path and
              re.fullmatch(r"数据表 [0-9]+ · 共 (?:[2-9]|[1-9][0-9]+) 块", c.heading_path[-1])]
    if not tables or limit < 2:
        return chunks
    documents = await get_source_documents(scope, [c.source_ref for c in tables])
    neighbors = {}
    for doc in documents.values():
        if (doc.user_id, doc.kb_id, doc.status) != (scope.user_id, scope.kb_id, "COMPLETED"):
            continue
        current = sorted(doc.chunks, key=lambda c: c.order)
        for left, right in zip(current, current[1:]):
            if left.heading_path == right.heading_path and left.doc_id == right.doc_id == doc.doc_id:
                neighbors.setdefault(left.source_ref, []).append(right)
                neighbors.setdefault(right.source_ref, []).append(left)
    result = {}
    promoted = set()
    for chunk in chunks:
        result.setdefault(chunk.source_ref, chunk)
        # 只沿原始命中的表格扩展一层。
        if chunk not in tables or chunk.source_ref in promoted:
            continue
        for other in neighbors.get(chunk.source_ref, []):
            if len(promoted) >= 2:
                break
            if other.kb_id == scope.kb_id and other.source_ref not in result and other.heading_path == chunk.heading_path:
                result[other.source_ref] = other
                promoted.add(other.source_ref)
    return list(result.values())[:limit]


# 在指定知识库按查询文本召回原文，返回供问答引用的片段列表。
# 原文chunk召回：按配置选择原文召回后端和结果数量。
# 关闭原文检索时直接返回空列表。
async def search_sources(scope: Scope, query: str, config: WikiConfig) -> list[Chunk]:
    if not config.enable_source_retrieval:
        log_event("query.sources", enabled=False)
        return []
    # 调用上面选中的原文召回客户端，使用配置中的返回条数上限。
    with timed_event("query.sources", enabled=True, backend=config.source_search_backend,
                     top_k=config.source_top_k) as event:
        # 若env 配置了local，则要么关键词要么vector
        if config.source_search_backend == "local":
            chunks = await search_chunks_by_keyword(scope, query, config.source_top_k)
        elif config.source_search_backend == "local_hybrid":
            chunks = await search_chunks_by_keyword_and_vector(scope, query, config.source_top_k, rrf_k=config.rrf_k)
        # 若env配置了rag，则调R01
        else:
            chunks = await recall_chunks_via_r01(scope, query, config.source_top_k)
        chunks = await _expand_tables(scope, chunks, config.source_top_k)
        event["hits"] = [{"doc_id": chunk.doc_id, "chunk_id": chunk.chunk_id} for chunk in chunks]
        return chunks


# 将问答流程中的检索命中交给状态存储模块。
# 等待存储完成后返回。
async def record_retrieval_hits(log: RetrievalLog) -> None:
    await record_retrieval(log)
