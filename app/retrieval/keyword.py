"""使用 Milvus 的 BM25 关键词检索，从 Wiki 页面正文和摘要中查找匹配的页面。"""

import asyncio

from app.clients.milvus_client import get_client
from app.config import get_settings
from app.models import Channel, RetrievalResult, Scope
from app.storage.schema import BM25_ANALYZER
from app.storage.wiki_store import active_page_filter
from app.utils.logger import timed_event


# 关键词打分检索
async def _keyword_search(scope: Scope, text: str, top_k: int, field: str, channel: Channel) -> list[RetrievalResult]:
    settings = get_settings()
    with timed_event("wiki.search", channel=channel, field=field, top_k=top_k) as event:
        client = await asyncio.to_thread(get_client)
        if channel in {"content_bm25", "summary_bm25"} and any(char.isdecimal() for char in text):
            # 按正文索引的分词规则识别孤立数字，保留 GPT-5 等带字母的词。
            analysis = await asyncio.to_thread(
                client.run_analyzer, text, analyzer_params=BM25_ANALYZER, timeout=settings.timeout_seconds,
            )
            informative = [token for token in analysis.tokens if not token.isdecimal()]
            # 名称全是数字时仍按原始名称搜索。普通 Query 的关键词检索沿用原查询。
            if informative and len(informative) != len(analysis.tokens):
                text = " ".join(informative)
                event["ignored_numeric_tokens"] = list(dict.fromkeys(token for token in analysis.tokens if token.isdecimal()))
        hits = await asyncio.to_thread(
            client.search, collection_name=settings.wiki_collection, data=[text],
            anns_field=field, filter=active_page_filter(scope), search_params={"metric_type": "BM25"},
            limit=top_k, consistency_level="Strong", timeout=settings.timeout_seconds,
        )
        event["hits"] = len(hits[0])
    return [
        RetrievalResult(page_id=hit.get("page_id") or hit["id"], rank=rank, score=hit["distance"], channel=channel)
        for rank, hit in enumerate(hits[0], 1)
    ]


# 用查询文本执行 BM25 检索，返回指定知识库中前 top_k 条命中记录。
# 在标题、别名、摘要和正文组成的综合文本上检索。
# 普通关键词查询默认返回至多二十条命中。
async def keyword_search(scope: Scope, query: str, top_k: int = 20) -> list[RetrievalResult]:
    return await _keyword_search(scope, query, top_k, "bm25_vector", "bm25")


# 使用知识名称查询 Wiki 正文的 BM25 字段。
# 页面归属匹配默认返回至多五条命中。
async def content_keyword_search(scope: Scope, name: str, top_k: int = 5) -> list[RetrievalResult]:
    return await _keyword_search(scope, name, top_k, "content_bm25_vector", "content_bm25")


# 使用知识名称查询 Wiki 摘要的 BM25 字段。
# 页面归属匹配默认返回至多五条命中。
async def summary_keyword_search(scope: Scope, name: str, top_k: int = 5) -> list[RetrievalResult]:
    return await _keyword_search(scope, name, top_k, "summary_bm25_vector", "summary_bm25")
