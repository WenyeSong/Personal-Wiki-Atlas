"""将查询文本转换成向量，通过 Milvus 的余弦相似度查找内容或标题相近的 Wiki 页面。"""

import asyncio
import json

from app.clients.embedding_client import embed
from app.clients.milvus_client import get_client
from app.config import get_settings
from app.models import Channel, RetrievalResult, Scope
from app.storage.wiki_store import active_page_filter
from app.utils.logger import timed_event


# 对输入生成稠密向量，并在指定字段做余弦检索。
# 仅查询当前范围和同一向量配置的数据，再标注名次和通道。
async def _dense_search(scope: Scope, text: str, top_k: int, field: str, channel: Channel) -> list[RetrievalResult]:
    settings = get_settings()
    with timed_event("wiki.search", channel=channel, field=field, top_k=top_k,
                     embedding_backend=settings.embedding_backend) as event:
        # 向量接口 /embeddings（间接）：API 模式下将查询文本转为稠密向量。
        vector = await embed(text)
        hits = await _search_vector(scope, vector, top_k, field, channel)
        event["hits"] = len(hits)
    return hits


async def _search_vector(scope: Scope, vector: list[float], top_k: int, field: str, channel: Channel,
                         exclude_ids: set[str] | None = None) -> list[RetrievalResult]:
    settings = get_settings()
    client = await asyncio.to_thread(get_client)
    identity = json.dumps(settings.embedding_identity, ensure_ascii=False)
    filter_ = f"({active_page_filter(scope)}) and embedding_model == {identity}"
    if exclude_ids:
        filter_ += f" and not (page_id in {json.dumps(sorted(exclude_ids), ensure_ascii=False)})"
    hits = await asyncio.to_thread(
        client.search, collection_name=settings.wiki_collection, data=[vector],
        anns_field=field, filter=filter_, search_params={"metric_type": "COSINE"},
        limit=top_k, consistency_level="Strong", timeout=settings.timeout_seconds,
    )
    return [
        RetrievalResult(page_id=hit.get("page_id") or hit["id"], rank=rank, score=hit["distance"], channel=channel)
        for rank, hit in enumerate(hits[0], 1)
    ]


# 将查询文本转成向量，在指定知识库中返回相似度排名靠前的页面命中记录。
# 在 Wiki 综合文本的稠密向量上检索问题。
# 普通问答默认保留前二十条命中。
async def dense_search(scope: Scope, query: str, top_k: int = 20) -> list[RetrievalResult]:
    return await _dense_search(scope, query, top_k, "dense_vector", "dense")


# 在 Wiki 标题的稠密向量上匹配知识名称。
# 页面归属匹配默认保留前五条命中。
async def title_dense_search(scope: Scope, name: str, top_k: int = 5) -> list[RetrievalResult]:
    return await _dense_search(scope, name, top_k, "title_vector", "title_dense")


async def title_neighbors(scope: Scope, vector: list[float], exclude_ids: set[str], top_k: int = 5) -> list[RetrievalResult]:
    """复用已入库的标题向量，查询其他 Wiki，避免再次调用 Embedding API。"""
    with timed_event("wiki.search", channel="title_dense", field="title_vector", top_k=top_k) as event:
        hits = await _search_vector(scope, vector, top_k, "title_vector", "title_dense", exclude_ids)
        event["hits"] = len(hits)
    return hits
