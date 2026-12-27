"""根据用户问题对原始文档切块进行关键词匹配或关键词与向量混合检索，返回相关原文。"""

import asyncio
from collections import OrderedDict
from collections.abc import Iterable

import httpx

from app.clients.embedding_client import batch_embed
from app.clients.knowledge_client import KnowledgeNotFoundError, get_document, is_not_found_error, list_documents
from app.config import get_settings
from app.models import Chunk, Document, RetrievalResult, Scope
from app.retrieval.fusion import rrf_fusion
from app.utils.hashing import hash_text
from app.utils.lexical import idf_weights, lexical_terms
from app.utils.vector_math import cosine_of_unit_vectors, unit_vector


# 仅缓存向量。每次仍从授权文档读取当前 Chunk，改动的正文会产生新的缓存键。
_vectors: OrderedDict[tuple[str, Scope, str], list[float]] = OrderedDict()
_VECTOR_CACHE_LIMIT = 1024


def _scoped_chunks(scope: Scope, documents: Iterable[Document]) -> list[Chunk]:
    return list({
        chunk.source_ref: chunk
        for document in documents
        if (document.user_id, document.kb_id, document.status) == (scope.user_id, scope.kb_id, "COMPLETED")
        for chunk in document.chunks
        if (chunk.kb_id, chunk.doc_id) == (scope.kb_id, document.doc_id)
    }.values())


def rank_source_chunks(scope: Scope, query: str, documents: Iterable[Document], top_k: int) -> list[Chunk]:
    """有词项命中的 Chunk 按 IDF 总和排序，每个共享词只计一次。"""
    query_terms = set(lexical_terms(query))
    if not query_terms or top_k <= 0:
        return []
    tokens = [(chunk, query_terms.intersection(lexical_terms(chunk.content)))
              for chunk in _scoped_chunks(scope, documents)]
    weights = idf_weights(query_terms, (terms for _, terms in tokens))
    candidates = [(sum(weights[term] for term in sorted(terms)), chunk) for chunk, terms in tokens if terms]
    candidates.sort(key=lambda hit: (-hit[0], hit[1].doc_id, hit[1].order, hit[1].chunk_id))
    return [chunk for _, chunk in candidates[:top_k]]


async def _read_documents(scope: Scope) -> list[Document]:
    async def read_detail(doc_id: str) -> Document | None:
        try:
            return await get_document(scope, doc_id)
        except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
            # 列表和详情之间可能发生删除或撤回访问，排除对应文档。
            if is_not_found_error(exc):
                return None
            raise

    ids = list(dict.fromkeys(doc.doc_id for doc in await list_documents(scope) if doc.status == "COMPLETED"))
    documents = []
    for start in range(0, len(ids), 8):
        batch = await asyncio.gather(*(read_detail(doc_id) for doc_id in ids[start:start + 8]))
        documents.extend(document for document in batch if document is not None)
    return documents


async def search_chunks_by_keyword(scope: Scope, query: str, top_k: int) -> list[Chunk]:
    """通过 A02/A01 获取有权访问的正文，在本进程召回和打分。"""
    if top_k <= 0 or not any(lexical_terms(query)):
        return []
    documents = await _read_documents(scope)
    return await asyncio.to_thread(rank_source_chunks, scope, query, documents, top_k)


# 根据查询词分别召回关键词和向量命中，融合排名后返回前 top_k 个原文片段。
async def search_chunks_by_keyword_and_vector(
    scope: Scope, query: str, top_k: int, *, rrf_k: int = 60,
) -> list[Chunk]:
    """并行执行原文 IDF、向量召回，按完整来源标识融合。"""
    if top_k <= 0 or not query.strip():
        return []
    settings = get_settings()
    if settings.embedding_backend == "mock":
        # 开发 Mock 向量不能判断语义，避免给真实关键词排名引入噪声。
        return await search_chunks_by_keyword(scope, query, top_k)
    documents = await _read_documents(scope)
    chunks = _scoped_chunks(scope, documents)
    if not chunks:
        return []

    async def dense() -> list[Chunk]:
        keys = [(settings.embedding_identity, scope, hash_text(chunk.content)) for chunk in chunks]
        available = {key: _vectors[key] for key in dict.fromkeys(keys) if key in _vectors}
        for key in available:
            _vectors.move_to_end(key)
        missing = {key: chunk.content for key, chunk in zip(keys, chunks, strict=True) if key not in available}
        query_vector, *new_vectors = await batch_embed([query, *missing.values()])
        for key, vector in zip(missing, new_vectors, strict=True):
            available[key] = _vectors[key] = unit_vector(vector)
            _vectors.move_to_end(key)
        while len(_vectors) > _VECTOR_CACHE_LIMIT:
            _vectors.popitem(last=False)
        normalized = unit_vector(query_vector)
        scores = await asyncio.to_thread(
            sorted, ((cosine_of_unit_vectors(normalized, available[key]), idx)
                     for idx, key in enumerate(keys)), key=lambda hit: (-hit[0], hit[1]),
        )
        return [chunks[index] for score, index in scores[:top_k] if score > 0]

    keyword, semantic = await asyncio.gather(
        asyncio.to_thread(rank_source_chunks, scope, query, documents, top_k), dense(),
    )
    by_id = {chunk.source_ref.model_dump_json(): chunk for chunk in chunks}
    channels = [
        [RetrievalResult(page_id=chunk.source_ref.model_dump_json(), rank=rank, score=0, channel=channel)
         for rank, chunk in enumerate(results, 1)]
        for channel, results in (("source_keyword", keyword), ("dense", semantic))
    ]
    return [by_id[hit.page_id] for hit in rrf_fusion(*channels, k=rrf_k, top_k=top_k)]
