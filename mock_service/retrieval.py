"""在用户有权访问的模拟文档中检索原文切块，支持关键词与向量混合检索及检索效果测试。"""

import asyncio
import zlib
from collections import Counter, OrderedDict
from heapq import nsmallest
from typing import Any

import numpy as np

from app.clients.embedding_client import batch_embed
from app.config import get_settings
from mock_service import source_index
from app.models import Chunk, Document, RawSearchHit, Scope
from app.retrieval.source import rank_source_chunks
from app.utils.hashing import hash_text
from app.utils.lexical import idf_weights, lexical_terms
from app.utils.vector_math import cosine_of_unit_vectors, unit_vector
from mock_service.repository import list_all_documents, list_documents

_VECTOR_CACHE_LIMIT = 4096
_SPARSE_DIM = 65536
_candidate_vectors: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
_vector_cache_lock = asyncio.Lock()


def _chunk_kind(chunk: Chunk) -> str:
    return "image" if chunk.chart else (chunk.chunk_type or "text").lower()


def _matches_chunk_type(chunk: Chunk, chunk_type: str | None) -> bool:
    if not chunk_type or chunk_type.lower() == "all":
        return True
    return _chunk_kind(chunk) == chunk_type.lower()


def keyword_recall(scope: Scope, query: str, top_k: int) -> list[Chunk]:
    """直接测试 Mock A03 时使用本地关键词 IDF 排序。"""
    return rank_source_chunks(scope, query, list_documents(scope), top_k)


def _keyword_scores(query: str, candidates: list[tuple[Document, Chunk]]) -> list[float]:
    query_terms = set(lexical_terms(query))
    token_sets = [query_terms.intersection(lexical_terms(chunk.content)) for _, chunk in candidates]
    weights = idf_weights(query_terms, token_sets) if query_terms else {}
    max_kw = max((sum(weights[t] for t in terms) for terms in token_sets if terms), default=0.0)
    return [
        (sum(weights[t] for t in sorted(terms)) / max_kw if max_kw > 0 and terms else 0.0)
        for terms in token_sets
    ]


# 按查询词和过滤条件混合检索原文，返回排名靠前的文档、片段及得分。
async def hybrid_search(
    scope: Scope, query: str, top_k: int, *,
    doc_ids: list[str] | None = None, chunk_type: str = "all",
) -> list[tuple[Document, Chunk, float]]:
    """模拟 R01 / A03 的关键词 + 向量两路混合召回。"""
    if top_k <= 0 or not query.strip():
        return []
    allowed_docs = set(doc_ids) if doc_ids else None
    documents = await asyncio.to_thread(list_documents, scope)
    completed_docs = {
        doc.doc_id: doc for doc in documents
        if doc.status == "COMPLETED" and (allowed_docs is None or doc.doc_id in allowed_docs)
    }
    candidates = [
        (doc, chunk)
        for doc in completed_docs.values()
        for chunk in doc.chunks
        if _matches_chunk_type(chunk, chunk_type)
    ]
    if not candidates:
        return []

    settings = get_settings()
    if settings.embedding_backend != "mock":
        kw_scores, (query_vec,) = await asyncio.gather(
            asyncio.to_thread(_keyword_scores, query, candidates), batch_embed([query]),
        )
        if source_index.enabled():
            matched = {i for i, score in enumerate(kw_scores) if score}
            scores, = await asyncio.to_thread(source_index.search, candidates, [query_vec], top_k, rerank=matched)
            vec_scores = [max(0.0, scores.get(i, 0.0)) for i in range(len(candidates))]
        else:
            q_unit = unit_vector(query_vec)
            c_vecs = await _get_candidate_vectors(scope, [chunk for _, chunk in candidates])
            vec_scores = [max(0.0, cosine_of_unit_vectors(q_unit, vec)) for vec in c_vecs]
        combined = [0.65 * kw + 0.35 * vec for kw, vec in zip(kw_scores, vec_scores, strict=True)]
    else:
        combined = await asyncio.to_thread(_keyword_scores, query, candidates)

    scored = [
        (doc, chunk, score)
        for (doc, chunk), score in zip(candidates, combined, strict=True)
        if score > 0
    ]
    scored.sort(key=lambda item: (-item[2], item[0].doc_id, item[1].order, item[1].chunk_id))
    return scored[:top_k]


async def _get_candidate_vectors(scope: Scope, chunks: list[Chunk]) -> list[list[float]]:
    if not chunks:
        return []
    identity = get_settings().embedding_identity
    keys = [(identity, hash_text(chunk.content)) for chunk in chunks]
    # 并发的冷请求共用一次填充。缓存只存向量，列表与权限仍由本次请求重新读取。
    async with _vector_cache_lock:
        available = {key: _candidate_vectors[key] for key in dict.fromkeys(keys) if key in _candidate_vectors}
        for key in available:
            _candidate_vectors.move_to_end(key)
        missing = {key: chunk.content for key, chunk in zip(keys, chunks, strict=True) if key not in available}
        if missing:
            vectors = await batch_embed(list(missing.values()))
            new = dict(zip(missing, map(unit_vector, vectors), strict=True))
            available.update(new)
            _candidate_vectors.update(new)
            while len(_candidate_vectors) > _VECTOR_CACHE_LIMIT:
                _candidate_vectors.popitem(last=False)
        return [available[key] for key in keys]


def _rank_vectors(vector: list[float], top_k: int, chunks: list[Chunk], embeddings: list[list[float]]) -> list[RawSearchHit]:
    query = unit_vector(vector)

    def rank_key(item: tuple[Chunk, float]) -> tuple[float, str, int, str]:
        chunk, score = item
        return -score, chunk.doc_id, chunk.order, chunk.chunk_id

    scored = (
        (chunk, cosine_of_unit_vectors(query, embedding))
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    )
    return [RawSearchHit(chunk=chunk, score=score) for chunk, score in nsmallest(top_k, scored, key=rank_key)]


def _rank_vector_batch(
    vectors: list[list[float]], top_n: int, candidates: list[tuple[Document, Chunk]],
    embeddings: list[list[float]],
) -> list[list[dict[str, Any]]]:
    queries = np.asarray([unit_vector(vector) for vector in vectors], dtype=np.float64)
    matrix = np.asarray(embeddings, dtype=np.float64)
    scores = np.clip(queries @ matrix.T, -1.0, 1.0)
    # 保持单次 P01 的排序规则。稳定排序使分数相同时仍按文档 ID 和切块顺序返回。
    order = sorted(range(len(candidates)), key=lambda i: (
        candidates[i][0].doc_id, candidates[i][1].order, candidates[i][1].chunk_id,
    ))
    results = []
    for row in scores:
        ranked = sorted(order, key=lambda i: -row[i])[:top_n]
        results.append([
            {"doc_obj": candidates[i][0], "chunk_obj": candidates[i][1],
             "distance": float(row[i]), "denseDistance": float(row[i]),
             "sparseDistance": None, "bm25Distance": None}
            for i in ranked
        ])
    return results


async def raw_probe_search_batch(
    vectors: list[list[float]], top_n: int, *, user_id: str | None = None,
) -> list[list[dict[str, Any]]]:
    """本地批量纯向量召回，每批只读取一次当前可见文档。"""
    documents = await asyncio.to_thread(list_all_documents, user_id=user_id)
    candidates = [(doc, chunk) for doc in documents if doc.status == "COMPLETED" for chunk in doc.chunks]
    if not candidates:
        return [[] for _ in vectors]
    if source_index.enabled():
        scores = await asyncio.to_thread(source_index.search, candidates, vectors, top_n)
        return [[{"doc_obj": candidates[i][0], "chunk_obj": candidates[i][1],
                  "distance": row[i], "denseDistance": row[i], "sparseDistance": None, "bm25Distance": None}
                 for i in _rank_indices(row, candidates, top_n)] for row in scores]
    embeddings = await _get_candidate_vectors(
        Scope(user_id=user_id or "probe", kb_id="all"), [chunk for _, chunk in candidates],
    )
    return await asyncio.to_thread(_rank_vector_batch, vectors, top_n, candidates, embeddings)


def _rank_indices(row: dict[int, float], candidates: list[tuple[Document, Chunk]], limit: int) -> list[int]:
    return nsmallest(limit, row, key=lambda i: (
        -row[i], candidates[i][0].doc_id, candidates[i][1].order, candidates[i][1].chunk_id,
    ))


async def vector_recall(
    scope: Scope, vector: list[float], top_k: int, *, exclude_doc_id: str | None = None,
) -> list[RawSearchHit]:
    """从当前范围的已完成文档中返回余弦相似度最高的 Chunk。"""
    documents = await asyncio.to_thread(list_documents, scope)
    candidates = [(doc, c) for doc in documents if doc.doc_id != exclude_doc_id and doc.status == "COMPLETED"
                  for c in doc.chunks]
    if source_index.enabled():
        row, = await asyncio.to_thread(source_index.search, candidates, [vector], top_k)
        return [RawSearchHit(chunk=candidates[i][1], score=row[i]) for i in _rank_indices(row, candidates, top_k)]
    chunks = [chunk for _, chunk in candidates]
    embeddings = await _get_candidate_vectors(scope, chunks)
    return await asyncio.to_thread(_rank_vectors, vector, top_k, chunks, embeddings)


def encode_sparse_text(text: str) -> dict[str, Any]:
    """为 P03 生成确定性的词项稀疏向量表示 {indices, values, dim}。"""
    counts = Counter(lexical_terms(text))
    buckets: dict[int, float] = {}
    for term, count in counts.items():
        idx = zlib.crc32(term.encode("utf-8")) % _SPARSE_DIM
        buckets[idx] = buckets.get(idx, 0.0) + float(count)
    norm = sum(v * v for v in buckets.values()) ** 0.5 or 1.0
    ordered = sorted(buckets.items())
    return {
        "indices": [idx for idx, _ in ordered],
        "values": [round(val / norm, 6) for _, val in ordered],
        "dim": _SPARSE_DIM,
    }


def _sparse_dot(vec_a: dict[str, Any], vec_b: dict[str, Any]) -> float:
    map_a = dict(zip(vec_a.get("indices", []), vec_a.get("values", []), strict=False))
    map_b = dict(zip(vec_b.get("indices", []), vec_b.get("values", []), strict=False))
    return sum(val * map_b.get(idx, 0.0) for idx, val in map_a.items())


async def raw_probe_search(
    *,
    dense_vec: list[float] | None = None,
    sparse_vec: dict[str, Any] | None = None,
    query_text: str | None = None,
    top_n: int = 30,
    dense_weight: float = 0.2,
    sparse_weight: float = 0.5,
    bm25_weight: float = 0.3,
    user_id: str | None = None,
    kb_ids: list[str] | None = None,
    vector_recall_fn=vector_recall,
) -> list[dict[str, Any]]:
    """模拟 P01 raw_search.json：支持三路输入自定义与权重融合。"""
    documents = await asyncio.to_thread(list_all_documents, user_id=user_id, kb_ids=kb_ids)
    completed = [doc for doc in documents if doc.status == "COMPLETED" and doc.chunks]
    if not completed or top_n <= 0:
        return []

    by_scope: dict[Scope, list[Document]] = {}
    for doc in completed:
        by_scope.setdefault(Scope(user_id=doc.user_id, kb_id=doc.kb_id), []).append(doc)

    candidates = [(doc, chunk) for doc in completed for chunk in doc.chunks]
    all_chunks = [chunk for _, chunk in candidates]
    indexed = None

    dense_scores: dict[tuple[str, str, str], float] = {}
    if dense_vec is not None:
        if vector_recall_fn is vector_recall and source_index.enabled():
            limit = len(candidates) if sparse_vec is not None or query_text else top_n
            indexed, = await asyncio.to_thread(source_index.search, candidates, [dense_vec], limit)
        elif vector_recall_fn is vector_recall:
            embeddings = await _get_candidate_vectors(Scope(user_id=user_id or "probe", kb_id="all"), all_chunks)
            hits = await asyncio.to_thread(_rank_vectors, dense_vec, len(all_chunks), all_chunks, embeddings)
            for hit in hits:
                key = (hit.chunk.kb_id, hit.chunk.doc_id, hit.chunk.chunk_id)
                dense_scores[key] = hit.score
        else:
            for scope, scope_docs in by_scope.items():
                total_scope_chunks = sum(len(d.chunks) for d in scope_docs)
                if total_scope_chunks <= 0:
                    continue
                hits = await vector_recall_fn(scope, dense_vec, total_scope_chunks)
                for hit in hits:
                    key = (hit.chunk.kb_id, hit.chunk.doc_id, hit.chunk.chunk_id)
                    dense_scores[key] = hit.score

    sparse_scores: dict[tuple[str, str, str], float] = {}
    if sparse_vec is not None:
        for chunk in all_chunks:
            key = (chunk.kb_id, chunk.doc_id, chunk.chunk_id)
            sparse_scores[key] = _sparse_dot(sparse_vec, encode_sparse_text(chunk.content))

    bm25_scores: dict[tuple[str, str, str], float] = {}
    if query_text and query_text.strip():
        q_terms = set(lexical_terms(query_text))
        if q_terms:
            token_sets = [q_terms.intersection(lexical_terms(c.content)) for c in all_chunks]
            weights = idf_weights(q_terms, token_sets)
            max_bm25 = max((sum(weights[t] for t in terms) for terms in token_sets if terms), default=1.0) or 1.0
            for chunk, terms in zip(all_chunks, token_sets, strict=True):
                if terms:
                    key = (chunk.kb_id, chunk.doc_id, chunk.chunk_id)
                    bm25_scores[key] = sum(weights[t] for t in sorted(terms)) / max_bm25

    active_weights = (
        (dense_weight if dense_vec is not None else 0.0)
        + (sparse_weight if sparse_vec is not None else 0.0)
        + (bm25_weight if (query_text and query_text.strip()) else 0.0)
    )
    if active_weights <= 0:
        active_weights = 1.0

    results: list[tuple[float, Document, Chunk, float | None, float | None, float | None]] = []
    for i, (doc, chunk) in enumerate(candidates):
        key = (chunk.kb_id, chunk.doc_id, chunk.chunk_id)
        d_val = dense_scores.get(key) if dense_vec is not None else None
        if indexed is not None:
            d_val = indexed.get(i)
            if d_val is None and sparse_vec is None and not (query_text and query_text.strip()):
                continue
        s_val = sparse_scores.get(key) if sparse_vec is not None else None
        b_val = bm25_scores.get(key, 0.0) if (query_text and query_text.strip()) else None
        # 若只有单路输入（例如去重只传 denseVec），直接保留该路原始余弦分数，方便阈值对齐。
        active_channels = [
            (val, weight)
            for val, weight, present in (
                (d_val or 0.0, dense_weight, dense_vec is not None),
                (s_val or 0.0, sparse_weight, sparse_vec is not None),
                (b_val or 0.0, bm25_weight, bool(query_text and query_text.strip())),
            )
            if present
        ]
        if not active_channels:
            continue
        if len(active_channels) == 1:
            total_score = active_channels[0][0]
        else:
            total_score = sum(val * weight for val, weight in active_channels) / active_weights
        if dense_vec is None and total_score <= 0:
            continue
        results.append((total_score, doc, chunk, d_val, s_val, b_val))

    results.sort(key=lambda row: (-row[0], row[1].doc_id, row[2].order, row[2].chunk_id))
    return [
        {
            "doc_obj": doc,
            "chunk_obj": chunk,
            "distance": score,
            "denseDistance": d_val,
            "sparseDistance": s_val,
            "bm25Distance": b_val,
        }
        for score, doc, chunk, d_val, s_val, b_val in results[:top_n]
    ]
