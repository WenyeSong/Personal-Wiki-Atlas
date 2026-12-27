"""模拟上游检索探针接口（P01–P03），支持按向量或文本检索原文和生成稀疏向量。"""

from secrets import compare_digest
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Header, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from app.config import get_settings
from app.models import NonEmpty, Scope
from mock_service.retrieval import encode_sparse_text, raw_probe_search, raw_probe_search_batch, vector_recall
from mock_service.wire import rag_envelope, serialize_chunk

router = APIRouter(prefix="/api/pressure")


def _verify_pressure_key(x_pressure_key: str) -> None:
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode or not settings.enable_pressure:
        raise HTTPException(501, "本地 Pressure Mock 未启用")
    expected = settings.pressure_api_key.get_secret_value()
    if not expected or not compare_digest(x_pressure_key.encode(), expected.encode()):
        raise HTTPException(403, "Pressure 鉴权失败")


class SparseVecInput(BaseModel):
    indices: list[int] = Field(default_factory=list)
    values: list[FiniteFloat] = Field(default_factory=list)
    dim: int = Field(gt=0)


class RawSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dense_vec: list[FiniteFloat] | None = Field(None, alias="denseVec")
    sparse_vec: SparseVecInput | None = Field(None, alias="sparseVec")
    query_text: str | None = Field(None, alias="queryText")
    top_n: int = Field(30, alias="topN", gt=0)
    dense_weight: FiniteFloat = Field(0.2, alias="denseWeight", ge=0)
    sparse_weight: FiniteFloat = Field(0.5, alias="sparseWeight", ge=0)
    bm25_weight: FiniteFloat = Field(0.3, alias="bm25Weight", ge=0)
    collection_name: str = Field("kb_chunks", alias="collectionName")


# 按请求中的向量和范围检索原文，返回按接口格式序列化的命中记录。
@router.post("/raw_search.json")
async def raw_search(
    body: RawSearchRequest,
    request: Request,
    x_pressure_key: str = Header(default=""),
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> dict[str, Any]:
    """Mock 接口 P01：纯向量库探针，三路输入及权重可自定义。"""
    _verify_pressure_key(x_pressure_key)
    settings = get_settings()
    if body.dense_vec is not None:
        if len(body.dense_vec) != settings.embedding_dim or not any(body.dense_vec):
            raise HTTPException(422, "向量维度不符或向量为零")
    if body.dense_vec is None and body.sparse_vec is None and not (body.query_text and body.query_text.strip()):
        return rag_envelope([])

    try:
        rows = await raw_probe_search(
            dense_vec=body.dense_vec,
            sparse_vec=body.sparse_vec.model_dump() if body.sparse_vec else None,
            query_text=body.query_text,
            top_n=body.top_n,
            dense_weight=body.dense_weight,
            sparse_weight=body.sparse_weight,
            bm25_weight=body.bm25_weight,
            user_id=x_user_id,
            vector_recall_fn=vector_recall,
        )
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 429:
            raise
        raise HTTPException(503, "P01 的 Embedding 服务暂时限流") from None

    return rag_envelope(_serialize_probe_rows(rows, str(request.base_url).rstrip("/")))


def _serialize_probe_rows(rows: list[dict[str, Any]], base_url: str) -> list[dict[str, Any]]:
    data = []
    for idx, row in enumerate(rows, 1):
        doc = row["doc_obj"]
        chunk = row["chunk_obj"]
        scope = Scope(user_id=doc.user_id, kb_id=doc.kb_id)
        item = serialize_chunk(scope, doc, chunk, base_url=base_url, chunk_index=idx, score=row["distance"])
        item["distance"] = row["distance"]
        item["denseDistance"] = row["denseDistance"]
        item["sparseDistance"] = row["sparseDistance"]
        item["bm25Distance"] = row["bm25Distance"]
        data.append(item)
    return data


class RawSearchBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dense_vectors: list[list[FiniteFloat]] = Field(alias="denseVectors", min_length=1, max_length=128)
    top_n: int = Field(30, alias="topN", gt=0)
    collection_name: str = Field("kb_chunks", alias="collectionName")


@router.post("/raw_search_batch.json")
async def raw_search_batch(
    body: RawSearchBatchRequest,
    request: Request,
    x_pressure_key: str = Header(default=""),
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> dict[str, Any]:
    """本地 Mock 扩展：批量纯向量检索，结果与逐次 P01 一致。"""
    _verify_pressure_key(x_pressure_key)
    settings = get_settings()
    if any(len(vector) != settings.embedding_dim or not any(vector) for vector in body.dense_vectors):
        raise HTTPException(422, "向量维度不符或向量为零")
    try:
        batches = await raw_probe_search_batch(body.dense_vectors, body.top_n, user_id=x_user_id)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code != 429:
            raise
        raise HTTPException(503, "P01 的 Embedding 服务暂时限流") from None
    base_url = str(request.base_url).rstrip("/")
    return rag_envelope([_serialize_probe_rows(rows, base_url) for rows in batches])


class EncodeSparseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: NonEmpty


@router.post("/encode_sparse.json")
def encode_sparse(body: EncodeSparseRequest, x_pressure_key: str = Header(default="")) -> dict[str, Any]:
    """Mock 接口 P03：把一句话编码为稀疏向量 {indices, values, dim}。"""
    _verify_pressure_key(x_pressure_key)
    return rag_envelope({"sparseVec": encode_sparse_text(body.text)})


class PressureSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: NonEmpty
    kb_ids: list[NonEmpty] = Field(alias="kbIds", min_length=1)
    top_k: int = Field(10, alias="topK", gt=0)
    dense_weight: FiniteFloat = Field(0.2, alias="denseWeight", ge=0)
    sparse_weight: FiniteFloat = Field(0.5, alias="sparseWeight", ge=0)
    bm25_weight: FiniteFloat = Field(0.3, alias="bm25Weight", ge=0)
    similarity_threshold: FiniteFloat = Field(0.0, alias="similarityThreshold")


# 根据请求体和请求头校验访问范围并检索，返回命中片段及总数。
@router.post("/search.json")
async def pressure_search(
    body: PressureSearchRequest,
    request: Request,
    x_pressure_key: str = Header(default=""),
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> dict[str, Any]:
    """Mock 接口 P02：服务端自动编码文本的三路检索简化版。"""
    _verify_pressure_key(x_pressure_key)
    settings = get_settings()
    dense_vec = None
    if body.dense_weight > 0 and settings.embedding_backend != "mock":
        from app.clients.embedding_client import batch_embed
        dense_vec, = await batch_embed([body.query])
    sparse_vec = encode_sparse_text(body.query) if body.sparse_weight > 0 else None
    query_text = body.query if body.bm25_weight > 0 else None

    rows = await raw_probe_search(
        dense_vec=dense_vec,
        sparse_vec=sparse_vec,
        query_text=query_text,
        top_n=body.top_k,
        dense_weight=body.dense_weight,
        sparse_weight=body.sparse_weight,
        bm25_weight=body.bm25_weight,
        user_id=x_user_id,
        kb_ids=body.kb_ids,
        vector_recall_fn=vector_recall,
    )
    base_url = str(request.base_url).rstrip("/")
    chunks = []
    for idx, row in enumerate(rows, 1):
        if row["distance"] < body.similarity_threshold:
            continue
        doc = row["doc_obj"]
        chunk = row["chunk_obj"]
        scope = Scope(user_id=doc.user_id, kb_id=doc.kb_id)
        item = serialize_chunk(scope, doc, chunk, base_url=base_url, chunk_index=idx, score=row["distance"])
        item["distance"] = row["distance"]
        chunks.append(item)
    return rag_envelope({"total": len(chunks), "chunks": chunks})
