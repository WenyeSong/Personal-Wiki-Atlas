"""调用上游知识库接口，管理知识库和文档、检索原文切块并读取摘要。

统一处理 A01–A08、R01–R04 和 P01–P03 的响应校验、分页和数据转换。
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from datetime import datetime
from typing import Any, Literal
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.config import get_settings
from app.models import ChartEvidence, Chunk, Document, RawSearchHit, Scope
from app.utils.logger import timed_event
from app.utils import embedding_usage

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


class KnowledgeError(RuntimeError):
    """知识库返回失败或不符合约定的数据。"""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


class KnowledgeNotFoundError(KnowledgeError):
    """上游明确返回知识库、文档或摘要不存在（如 DOCUMENT_NOT_FOUND / NOT_FOUND）。"""


class KnowledgeConflictError(KnowledgeError):
    """上游返回同名冲突或状态冲突（如 DUPLICATE_DOCUMENT_NAME）。"""


def is_not_found_error(exc: BaseException) -> bool:
    return isinstance(exc, KnowledgeNotFoundError) or (
        isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 404
    )


class DocumentListPage(BaseModel):
    total: int = 0
    total_pages: int = 0
    page_num: int = 1
    page_size: int = 10
    docs: list[Document] = Field(default_factory=list)


AGGREGATOR = "/api/knowledgecorpus"
RAG = "/api/kb/document"
PRESSURE = "/api/pressure"

_NOT_FOUND_CODES = {"DOCUMENT_NOT_FOUND", "NOT_FOUND", "KB_NOT_FOUND", "404"}
_CONFLICT_CODES = {"DUPLICATE_DOCUMENT_NAME", "ALREADY_EXISTS", "CONFLICT", "409"}


def _service_headers(path: str, scope: Scope | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    settings = get_settings()
    headers: dict[str, str] = {}
    if path.startswith("/api/kb/"):
        token = settings.rag_bearer_token.get_secret_value()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    elif path.startswith(AGGREGATOR):
        token = settings.aggregator_bearer_token.get_secret_value()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    if scope is not None:
        headers.setdefault("X-User-Id", scope.user_id)
    if extra:
        headers.update(extra)
    return headers


def _expected_success_code(path: str) -> str:
    # rag 层（/api/kb/* 与 /api/pressure/*）成功 code 为 "200"，aggregate 层成功 code 为 "0000"。
    if path.startswith("/api/kb/") or path.startswith(PRESSURE):
        return "200"
    return "0000"


def _unwrap_envelope(result: Any, path: str) -> Any:
    if not isinstance(result, dict):
        raise KnowledgeError(f"知识库响应结构无效（{path}）")
    code = str(result.get("code", ""))
    message = str(result.get("message") or f"知识库调用失败（{path}）")
    if code == _expected_success_code(path):
        if "data" not in result:
            raise KnowledgeError(f"知识库响应缺少 data 字段（{path}）", code=code)
        return result["data"]
    if code in _NOT_FOUND_CODES:
        raise KnowledgeNotFoundError(message, code=code)
    if code in _CONFLICT_CODES:
        raise KnowledgeConflictError(message, code=code)
    raise KnowledgeError(f"{message}（code={code or 'unknown'}）", code=code or None)


# 发送带鉴权信息的请求，记录向量用量并按上游服务校验业务响应。
async def _post_json(
    base_url: str,
    path: str,
    payload: dict[str, Any],
    *,
    scope: Scope | None = None,
    headers: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> Any:
    settings = get_settings()
    merged_headers = _service_headers(path, scope=scope, extra=headers)
    async with (nullcontext(client) if client is not None else httpx.AsyncClient(timeout=settings.timeout_seconds)) as http:
        response = None
        try:
            response = await http.post(f"{base_url.rstrip('/')}{path}", headers=merged_headers or None, json=payload)
        finally:
            if path in embedding_usage.RETRIEVAL_PATHS:
                header = response.headers.get(embedding_usage.HEADER) if response is not None else None
                embedding_usage.merge_retrieval_usage(header)
        if response.status_code == 404:
            raise KnowledgeNotFoundError(f"资源不存在（{path}）", code="404")
        if response.status_code == 409:
            raise KnowledgeConflictError(f"资源冲突（{path}）", code="409")
        response.raise_for_status()
    try:
        result = response.json()
    except ValueError as exc:
        raise KnowledgeError(f"知识库响应不是有效 JSON（{path}）") from exc
    return _unwrap_envelope(result, path)


async def _mock_request(
    base_url: str,
    path: str,
    scope: Scope,
    *,
    headers: dict[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
    **params: Any,
) -> Any:
    """带 userId/kbId 范围字段发送标准 POST JSON 请求，兼容旧测试替身签名。"""
    payload = {"userId": scope.user_id, "kbId": scope.kb_id, **{k: v for k, v in params.items() if v is not None}}
    return await _post_json(base_url, path, payload, scope=scope, headers=headers, client=client)


def _parse_time(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(text, fmt).replace(tzinfo=SHANGHAI_TZ)
        except ValueError:
            continue
    try:
        parsed = datetime.fromisoformat(text)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=SHANGHAI_TZ)
    except ValueError:
        return None


def _extract_headings(metadata: dict[str, Any], row: dict[str, Any]) -> list[str]:
    raw_path = metadata.get("headingPath")
    if isinstance(raw_path, list):
        return [str(item) for item in raw_path if str(item).strip()]
    if isinstance(raw_path, str) and raw_path.strip():
        return [raw_path.strip()]
    title = metadata.get("title")
    if isinstance(title, str) and title.strip():
        return [part.strip() for part in title.split(" / ") if part.strip()]
    legacy = row.get("heading_path")
    if isinstance(legacy, list):
        return [str(item) for item in legacy if str(item).strip()]
    return []


# 核对切块所属知识库和文档，再统一原文位置、标题和分数。
def _parse_chunk(
    row: Any,
    scope: Scope,
    *,
    fallback_doc_id: str | None = None,
    require_declared_kb: bool = False,
    skip_empty_content: bool = False,
) -> Chunk | None:
    if not isinstance(row, dict):
        raise KnowledgeError("上游返回了无效的 Chunk 结构")
    doc_info = row.get("doc") or {}
    if not isinstance(doc_info, dict):
        raise KnowledgeError("Chunk 中的 doc 来源字段无效")

    declared_kbs = [item for item in (doc_info.get("kbId"), row.get("kbId"), row.get("kb_id")) if item is not None]
    if require_declared_kb and not declared_kbs:
        raise KnowledgeError("检索返回的 Chunk 缺少知识库归属标识")
    if any(item != scope.kb_id for item in declared_kbs):
        raise KnowledgeError("上游返回超出当前知识库的 Chunk")

    doc_id = doc_info.get("docId") or row.get("docId") or row.get("doc_id") or fallback_doc_id
    if fallback_doc_id is not None and doc_id != fallback_doc_id:
        raise KnowledgeError("Chunk 的文档归属与请求不一致")

    content = row.get("content")
    if skip_empty_content and (not content or (isinstance(content, str) and not content.strip())):
        return None

    metadata = row.get("metadata") or {}
    if not isinstance(metadata, dict):
        metadata = {}

    chunk_id = row.get("chunkId", row.get("chunk_id"))
    # 使用 chunkIndex 表示原文位置，chunkId 只在没有顺序字段时兜底。
    raw_order = metadata.get("order", row.get("order"))
    index = row.get("chunkIndex")
    if isinstance(index, (int, str)) and str(index).isdecimal():
        raw_order = int(index)
    if isinstance(raw_order, int):
        order = raw_order
    elif chunk_id is not None and str(chunk_id).isdigit():
        order = int(str(chunk_id))
    else:
        order = 0

    raw_chart = metadata.get("chart") if "chart" in metadata else row.get("chart")
    chart = ChartEvidence.model_validate(raw_chart) if raw_chart is not None else None
    chunk_type = str(row.get("chunkType") or metadata.get("type") or row.get("chunk_type") or ("image" if chart else "text")).lower()
    resource_url = row.get("resourceUrl") or row.get("resource_url") or None

    score: float | None = None
    raw_score = row.get("score") if row.get("score") is not None else row.get("distance")
    if raw_score is not None:
        try:
            score = float(raw_score)
        except (TypeError, ValueError):
            score = None

    try:
        return Chunk(
            kb_id=scope.kb_id,
            doc_id=doc_id,
            chunk_id=chunk_id,
            content=content,
            order=order,
            chunk_type=chunk_type,
            heading_path=_extract_headings(metadata, row),
            chart=chart,
            resource_url=resource_url if isinstance(resource_url, str) and resource_url.strip() else None,
            score=score,
        )
    except ValidationError as exc:
        raise KnowledgeError("Chunk 缺少有效的正文或引用标识") from exc


def _parse_document(
    raw_doc: Any,
    scope: Scope,
    *,
    raw_chunks: list[Any] | None = None,
    archived_chunks: list[Any] | None = None,
    expected_doc_id: str | None = None,
) -> Document:
    if not isinstance(raw_doc, dict):
        raise KnowledgeError("上游返回的文档结构无效")

    declared_user = raw_doc.get("userId") or raw_doc.get("user_id")
    declared_kb = raw_doc.get("kbId") or raw_doc.get("kb_id")
    if (declared_user is not None and declared_user != scope.user_id) or (
        declared_kb is not None and declared_kb != scope.kb_id
    ):
        raise KnowledgeError("文档超出当前访问范围")

    doc_id = raw_doc.get("docId") or raw_doc.get("doc_id")
    if expected_doc_id is not None and doc_id != expected_doc_id:
        raise KnowledgeError("响应中的 docId 与请求不一致")

    doc_url_raw = raw_doc.get("docUrl") if "docUrl" in raw_doc else raw_doc.get("doc_url")
    doc_url = doc_url_raw.strip() if isinstance(doc_url_raw, str) and doc_url_raw.strip() else None
    original_available = bool(doc_url) or bool(raw_doc.get("original_available"))

    error_raw = raw_doc.get("errorMessage") if "errorMessage" in raw_doc else raw_doc.get("processing_error")
    processing_error = error_raw.strip() if isinstance(error_raw, str) and error_raw.strip() else None

    content_time_raw = raw_doc.get("contentTime") if "contentTime" in raw_doc else raw_doc.get("content_time")
    expire_time_raw = raw_doc.get("expireTime") if "expireTime" in raw_doc else raw_doc.get("expire_time")
    upload_time_raw = raw_doc.get("uploadTime") or raw_doc.get("uploaded_at")

    chunks = [
        chunk
        for item in (raw_chunks if raw_chunks is not None else (raw_doc.get("chunks") or []))
        if (chunk := _parse_chunk(item, scope, fallback_doc_id=doc_id)) is not None
    ]
    chunk_count = raw_doc.get("chunkCount", raw_doc.get("chunk_count"))
    if chunk_count is None and raw_chunks is not None:
        chunk_count = len(chunks)

    try:
        return Document(
            user_id=scope.user_id,
            kb_id=scope.kb_id,
            original_available=original_available,
            doc_id=doc_id,
            doc_name=raw_doc.get("docName") or raw_doc.get("doc_name"),
            doc_url=doc_url,
            doc_visibility_type=raw_doc.get("docVisibilityType") or raw_doc.get("doc_visibility_type") or "PRIVATE",
            content_time=content_time_raw.strip() if isinstance(content_time_raw, str) and content_time_raw.strip() else None,
            expire_time=expire_time_raw.strip() if isinstance(expire_time_raw, str) and expire_time_raw.strip() else None,
            chunk_count=int(chunk_count) if chunk_count is not None else None,
            source_type=raw_doc.get("sourceType") or raw_doc.get("source_type") or "owned",
            doc_summary=str(raw_doc.get("docSummary") or raw_doc.get("doc_summary") or ""),
            doc_tags=list(raw_doc.get("docTags") or raw_doc.get("doc_tags") or []),
            uploaded_at=_parse_time(upload_time_raw),
            status=raw_doc.get("status"),
            chunks=chunks,
            archived_chunks=[chunk for item in (archived_chunks or raw_doc.get("archived_chunks") or [])
                             if (chunk := _parse_chunk(item, scope, fallback_doc_id=doc_id)) is not None],
            parse_revision=raw_doc.get("parseRevision", raw_doc.get("parse_revision", 0)),
            processing_error=processing_error,
            parse_progress=raw_doc.get("parseProgress") or raw_doc.get("parse_progress"),
            profile_status=raw_doc.get("profileStatus") or raw_doc.get("profile_status"),
            file_size_bytes=raw_doc.get("fileSizeBytes", raw_doc.get("file_size_bytes")),
            page_count=raw_doc.get("pageCount", raw_doc.get("page_count")),
            page_count_source=raw_doc.get("pageCountSource", raw_doc.get("page_count_source")),
        )
    except ValidationError as exc:
        raise KnowledgeError("上游返回的文档字段不符合契约") from exc


def _resolve_resource_url(url: str) -> str:
    if url.startswith(("http://", "https://")):
        return url
    return f"{get_settings().aggregator_base_url.rstrip('/')}/{url.lstrip('/')}"


# ==================== 一、取数层接口 ====================

# 按知识库、查询词和筛选条件召回原文，返回去重后最多 top_k 个片段。
async def recall_chunks(
    scope: Scope,
    query: str,
    top_k: int = 50,
    *,
    doc_ids: list[str] | None = None,
    chunk_type: Literal["TEXT", "TABLE", "IMAGE", "ALL"] = "ALL",
    start_time: str | None = None,
    end_time: str | None = None,
    doc_recommend_mode: str = "disabled",
) -> list[Chunk]:
    """上游接口 A03：POST /api/knowledgecorpus/retrieval/recall.json 向量召回入口。"""
    if top_k <= 0 or not query.strip():
        return []
    kb_config: dict[str, Any] = {
        "kbId": scope.kb_id,
        "chunkType": chunk_type,
        "docRecommendMode": doc_recommend_mode,
        "weight": 1.0,
    }
    if doc_ids is not None:
        kb_config["docIds"] = doc_ids
    if start_time is not None:
        kb_config["startTime"] = start_time
    if end_time is not None:
        kb_config["endTime"] = end_time

    payload = {
        "userId": scope.user_id,
        "query": query,
        "topN": str(top_k),
        "kbConfigs": [kb_config],
    }
    data = await _post_json(
        get_settings().aggregator_base_url, f"{AGGREGATOR}/retrieval/recall.json", payload, scope=scope,
    )
    if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
        raise KnowledgeError("A03 recall.json 未返回 data.chunks")
    deduped: dict[ Any, Chunk] = {}
    for row in data["chunks"]:
        chunk = _parse_chunk(row, scope, require_declared_kb=True, skip_empty_content=True)
        if chunk is not None:
            deduped.setdefault(chunk.source_ref, chunk)
    return list(deduped.values())[:top_k]


async def recall_chunks_via_r01(
    scope: Scope,
    query: str,
    top_k: int,
    *,
    doc_ids: list[str] | None = None,
    chunk_type: Literal["all", "text", "table", "image"] = "all",
    doc_recommend_mode: Literal["disabled", "enabled", "hybrid"] | None = None,
) -> list[Chunk]:
    """上游接口 R01：POST /api/kb/document/chunks/query.json 底层向量+关键词混合检索。"""
    if top_k <= 0 or not query.strip():
        return []
    payload: dict[str, Any] = {
        "userId": scope.user_id,
        "kbIds": [scope.kb_id],
        "query": query,
        "topN": str(min(top_k, 100)),
        "chunkType": chunk_type,
    }
    if doc_ids is not None:
        payload["docIds"] = doc_ids
    if doc_recommend_mode is not None:
        payload["docRecommendMode"] = doc_recommend_mode

    data = await _post_json(get_settings().rag_base_url, f"{RAG}/chunks/query.json", payload, scope=scope)
    if not isinstance(data, dict) or not isinstance(data.get("chunks"), list):
        raise KnowledgeError("R01 未返回 data.chunks")

    chunks: dict[Any, Chunk] = {}
    for row in data["chunks"]:
        chunk = _parse_chunk(row, scope, require_declared_kb=True, skip_empty_content=True)
        if chunk is not None:
            chunks.setdefault(chunk.source_ref, chunk)
    return list(chunks.values())[:min(top_k, 100)]


# 按知识库范围和通道权重检索向量及文本，返回过滤后的原文命中记录。
async def raw_search(
    scope: Scope,
    vector: list[float] | None = None,
    top_k: int = 30,
    *,
    exclude_doc_id: str | None = None,
    sparse_vec: dict[str, Any] | None = None,
    query_text: str | None = None,
    dense_weight: float | None = None,
    sparse_weight: float | None = None,
    bm25_weight: float | None = None,
    collection_name: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[RawSearchHit]:
    """上游接口 P01：POST /api/pressure/raw_search.json 三路可自定义探针。

    P01 无 kbId / excludeDocId 入参，由客户端在响应中按当前知识库和排除文档过滤。
    """
    settings = get_settings()
    key = settings.pressure_api_key.get_secret_value()
    if not settings.enable_pressure or not key:
        raise KnowledgeError("P01 需要启用 Pressure 并配置专用 Key")

    only_dense = vector is not None and sparse_vec is None and not (query_text and query_text.strip())
    request_top_n = max(top_k * 4, top_k + 20) if exclude_doc_id else max(top_k * 2, top_k)
    payload: dict[str, Any] = {
        "topN": request_top_n,
        "denseWeight": (1.0 if only_dense else 0.2) if dense_weight is None else dense_weight,
        "sparseWeight": (0.0 if only_dense else 0.5) if sparse_weight is None else sparse_weight,
        "bm25Weight": (0.0 if only_dense else 0.3) if bm25_weight is None else bm25_weight,
        "collectionName": collection_name or settings.source_collection,
    }
    if vector is not None:
        payload["denseVec"] = vector
    if sparse_vec is not None:
        payload["sparseVec"] = sparse_vec
    if query_text is not None:
        payload["queryText"] = query_text

    with timed_event("ingest.p01", success_level=logging.DEBUG, exclude_doc_id=exclude_doc_id, top_k=top_k) as event:
        data = await _post_json(
            settings.pressure_base_url,
            f"{PRESSURE}/raw_search.json",
            payload,
            scope=scope,
            headers={"X-Pressure-Key": key},
            client=client,
        )
        hits = _parse_raw_search_hits(data, scope, top_k, exclude_doc_id)
        event["hits"] = len(hits)
    return hits


def _parse_raw_search_hits(data: Any, scope: Scope, top_k: int, exclude_doc_id: str | None) -> list[RawSearchHit]:
    rows = data.get("chunks") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise KnowledgeError("P01 未返回切块列表")

    hits: list[RawSearchHit] = []
    for row in rows:
        if not isinstance(row, dict):
            raise KnowledgeError("P01 返回无效的切块条目")
        # P01 为底层集合全量探针，过滤掉非当前知识库及待排除的自身文档切块
        doc_info = row.get("doc") or {}
        row_kb = doc_info.get("kbId") if isinstance(doc_info, dict) else None
        row_kb = row_kb or row.get("kbId") or row.get("kb_id")
        if row_kb != scope.kb_id:
            continue
        chunk = _parse_chunk(row, scope, require_declared_kb=True)
        if chunk is None or (exclude_doc_id is not None and chunk.doc_id == exclude_doc_id):
            continue
        raw_dist = row.get("distance", row.get("denseDistance", row.get("score", 0.0)))
        score = max(-1.0, min(1.0, float(raw_dist)))
        hits.append(RawSearchHit(chunk=chunk, score=score))
        if len(hits) >= top_k:
            break
    return hits


async def raw_search_batch(
    scope: Scope, vectors: list[list[float]], top_k: int, *, exclude_doc_id: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> list[list[RawSearchHit]]:
    """本地 Mock 批量扩展，保留原 P01 的 topN、范围和自身文档过滤规则。"""
    settings = get_settings()
    key = settings.pressure_api_key.get_secret_value()
    if settings.app_env != "local" or not settings.mock_mode or not settings.enable_pressure or not key:
        raise KnowledgeError("批量 P01 仅支持已启用 Pressure 的本地 Mock")
    request_top_n = max(top_k * 4, top_k + 20) if exclude_doc_id else max(top_k * 2, top_k)
    data = await _post_json(
        settings.pressure_base_url, f"{PRESSURE}/raw_search_batch.json",
        {"denseVectors": vectors, "topN": request_top_n, "collectionName": settings.source_collection},
        scope=scope, headers={"X-Pressure-Key": key}, client=client,
    )
    if not isinstance(data, list) or len(data) != len(vectors):
        raise KnowledgeError("批量 P01 返回的查询结果数量不符")
    return [_parse_raw_search_hits(rows, scope, top_k, exclude_doc_id) for rows in data]


async def encode_sparse(scope: Scope, text: str) -> dict[str, Any]:
    """上游接口 P03：POST /api/pressure/encode_sparse.json 生成稀疏向量 {indices, values, dim}。"""
    settings = get_settings()
    key = settings.pressure_api_key.get_secret_value()
    if not settings.enable_pressure or not key:
        raise KnowledgeError("P03 需要启用 Pressure 并配置专用 Key")
    data = await _post_json(
        settings.pressure_base_url,
        f"{PRESSURE}/encode_sparse.json",
        {"text": text},
        scope=scope,
        headers={"X-Pressure-Key": key},
    )
    if not isinstance(data, dict) or not isinstance(data.get("sparseVec"), dict):
        raise KnowledgeError("P03 未返回 sparseVec")
    return data["sparseVec"]


async def pressure_search(
    scope: Scope,
    query: str,
    top_k: int = 10,
    *,
    dense_weight: float = 0.2,
    sparse_weight: float = 0.5,
    bm25_weight: float = 0.3,
    similarity_threshold: float = 0.0,
) -> list[Chunk]:
    """上游接口 P02：POST /api/pressure/search.json 服务端自动编码三路检索。"""
    settings = get_settings()
    key = settings.pressure_api_key.get_secret_value()
    if not settings.enable_pressure or not key:
        raise KnowledgeError("P02 需要启用 Pressure 并配置专用 Key")
    payload = {
        "query": query,
        "kbIds": [scope.kb_id],
        "topK": top_k,
        "denseWeight": dense_weight,
        "sparseWeight": sparse_weight,
        "bm25Weight": bm25_weight,
        "similarityThreshold": similarity_threshold,
    }
    data = await _post_json(
        settings.pressure_base_url,
        f"{PRESSURE}/search.json",
        payload,
        scope=scope,
        headers={"X-Pressure-Key": key},
    )
    rows = data.get("chunks") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise KnowledgeError("P02 未返回候选切块")
    return [
        chunk for row in rows
        if (chunk := _parse_chunk(row, scope, require_declared_kb=True, skip_empty_content=True)) is not None
    ][:top_k]


async def get_all_chunks(scope: Scope, doc_id: str) -> list[Chunk]:
    """上游接口 R02：先经 A01 验权，再调 POST /api/kb/document/chunks/list.json 拉取全部切块。"""
    await get_document(scope, doc_id, with_chunks=False)
    data = await _mock_request(get_settings().rag_base_url, f"{RAG}/chunks/list.json", scope, docId=doc_id)
    rows = data.get("chunks") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise KnowledgeError("R02 未返回 data.chunks")
    chunks = [
        chunk for row in rows
        if (chunk := _parse_chunk(row, scope, fallback_doc_id=doc_id)) is not None
    ]
    return sorted(chunks, key=lambda c: (c.order, c.chunk_id))


# ==================== 二、知识库与文档元数据/管理接口 ====================

async def get_kb_config(scope: Scope) -> dict[str, Any]:
    """上游接口 A04：POST /api/knowledgecorpus/kbmanage/detail.json 查询知识库详情与存量统计。"""
    data = await _mock_request(get_settings().aggregator_base_url, f"{AGGREGATOR}/kbmanage/detail.json", scope)
    if not isinstance(data, dict):
        raise KnowledgeNotFoundError("当前范围内无此知识库", code="NOT_FOUND")
    declared_kb = data.get("kbId")
    if declared_kb is not None and declared_kb != scope.kb_id:
        raise KnowledgeError("知识库详情返回的 kbId 与请求不一致")
    return data


async def create_kb(
    user_id: str,
    kb_name: str,
    *,
    kb_type: str = "general",
    kb_description: str = "",
    kb_id: str | None = None,
    **config_params: Any,
) -> dict[str, Any]:
    """A04 同组接口：POST /api/knowledgecorpus/kbmanage/create.json 创建个人知识库。"""
    payload: dict[str, Any] = {
        "userId": user_id,
        "kbName": kb_name,
        "kbType": kb_type,
        "kbDescription": kb_description,
        **{k: v for k, v in config_params.items() if v is not None},
    }
    if kb_id is not None:
        payload["kbId"] = kb_id
    data = await _post_json(get_settings().aggregator_base_url, f"{AGGREGATOR}/kbmanage/create.json", payload)
    if not isinstance(data, dict) or "kbId" not in data:
        raise KnowledgeError("创建知识库未返回 kbId")
    return data


async def update_kb_config(scope: Scope, **changes: Any) -> dict[str, Any]:
    """A04 同组接口：POST /api/knowledgecorpus/kbmanage/updateConfig.json 更新知识库检索配置。"""
    data = await _mock_request(
        get_settings().aggregator_base_url, f"{AGGREGATOR}/kbmanage/updateConfig.json", scope, **changes,
    )
    if not isinstance(data, dict):
        raise KnowledgeError("更新知识库配置返回无效结果")
    return data


async def delete_kb(scope: Scope) -> int:
    """A04 同组接口：POST /api/knowledgecorpus/kbmanage/delete.json 删除知识库。"""
    data = await _mock_request(get_settings().aggregator_base_url, f"{AGGREGATOR}/kbmanage/delete.json", scope)
    if not isinstance(data, dict):
        raise KnowledgeError("删除知识库返回无效结果")
    return int(data.get("deletedDocsCount", 0))


# 按知识库、页码和过滤条件查询文档，返回当页文档、总数和总页数。
async def list_documents_page(
    scope: Scope,
    *,
    page_num: int = 1,
    page_size: int = 50,
    start_time: str | None = None,
    end_time: str | None = None,
    content_start_time: str | None = None,
    content_end_time: str | None = None,
    status: list[str] | None = None,
    doc_ids: list[str] | None = None,
) -> DocumentListPage:
    """上游接口 A02：单页调用 POST /api/knowledgecorpus/docmanage/list.json。"""
    data = await _mock_request(
        get_settings().aggregator_base_url,
        f"{AGGREGATOR}/docmanage/list.json",
        scope,
        pageNum=page_num,
        pageSize=page_size,
        startTime=start_time,
        endTime=end_time,
        contentStartTime=content_start_time,
        contentEndTime=content_end_time,
        status=status,
        docIds=doc_ids,
    )
    if isinstance(data, list):
        # 兼容极简列表替身
        docs = [_parse_document(item, scope) for item in data]
        return DocumentListPage(total=len(docs), total_pages=1 if docs else 0, page_num=1, page_size=len(docs) or page_size, docs=docs)
    if not isinstance(data, dict) or not isinstance(data.get("docs"), list):
        raise KnowledgeError("A02 list.json 未返回分页 docs 数组")
    docs = [_parse_document(item, scope) for item in data["docs"]]
    return DocumentListPage(
        total=int(data.get("total", len(docs))),
        total_pages=int(data.get("totalPages", 1 if docs else 0)),
        page_num=int(data.get("pageNum", page_num)),
        page_size=int(data.get("pageSize", page_size)),
        docs=docs,
    )


async def list_documents(
    scope: Scope,
    *,
    start_time: str | None = None,
    end_time: str | None = None,
    content_start_time: str | None = None,
    content_end_time: str | None = None,
    status: list[str] | None = None,
    doc_ids: list[str] | None = None,
    page_size: int = 50,
) -> list[Document]:
    """上游接口 A02：自动遍历分页拉取当前范围符合条件的全部文档列表。"""
    results: list[Document] = []
    seen_ids: set[str] = set()
    page_num = 1
    while True:
        page = await list_documents_page(
            scope,
            page_num=page_num,
            page_size=page_size,
            start_time=start_time,
            end_time=end_time,
            content_start_time=content_start_time,
            content_end_time=content_end_time,
            status=status,
            doc_ids=doc_ids,
        )
        for doc in page.docs:
            if doc.doc_id not in seen_ids:
                seen_ids.add(doc.doc_id)
                results.append(doc)
        if not page.docs or page_num >= page.total_pages:
            break
        page_num += 1
    return results


# 根据知识库和文档 ID 返回文档对象，with_chunks 控制是否附带原文片段。
async def get_document(scope: Scope, doc_id: str, *, with_chunks: bool = True) -> Document:
    """上游接口 A01：POST /api/knowledgecorpus/docmanage/detail.json 查询单个文档详情及切块。"""
    data = await _mock_request(
        get_settings().aggregator_base_url,
        f"{AGGREGATOR}/docmanage/detail.json",
        scope,
        docId=doc_id,
        withChunks=with_chunks,
    )
    if not isinstance(data, dict):
        raise KnowledgeNotFoundError("当前范围内无此文档", code="DOCUMENT_NOT_FOUND")
    if "doc" in data:
        raw_chunks = data.get("chunks") if isinstance(data.get("chunks"), list) else []
        return _parse_document(data["doc"], scope, raw_chunks=raw_chunks,
                               archived_chunks=data.get("archivedChunks"), expected_doc_id=doc_id)
    # 兼容直接返回扁平文档字典的单元测试替身
    return _parse_document(data, scope, expected_doc_id=doc_id)


async def get_chunks(scope: Scope, doc_id: str) -> list[Chunk]:
    """通过 A01 获取文档完整切块列表。"""
    return (await get_document(scope, doc_id, with_chunks=True)).chunks


async def get_document_summary(scope: Scope, doc_id: str) -> str:
    """上游接口 R03：POST /api/kb/document/summary/get.json 读取单文档摘要。"""
    data = await _mock_request(get_settings().rag_base_url, f"{RAG}/summary/get.json", scope, docId=doc_id)
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise KnowledgeError("R03 未返回 data.summary")
    content = data["summary"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise KnowledgeNotFoundError("文档摘要为空", code="NOT_FOUND")
    return content


async def batch_get_summaries(scope: Scope, doc_ids: list[str]) -> dict[str, str]:
    """上游接口 R04：POST /api/kb/document/summary/batchGet.json 批量读取文档摘要。"""
    if not doc_ids:
        return {}
    data = await _mock_request(get_settings().rag_base_url, f"{RAG}/summary/batchGet.json", scope, docIds=doc_ids)
    if not isinstance(data, dict) or not isinstance(data.get("summaries"), list):
        raise KnowledgeError("R04 未返回 data.summaries")
    summaries: dict[str, str] = {}
    for item in data["summaries"]:
        if not isinstance(item, dict):
            continue
        doc_id = item.get("doc_id") or item.get("docId")
        content = item.get("content")
        if isinstance(doc_id, str) and doc_id and isinstance(content, str) and content.strip():
            summaries[doc_id] = content
    return summaries


async def stage_file_for_upload(scope: Scope, filename: str, content: bytes) -> str:
    """将待上传字节流提交至文件存储服务并换取受控 docUrl。"""
    settings = get_settings()
    upload_endpoint = settings.file_upload_url.strip()
    if not upload_endpoint:
        if settings.app_env != "local" or not settings.mock_mode:
            raise NotImplementedError("TODO：配置 FILE_UPLOAD_URL 对接文件上传服务以生成 docUrl，或直接调用 upload_documents_by_url()")
        upload_endpoint = f"{settings.aggregator_base_url.rstrip('/')}{AGGREGATOR}/file/upload"

    headers = _service_headers(AGGREGATOR, scope=scope)
    async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
        response = await client.post(
            upload_endpoint,
            headers=headers or None,
            data={"userId": scope.user_id, "kbId": scope.kb_id},
            files={"file": (filename, content)},
        )
        response.raise_for_status()
    data = _unwrap_envelope(response.json(), f"{AGGREGATOR}/file/upload")
    if not isinstance(data, dict) or not isinstance(data.get("docUrl"), str) or not data["docUrl"].strip():
        raise KnowledgeError("文件暂存服务未返回有效的 docUrl")
    return data["docUrl"].strip()


async def upload_documents_by_url(
    scope: Scope,
    docs: list[dict[str, Any]],
    *,
    priority: str | None = None,
) -> list[Document]:
    """上游接口 A05：POST /api/knowledgecorpus/docmanage/upload.json 提交 docs[].docUrl 异步入库。"""
    data = await _mock_request(
        get_settings().aggregator_base_url,
        f"{AGGREGATOR}/docmanage/upload.json",
        scope,
        docs=docs,
        priority=priority,
    )
    if isinstance(data, dict) and isinstance(data.get("docs"), list):
        return [_parse_document(item, scope) for item in data["docs"]]
    if isinstance(data, dict) and ("docId" in data or "doc_id" in data):
        return [_parse_document(data, scope)]
    # 部分 A05 只返回受理数量。仅按受控 URL 和名称精确匹配，避免误关联同名旧文档。
    if docs and isinstance(data, dict) and str(data.get("accepted")) == str(len(docs)):
        visible = await list_documents(scope)
        resolved = []
        for item in docs:
            matches = [doc for doc in visible if doc.doc_url and doc.doc_url == item.get("docUrl")
                       and doc.doc_name == item.get("docName")]
            if len(matches) != 1:
                raise KnowledgeError("上传已受理，请稍后刷新文档列表，无需重复上传")
            resolved.append(matches[0])
        return resolved
    raise KnowledgeError("A05 upload.json 未返回创建的文档信息")


# 将文件名、文件字节和可见范围等信息提交给知识库，返回新建的文档对象。
async def upload_document(
    scope: Scope,
    filename: str,
    content: bytes,
    *,
    doc_visibility_type: str = "PRIVATE",
    content_time: str | None = None,
    expire_time: str | None = None,
    doc_scopes: list[str] | None = None,
    priority: str | None = None,
) -> Document:
    """两段式上传：先将字节暂存为受控 docUrl，再按标准 A05 JSON 契约提交异步解析。"""
    doc_url = await stage_file_for_upload(scope, filename, content)
    doc_item: dict[str, Any] = {
        "docName": filename,
        "docUrl": doc_url,
        "docVisibilityType": doc_visibility_type,
    }
    if doc_scopes is not None:
        doc_item["docScopes"] = doc_scopes
    if content_time is not None:
        doc_item["contentTime"] = content_time
    if expire_time is not None:
        doc_item["expireTime"] = expire_time
    created = await upload_documents_by_url(scope, [doc_item], priority=priority)
    return created[0]


async def delete_document(scope: Scope, doc_id: str) -> None:
    """上游接口 A06：POST /api/knowledgecorpus/docmanage/delete.json 删除文档。"""
    await _mock_request(get_settings().aggregator_base_url, f"{AGGREGATOR}/docmanage/delete.json", scope, docId=doc_id)


async def delete_document_chunks(scope: Scope, doc_ids: list[str]) -> list[str]:
    """R02 同组接口：POST /api/kb/document/chunks/delete.json 直接删除文档切块。"""
    if not doc_ids:
        return []
    data = await _mock_request(get_settings().rag_base_url, f"{RAG}/chunks/delete.json", scope, docIds=doc_ids)
    if isinstance(data, dict) and isinstance(data.get("deletedDocIds"), list):
        return [str(item) for item in data["deletedDocIds"]]
    return []


async def update_document(scope: Scope, doc_id: str, changes: dict[str, Any]) -> Document:
    """上游接口 A07：POST /api/knowledgecorpus/docmanage/update.json 修改文档信息。"""
    data = await _mock_request(
        get_settings().aggregator_base_url,
        f"{AGGREGATOR}/docmanage/update.json",
        scope,
        docId=doc_id,
        **changes,
    )
    raw_doc = data.get("doc") if isinstance(data, dict) and "doc" in data else data
    return _parse_document(raw_doc, scope, expected_doc_id=doc_id)


async def retry_document(scope: Scope, doc_id: str) -> Document | None:
    """上游接口 A08：POST /api/knowledgecorpus/docmanage/retry.json 失败文档重试解析。"""
    data = await _mock_request(
        get_settings().aggregator_base_url, f"{AGGREGATOR}/docmanage/retry.json", scope, docId=doc_id,
    )
    if isinstance(data, dict) and isinstance(data.get("doc"), dict):
        return _parse_document(data["doc"], scope, expected_doc_id=doc_id)
    return None


async def download_original(scope: Scope, doc_id: str) -> bytes:
    """先通过 A01 校验访问范围并获取 doc.docUrl，再按受控地址下载原文件。"""
    document = await get_document(scope, doc_id, with_chunks=False)
    if not document.doc_url:
        raise KnowledgeNotFoundError("当前文档缺少可下载的 docUrl", code="NOT_FOUND")
    settings = get_settings()
    headers = _service_headers(AGGREGATOR, scope=scope)
    async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
        response = await client.get(_resolve_resource_url(document.doc_url), headers=headers or None)
        if response.status_code == 404:
            raise KnowledgeNotFoundError("原文件已不可用", code="404")
        response.raise_for_status()
        return response.content


async def get_chart_preview(scope: Scope, doc_id: str, chunk_id: str) -> bytes:
    """先通过 A01 校验范围并读取 chunk.resourceUrl，再下载对应图表 PNG。"""
    document = await get_document(scope, doc_id, with_chunks=True)
    chunk = next((item for item in document.citation_chunks if item.chunk_id == chunk_id), None)
    if chunk is None or not chunk.resource_url:
        raise KnowledgeNotFoundError("此片段没有图表资源地址", code="NOT_FOUND")
    settings = get_settings()
    headers = _service_headers(AGGREGATOR, scope=scope)
    async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
        response = await client.get(_resolve_resource_url(chunk.resource_url), headers=headers or None)
        if response.status_code == 404:
            raise KnowledgeNotFoundError("图表预览已不可用", code="404")
        response.raise_for_status()
    if response.headers.get("content-type") != "image/png" or not response.content.startswith(b"\x89PNG\r\n\x1a\n"):
        raise KnowledgeError("知识库返回了无效的图表预览")
    return response.content
