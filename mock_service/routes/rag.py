"""模拟上游 RAG 服务，提供原文检索、按文档读取切块、单篇和批量摘要查询等接口（R01–R04）。"""

from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from app.models import NonEmpty, Scope, ScopedRequest
from mock_service import repository
from mock_service.retrieval import hybrid_search
from mock_service.wire import cached_doc_summary, rag_envelope, serialize_chunk

router = APIRouter(prefix="/api/kb/document")


def _request_base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


class DocChunksListRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")


@router.post("/chunks/list.json")
def chunk_list(body: DocChunksListRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 R02：按原文顺序返回单个文档的全部切块。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    document = repository.get_document(scope, body.doc_id)
    if document is None:
        return rag_envelope(code="DOCUMENT_NOT_FOUND", message="当前范围内无此文档")
    base_url = _request_base_url(request)
    ordered = sorted(document.chunks, key=lambda c: (c.order, c.chunk_id))
    wire_chunks = [serialize_chunk(scope, document, chunk, base_url=base_url) for chunk in ordered]
    return rag_envelope({"total": str(len(wire_chunks)), "chunks": wire_chunks})


class ChunksQueryRequest(BaseModel):
    user_id: NonEmpty = Field(alias="userId")
    query: NonEmpty
    kb_ids: list[NonEmpty] = Field(alias="kbIds", min_length=1)
    doc_ids: list[str] | None = Field(None, alias="docIds")
    top_n: str = Field("10", alias="topN")
    chunk_type: Literal["all", "text", "table", "image"] = Field("all", alias="chunkType")
    doc_recommend_mode: Literal["disabled", "enabled", "hybrid"] = Field("hybrid", alias="docRecommendMode")


# 按请求中的查询条件执行混合检索，返回符合 RAG 接口格式的片段与总数。
@router.post("/chunks/query.json")
async def hybrid_chunks(body: ChunksQueryRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 R01：向量 + 关键词混合检索，返回带来源 doc 信息的切块列表。"""
    try:
        top_n = min(100, max(1, int(body.top_n)))
    except ValueError:
        top_n = 10

    base_url = _request_base_url(request)
    merged = []
    for kb_id in dict.fromkeys(body.kb_ids):
        scope = Scope(user_id=body.user_id, kb_id=kb_id)
        if not await run_in_threadpool(repository.has_knowledge_base, scope):
            continue
        hits = await hybrid_search(scope, body.query, top_n, doc_ids=body.doc_ids, chunk_type=body.chunk_type)
        merged.extend((scope, doc, chunk, score) for doc, chunk, score in hits)

    merged.sort(key=lambda item: (-item[3], item[1].doc_id, item[2].order, item[2].chunk_id))
    selected = merged[:top_n]
    wire_chunks = [
        serialize_chunk(scope, doc, chunk, base_url=base_url, chunk_index=idx, score=score)
        for idx, (scope, doc, chunk, score) in enumerate(selected, 1)
    ]
    return rag_envelope({"total": str(len(wire_chunks)), "chunks": wire_chunks})


class SummaryGetRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")


@router.post("/summary/get.json")
def summary_get(body: SummaryGetRequest) -> dict[str, Any]:
    """Mock 接口 R03：读取单篇文档摘要，不存在时返回 NOT_FOUND。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    document = repository.get_document(scope, body.doc_id)
    if document is None:
        return rag_envelope(code="NOT_FOUND", message="文档不存在")
    content = cached_doc_summary(scope, document)
    if not content:
        return rag_envelope(code="NOT_FOUND", message="该文档暂无摘要")
    return rag_envelope({
        "summary": {
            "doc_id": document.doc_id,
            "doc_name": document.doc_name,
            "content": content,
        }
    })


class SummaryBatchGetRequest(ScopedRequest):
    doc_ids: list[NonEmpty] = Field(alias="docIds")


@router.post("/summary/batchGet.json")
def summary_batch_get(body: SummaryBatchGetRequest) -> dict[str, Any]:
    """Mock 接口 R04：批量读取文档摘要。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    summaries = []
    for doc_id in dict.fromkeys(body.doc_ids):
        document = repository.get_document(scope, doc_id)
        if document is None:
            continue
        content = cached_doc_summary(scope, document)
        if not content:
            continue
        summaries.append({
            "doc_id": document.doc_id,
            "doc_name": document.doc_name,
            "content": content,
        })
    return rag_envelope({"total": len(summaries), "summaries": summaries})


class ChunksDeleteRequest(ScopedRequest):
    doc_ids: list[NonEmpty] = Field(alias="docIds")


@router.post("/chunks/delete.json")
def chunks_delete(body: ChunksDeleteRequest) -> dict[str, Any]:
    """Mock 接口：直接删除指定文档的全部切块（标记删除文档）。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    deleted = [doc_id for doc_id in dict.fromkeys(body.doc_ids) if repository.delete_document(scope, doc_id)]
    return rag_envelope({"deletedDocIds": deleted})
