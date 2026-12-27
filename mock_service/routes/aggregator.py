"""模拟上游聚合服务，提供知识库管理、文档上传与维护、详情查询和原文召回接口（A01–A08）。"""

import math
import re
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from app.config import get_settings
from app.documents.upload import read_upload
from app.models import IngestRequest, NonEmpty, Scope, ScopedRequest
from mock_service import repository
from mock_service.retrieval import hybrid_search
from mock_service.uploads import (
    chart_preview_path, process_upload, read_staged_file, retry_uploaded_document, stage_raw_file, stage_upload,
)
from mock_service.wire import aggregator_envelope, parse_wire_time, serialize_chunk, serialize_doc, serialize_kb_detail

router = APIRouter(prefix="/api/knowledgecorpus")


def _request_base_url(request: Request) -> str:
    return str(request.base_url).rstrip("/")


def _resolve_user_id(query_user_id: str | None, header_user_id: str | None) -> str:
    user_id = (query_user_id or header_user_id or "").strip()
    if not user_id:
        raise HTTPException(403, "缺少访问身份")
    return user_id


# ---------------- 本地受控文件暂存与 docUrl / resourceUrl 下载端点 ----------------

@router.post("/file/upload")
async def stage_file_route(
    request: Request,
    user_id: Annotated[NonEmpty, Form(alias="userId")],
    kb_id: Annotated[NonEmpty, Form(alias="kbId")],
    file: Annotated[UploadFile, File()],
) -> dict[str, Any]:
    """模拟文件存储服务：接收字节流并生成供 A05 upload.json 使用的受控 docUrl。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise HTTPException(501, "本地文件暂存 Mock 未启用")
    scope = Scope(user_id=user_id, kb_id=kb_id)
    filename, content = await read_upload(file)
    staging_id = await run_in_threadpool(stage_raw_file, scope, filename, content)
    doc_url = f"{_request_base_url(request)}/api/knowledgecorpus/file/staged/{staging_id}"
    return aggregator_envelope({"docName": filename, "docUrl": doc_url})


@router.get("/file/original")
def download_original_by_url(
    kb_id: Annotated[NonEmpty, Query(alias="kbId")],
    doc_id: Annotated[NonEmpty, Query(alias="docId")],
    user_id: Annotated[str | None, Query(alias="userId")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> FileResponse:
    """模拟 doc.docUrl 指向的原件下载地址。"""
    resolved_user = _resolve_user_id(user_id, x_user_id)
    scope = Scope(user_id=resolved_user, kb_id=kb_id)
    document = repository.get_document(scope, doc_id)
    path = repository.original_path(scope, document) if document else None
    if path is None:
        raise HTTPException(404, "当前范围内没有可下载的原件")
    return FileResponse(path, media_type="application/octet-stream", filename=document.doc_name)


@router.get("/file/resource")
def download_resource_by_url(
    kb_id: Annotated[NonEmpty, Query(alias="kbId")],
    doc_id: Annotated[NonEmpty, Query(alias="docId")],
    chunk_id: Annotated[NonEmpty, Query(alias="chunkId")],
    user_id: Annotated[str | None, Query(alias="userId")] = None,
    x_user_id: Annotated[str | None, Header(alias="X-User-Id")] = None,
) -> FileResponse:
    """模拟 chunk.resourceUrl 指向的图片/图表下载地址。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise HTTPException(501, "本地图表预览未启用")
    resolved_user = _resolve_user_id(user_id, x_user_id)
    scope = Scope(user_id=resolved_user, kb_id=kb_id)
    document = repository.get_document(scope, doc_id)
    if document is None or not any(chunk.chunk_id == chunk_id and chunk.chart for chunk in document.citation_chunks):
        raise HTTPException(404, "当前范围内无此图表")
    path = chart_preview_path(scope, doc_id, chunk_id)
    if path is None:
        raise HTTPException(404, "当前范围内无此图表")
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-store"})


# 保留旧直连 POST 路径以兼容直接打 Mock 图表权限的测试
@router.post("/docmanage/chart-preview.png")
def chart_preview_compat(body: IngestRequest, chunk_id: Annotated[NonEmpty, Query(alias="chunkId")]) -> FileResponse:
    return download_resource_by_url(kb_id=body.kb_id, doc_id=body.doc_id, chunk_id=chunk_id, user_id=body.user_id)


# ---------------- 文档管理接口 (A01 / A02 / A05 / A06 / A07 / A08) ----------------

class UploadDocItem(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    doc_name: NonEmpty = Field(alias="docName")
    doc_url: NonEmpty = Field(alias="docUrl")
    doc_visibility_type: str = Field("PRIVATE", alias="docVisibilityType")
    doc_scopes: list[str] | None = Field(None, alias="docScopes")
    content_time: str | None = Field(None, alias="contentTime")
    expire_time: str | None = Field(None, alias="expireTime")


class DocUploadRequest(ScopedRequest):
    docs: list[UploadDocItem] = Field(min_length=1)
    priority: str | None = None


_STAGED_URL_RE = re.compile(r"/api/knowledgecorpus/file/staged/([0-9a-f]{32})$")


# 根据上传请求登记文档并安排后台解析，返回文档提交结果。
@router.post("/docmanage/upload.json")
async def upload_document(body: DocUploadRequest, request: Request, tasks: BackgroundTasks) -> dict[str, Any]:
    """Mock 接口 A05：接收 docs[].docUrl 异步解析入库，同名文件拦截。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise HTTPException(501, "本地上传 Mock 未启用")
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    if not await run_in_threadpool(repository.has_knowledge_base, scope):
        return aggregator_envelope(code="NOT_FOUND", message="当前范围内无此知识库")

    existing_names = {doc.doc_name for doc in await run_in_threadpool(repository.list_documents, scope)}
    batch_names: set[str] = set()
    for item in body.docs:
        if item.doc_name in existing_names or item.doc_name in batch_names:
            return aggregator_envelope(code="DUPLICATE_DOCUMENT_NAME", message=f"同名文件已存在：{item.doc_name}")
        batch_names.add(item.doc_name)

    staged_contents: list[tuple[UploadDocItem, bytes]] = []
    for item in body.docs:
        match = _STAGED_URL_RE.search(item.doc_url)
        content = await run_in_threadpool(read_staged_file, scope, match.group(1)) if match else None
        if content is None:
            return aggregator_envelope(code="FILE_DOWNLOAD_FAILED", message=f"无法从 docUrl 读取文件：{item.doc_name}")
        staged_contents.append((item, content))

    base_url = _request_base_url(request)
    created_docs = []
    for item, content in staged_contents:
        path, pending = await run_in_threadpool(
            stage_upload, scope, item.doc_name, content,
            doc_visibility_type=item.doc_visibility_type,
            content_time=item.content_time,
            expire_time=item.expire_time,
        )
        tasks.add_task(process_upload, path)
        created_docs.append(serialize_doc(scope, pending, base_url=base_url))
    return aggregator_envelope({"docs": created_docs})


class DocDetailRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")
    with_chunks: bool = Field(True, alias="withChunks")


# 根据文档请求读取并封装详情，找不到时返回 DOCUMENT_NOT_FOUND。
@router.post("/docmanage/detail.json")
def document_detail(body: DocDetailRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 A01：返回文档详情，withChunks=true 且已完成时附带全部切块。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    document = repository.get_document(scope, body.doc_id)
    if document is None:
        return aggregator_envelope(code="DOCUMENT_NOT_FOUND", message="文档不存在或不属于该库")
    base_url = _request_base_url(request)
    doc_dict = serialize_doc(scope, document, base_url=base_url)
    ordered_chunks = sorted(document.chunks, key=lambda c: (c.order, c.chunk_id))
    data = {"doc": doc_dict, "total": len(ordered_chunks)}
    if body.with_chunks:
        if document.status == "COMPLETED":
            data["chunks"] = [serialize_chunk(scope, document, chunk, base_url=base_url) for chunk in ordered_chunks]
        if document.archived_chunks:
            data["archivedChunks"] = [serialize_chunk(scope, document, chunk, base_url=base_url)
                                      for chunk in document.archived_chunks]
    return aggregator_envelope(data)


class DocListRequest(ScopedRequest):
    start_time: str | None = Field(None, alias="startTime")
    end_time: str | None = Field(None, alias="endTime")
    content_start_time: str | None = Field(None, alias="contentStartTime")
    content_end_time: str | None = Field(None, alias="contentEndTime")
    status: list[str] | None = None
    doc_ids: list[str] | None = Field(None, alias="docIds", max_length=50)
    page_num: int = Field(1, alias="pageNum", ge=1)
    page_size: int = Field(10, alias="pageSize", ge=1, le=200)


def _in_time_range(target: str | None, start: str | None, end: str | None) -> bool:
    if not start and not end:
        return True
    target_dt = parse_wire_time(target)
    if target_dt is None:
        return False
    start_dt = parse_wire_time(start)
    end_dt = parse_wire_time(end)
    if start_dt and target_dt < start_dt:
        return False
    if end_dt and target_dt > end_dt:
        return False
    return True


# 按请求中的范围和筛选条件分页查询，返回当页文档、总数及总页数。
@router.post("/docmanage/list.json")
def document_list(body: DocListRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 A02：支持时间、状态、docIds 过滤及分页返回文档列表。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    docs = repository.list_documents(scope)
    if body.status:
        allowed_status = set(body.status)
        docs = [doc for doc in docs if doc.status in allowed_status]
    if body.doc_ids is not None:
        allowed_ids = set(body.doc_ids)
        docs = [doc for doc in docs if doc.doc_id in allowed_ids]
    if body.start_time or body.end_time:
        docs = [
            doc for doc in docs
            if _in_time_range(doc.uploaded_at.isoformat() if doc.uploaded_at else None, body.start_time, body.end_time)
        ]
    if body.content_start_time or body.content_end_time:
        docs = [
            doc for doc in docs
            if _in_time_range(
                doc.content_time or (doc.uploaded_at.isoformat() if doc.uploaded_at else None),
                body.content_start_time, body.content_end_time,
            )
        ]

    total = len(docs)
    total_pages = math.ceil(total / body.page_size) if total > 0 else 0
    offset = (body.page_num - 1) * body.page_size
    page_docs = docs[offset:offset + body.page_size]
    base_url = _request_base_url(request)
    return aggregator_envelope({
        "total": total,
        "totalPages": total_pages,
        "pageNum": body.page_num,
        "pageSize": body.page_size,
        "docs": [serialize_doc(scope, doc, base_url=base_url) for doc in page_docs],
    })


class DocDeleteRequest(ScopedRequest):
    doc_id: NonEmpty | None = Field(None, alias="docId")
    doc_ids: list[NonEmpty] | None = Field(None, alias="docIds")


@router.post("/docmanage/delete.json")
def document_delete(body: DocDeleteRequest) -> dict[str, Any]:
    """Mock 接口 A06：按用户、知识库和文档 ID 写入持久删除标记。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise HTTPException(501, "本地文档删除 Mock 未启用")
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    targets = list(dict.fromkeys([*(body.doc_ids or []), *([body.doc_id] if body.doc_id else [])]))
    if not targets:
        return aggregator_envelope(code="INVALID_ARGUMENT", message="缺少待删除的 docId")
    deleted = [doc_id for doc_id in targets if repository.delete_document(scope, doc_id)]
    if not deleted:
        return aggregator_envelope(code="DOCUMENT_NOT_FOUND", message="文档不存在或不属于该库")
    return aggregator_envelope({"deletedDocIds": deleted})


class DocUpdateRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")
    doc_name: NonEmpty | None = Field(None, alias="docName")
    doc_visibility_type: str | None = Field(None, alias="docVisibilityType")
    content_time: str | None = Field(None, alias="contentTime")
    expire_time: str | None = Field(None, alias="expireTime")
    doc_summary: str | None = Field(None, alias="docSummary")


@router.post("/docmanage/update.json")
def document_update(body: DocUpdateRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 A07：修改文档元数据信息。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    current = repository.get_document(scope, body.doc_id)
    if current is None:
        return aggregator_envelope(code="DOCUMENT_NOT_FOUND", message="文档不存在或不属于该库")
    if body.doc_name and body.doc_name != current.doc_name:
        if any(doc.doc_name == body.doc_name for doc in repository.list_documents(scope)):
            return aggregator_envelope(code="DUPLICATE_DOCUMENT_NAME", message=f"同名文件已存在：{body.doc_name}")
    updated = repository.update_document(scope, body.doc_id, {
        "doc_name": body.doc_name,
        "doc_visibility_type": body.doc_visibility_type,
        "content_time": body.content_time,
        "expire_time": body.expire_time,
        "doc_summary": body.doc_summary,
    })
    return aggregator_envelope({"doc": serialize_doc(scope, updated, base_url=_request_base_url(request))})


class DocRetryRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")


@router.post("/docmanage/retry.json")
async def document_retry(body: DocRetryRequest, request: Request, tasks: BackgroundTasks) -> dict[str, Any]:
    """Mock 接口 A08：失败文档重新排队触发解析流水线。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    current = repository.get_document(scope, body.doc_id)
    if current is None:
        return aggregator_envelope(code="DOCUMENT_NOT_FOUND", message="文档不存在或不属于该库")
    try:
        retried = await run_in_threadpool(retry_uploaded_document, scope, body.doc_id)
    except ValueError as exc:
        return aggregator_envelope(code="CONFLICT", message=str(exc))
    if retried is None:
        return aggregator_envelope(code="CONFLICT", message="当前文档没有可重新解析的本地上传原件")
    path, reset = retried
    tasks.add_task(process_upload, path)
    return aggregator_envelope({"doc": serialize_doc(scope, reset, base_url=_request_base_url(request))})


# ---------------- 知识库管理接口 (A04 detail / create / updateConfig / delete) ----------------

@router.post("/kbmanage/detail.json")
def kb_detail(body: ScopedRequest) -> dict[str, Any]:
    """Mock 接口 A04：返回知识库存量统计与检索配置。"""
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    meta = repository.get_knowledge_base_meta(scope)
    if meta is None:
        return aggregator_envelope(code="NOT_FOUND", message="当前范围内无此知识库")
    return aggregator_envelope(serialize_kb_detail(scope, meta, repository.list_documents(scope)))


class KbCreateRequest(BaseModel):
    user_id: NonEmpty = Field(alias="userId")
    kb_id: NonEmpty | None = Field(None, alias="kbId")
    kb_name: NonEmpty = Field(alias="kbName")
    kb_type: str = Field("general", alias="kbType")
    kb_description: str = Field("", alias="kbDescription")
    similarity_threshold: str | float | None = Field(None, alias="similarityThreshold")
    vector_weight: str | float | None = Field(None, alias="vectorWeight")
    keyword_weight: str | float | None = Field(None, alias="keywordWeight")
    top_n: str | int | None = Field(None, alias="topN")


@router.post("/kbmanage/create.json")
def kb_create(body: KbCreateRequest) -> dict[str, Any]:
    kb_id = body.kb_id or f"kb_{uuid4().hex[:12]}"
    scope = Scope(user_id=body.user_id, kb_id=kb_id)
    overrides = {
        k: str(v) for k, v in {
            "similarityThreshold": body.similarity_threshold,
            "vectorWeight": body.vector_weight,
            "keywordWeight": body.keyword_weight,
            "topN": body.top_n,
        }.items() if v is not None
    }
    meta = repository.create_knowledge_base(
        scope, body.kb_name, kb_type=body.kb_type, kb_description=body.kb_description, config_overrides=overrides,
    )
    return aggregator_envelope({"kbId": meta["kbId"], "kbName": meta["kbName"]})


class KbUpdateConfigRequest(ScopedRequest):
    kb_name: str | None = Field(None, alias="kbName")
    kb_description: str | None = Field(None, alias="kbDescription")
    similarity_threshold: str | float | None = Field(None, alias="similarityThreshold")
    vector_weight: str | float | None = Field(None, alias="vectorWeight")
    keyword_weight: str | float | None = Field(None, alias="keywordWeight")
    top_n: str | int | None = Field(None, alias="topN")
    time_weight: str | float | None = Field(None, alias="timeWeight")


@router.post("/kbmanage/updateConfig.json")
def kb_update_config(body: KbUpdateConfigRequest) -> dict[str, Any]:
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    meta = repository.update_knowledge_base_config(scope, body.model_dump(by_alias=True, exclude_none=True))
    if meta is None:
        return aggregator_envelope(code="NOT_FOUND", message="当前范围内无此知识库")
    return aggregator_envelope(serialize_kb_detail(scope, meta, repository.list_documents(scope)))


@router.post("/kbmanage/delete.json")
def kb_delete(body: ScopedRequest) -> dict[str, Any]:
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    deleted_count = repository.delete_knowledge_base(scope)
    if deleted_count is None:
        return aggregator_envelope(code="NOT_FOUND", message="当前范围内无此知识库")
    return aggregator_envelope({"deletedDocsCount": deleted_count})


# ---------------- 向量召回接口 (A03 retrieval/recall.json) ----------------

class KbRecallConfig(BaseModel):
    kb_id: NonEmpty = Field(alias="kbId")
    doc_ids: list[str] | None = Field(None, alias="docIds")
    chunk_type: Literal["TEXT", "TABLE", "IMAGE", "ALL"] = Field("ALL", alias="chunkType")
    start_time: str | None = Field(None, alias="startTime")
    end_time: str | None = Field(None, alias="endTime")
    doc_recommend_mode: str = Field("disabled", alias="docRecommendMode")
    weight: float = Field(1.0, gt=0)
    use_tag: bool | None = Field(None, alias="useTag")
    doc_tag_ids: list[str] | None = Field(None, alias="docTagIds")


class RecallRequest(BaseModel):
    user_id: NonEmpty = Field(alias="userId")
    query: NonEmpty
    top_n: str = Field("1", alias="topN")
    kb_ids: list[str] | None = Field(None, alias="kbIds")
    doc_ids: list[str] | None = Field(None, alias="docIds")
    kb_configs: list[KbRecallConfig] | None = Field(None, alias="kbConfigs")
    # 兼容单库简写
    kb_id: str | None = Field(None, alias="kbId")


# 按召回请求中的范围和检索条件查找原文，返回包含片段、文档和总数的接口响应。
@router.post("/retrieval/recall.json")
async def recall(body: RecallRequest, request: Request) -> dict[str, Any]:
    """Mock 接口 A03：支持多库/精细配置召回，自动剔除无权限知识库并汇总 docs。"""
    try:
        top_n = max(1, int(body.top_n))
    except ValueError:
        top_n = 10

    configs: list[KbRecallConfig] = []
    if body.kb_configs:
        configs.extend(body.kb_configs)
    else:
        raw_kbs = list(dict.fromkeys([*(body.kb_ids or []), *([body.kb_id] if body.kb_id else [])]))
        configs.extend(KbRecallConfig(kbId=kb_id, docIds=body.doc_ids) for kb_id in raw_kbs)

    # 服务端先做权限校验，无权限的知识库自动剔除
    authorized: list[tuple[Scope, KbRecallConfig]] = []
    for cfg in configs:
        scope = Scope(user_id=body.user_id, kb_id=cfg.kb_id)
        if await run_in_threadpool(repository.has_knowledge_base, scope):
            authorized.append((scope, cfg))

    if not authorized:
        return aggregator_envelope({"chunks": [], "total": 0, "docs": []})

    total_weight = sum(cfg.weight for _, cfg in authorized) or 1.0
    base_url = _request_base_url(request)
    merged_hits = []
    seen_docs: dict[tuple[str, str], dict[str, Any]] = {}

    for scope, cfg in authorized:
        quota = max(1, round(top_n * cfg.weight / total_weight))
        effective_doc_ids = cfg.doc_ids if cfg.doc_ids is not None else body.doc_ids
        hits = await hybrid_search(scope, body.query, top_n, doc_ids=effective_doc_ids, chunk_type=cfg.chunk_type)
        if cfg.start_time or cfg.end_time:
            hits = [
                (doc, chunk, score) for doc, chunk, score in hits
                if _in_time_range(
                    doc.content_time or (doc.uploaded_at.isoformat() if doc.uploaded_at else None),
                    cfg.start_time, cfg.end_time,
                )
            ]
        merged_hits.extend((scope, doc, chunk, score) for doc, chunk, score in hits[:quota])

    merged_hits.sort(key=lambda item: (-item[3], item[1].doc_id, item[2].order, item[2].chunk_id))
    selected = merged_hits[:top_n]
    wire_chunks = []
    for idx, (scope, doc, chunk, score) in enumerate(selected, 1):
        wire_chunks.append(serialize_chunk(scope, doc, chunk, base_url=base_url, chunk_index=idx, score=score))
        seen_docs.setdefault((scope.kb_id, doc.doc_id), serialize_doc(scope, doc, base_url=base_url))

    return aggregator_envelope({
        "chunks": wire_chunks,
        "total": len(wire_chunks),
        "docs": list(seen_docs.values()),
    })
