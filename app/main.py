"""提供 Wiki 编译、问答、巡检及本地页面浏览入口。"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID, uuid4

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from app.clients.knowledge_client import (
    KnowledgeConflictError, KnowledgeError, KnowledgeNotFoundError, delete_document, download_original,
    get_chart_preview, get_document, get_kb_config, is_not_found_error, list_documents, retry_document, upload_document,
)
from app.clients.llm_client import LLMResponseError
from app.clients.milvus_client import close_client
from app.config import get_settings
from app.documents.profile import get_profile, profile_pending, schedule_profile
from app.documents.upload import read_upload
from app.graph.snapshot import GraphSnapshot, get_graph, local_graph
from app.graph.industry import industry_data
from app.ingest.compiler import CompileBudgetExceeded
from app.ingest.pipeline import active_ingests, active_reparse_requests, compile_progress, compile_statuses, ingest, publication_lock
from app.lint.pipeline import full_lint
from app.lint.repair import MergeConflict, apply_page_merge
from app.models import (
    ChatRequest, Chunk, Document, DocumentProgress, IngestRequest, IngestResponse, LintMergeRequest, LintMergeResponse, LintRequest,
    LintResponse, NonEmpty, QueryRequest, QueryResponse, QuerySource, Scope, SourceRef, WikiPage, WorkspaceDocumentProgress,
)
from app.query import chat
from app.query.citation import get_source_documents
from app.query.pipeline import query
from app.scheduler import create_scheduler
from app.storage.state_store import get_ingest_state, lint_history, read_lint_report
from app.storage.wiki_store import (
    MERGED_PAGE_TYPE, batch_read_pages, delete_page, find_pages_by_doc, list_page_connections, list_pages, page_write_lock,
    page_entity_names, read_page, resolve_page,
)
from app.utils.logger import StatusPollAccessFilter, is_status_poll_path, request_id, timed_event
from app.utils.performance import read_paired_snapshot, read_performance, read_reused_parse_times
from app.storage.wiki_store import iter_reference_pages
from app.page_browser.lint import render_lint
from app.page_browser.browser import (
    page_references, render_embedding_usage,
    download_page, render_document_text, render_document_sources, render_answer_html, render_chat, render_graph, render_page, render_page_list, render_pending_profile, render_source, render_workspace, render_profile, render_performance, wiki_url,
)


# 在应用启动时按配置创建并启动调度器。
# 应用退出时停止调度器并关闭 Milvus 连接。
@asynccontextmanager
async def lifespan(app: FastAPI):
    scheduler = create_scheduler() if get_settings().enable_scheduler else None
    if scheduler:
        scheduler.start()
    access_logger = logging.getLogger("uvicorn.access")
    poll_filter = StatusPollAccessFilter()
    access_logger.addFilter(poll_filter)
    try:
        yield
    finally:
        access_logger.removeFilter(poll_filter)
        if scheduler:
            scheduler.shutdown()
        await chat.shutdown()
        await asyncio.to_thread(close_client)


app = FastAPI(title="Personal Wiki", lifespan=lifespan)

# 使用 FastAPI 匹配后的路由模板和方法，区分浏览、上传和删除。
REQUEST_DESCRIPTIONS = {
    ("GET", "/wiki/pages"): "打开知识库浏览页",
    ("GET", "/wiki/workspace"): "打开文档编译页",
    ("GET", "/wiki/chat"): "打开知识库问答页",
    ("GET", "/wiki/graph"): "打开知识图谱",
    ("GET", "/wiki/industry/data"): "读取产业链子图",
    ("GET", "/wiki/graph/data"): "读取知识图谱及主题聚类",
    ("GET", "/wiki/performance"): "查看性能统计",
    ("GET", "/wiki/pages/{page_id}"): "打开 Wiki 页面",
    ("GET", "/wiki/pages/{page_id}/download"): "下载 Wiki Markdown",
    ("GET", "/wiki/pages/{page_id}/sources/{doc_id}/{chunk_id}"): "查看 Wiki 的原文引用",
    ("GET", "/wiki/pages/{page_id}/sources/{doc_id}"): "查看 Wiki 的来源文档和引用片段",
    ("GET", "/wiki/documents/{doc_id}"): "查询文档解析进度",
    ("POST", "/wiki/documents/{doc_id}/reparse"): "重新解析文档",
    ("GET", "/wiki/documents/{doc_id}/chunks/{chunk_id}"): "查看问答的原文引用",
    ("GET", "/wiki/documents/{doc_id}/chunks/{chunk_id}/preview.png"): "查看 PDF 图表原图",
    ("POST", "/wiki/documents"): "提交文件上传和解析",
    ("POST", "/wiki/ingest"): "编译文档到 Wiki",
    ("GET", "/wiki/ingest/status"): "查询知识库编译状态",
    ("GET", "/wiki/workspace/progress"): "查询解析及编译进度",
    ("POST", "/wiki/query"): "提交知识库问答",
    ("GET", "/wiki/lint"): "查看知识巡检",
    ("POST", "/wiki/lint"): "运行知识库巡检",
    ("GET", "/wiki/lint/reports/{report_id}"): "查看知识库巡检报告",
    ("POST", "/wiki/lint/merge"): "执行 Wiki 合并",
    ("DELETE", "/wiki/documents/{doc_id}"): "删除知识库文档",
    ("DELETE", "/wiki/pages/{page_id}"): "删除 Wiki 页面",
}


def brief_request_value(value: str, limit: int = 80) -> str:
    compact = " ".join(value.split())
    return f"{compact[:limit]}…" if len(compact) > limit else compact


def capture_request_body(request: Request, **fields: str | bool) -> None:
    # 只记录路由明确选择的字段，避免读取原始 HTTP body、上传文件或认证头。
    request.state.body_summary = {
        key: brief_request_value(value) if isinstance(value, str) else value for key, value in fields.items()
    }


# 接收 HTTP 请求和下游处理函数，记录请求耗时与处理结果，并将下游响应交还客户端。
@app.middleware("http")
async def trace_wiki_request(request: Request, call_next):
    """为 Wiki 请求关联终端日志，并回传可用于查找的请求 ID。"""
    if not request.url.path.startswith("/wiki/"):
        return await call_next(request)
    trace_id = uuid4().hex
    token = request_id.set(trace_id)
    try:
        started_at = datetime.now().astimezone().isoformat(timespec="milliseconds")
        success_level = logging.DEBUG if request.method == "GET" and is_status_poll_path(request.url.path) else logging.INFO
        with timed_event("wiki.request", success_level=success_level,
                         started_at=started_at, method=request.method, path=request.url.path) as event:
            params = {key: brief_request_value(request.query_params[key]) for key in ("userId", "kbId", "docId")
                      if key in request.query_params}
            if params:
                event["params"] = params
            try:
                response = await call_next(request)
            finally:
                route = getattr(request.scope.get("route"), "path", None)
                event["description"] = REQUEST_DESCRIPTIONS.get((request.method, route))
                if body := getattr(request.state, "body_summary", None):
                    event["body"] = body
            event["status_code"] = response.status_code
            response.headers["X-Request-ID"] = trace_id
            return response
    finally:
        request_id.reset(token)


# 检查服务是否处于本地 Mock 模式。
# 当前将其他运行模式的 Wiki 请求转换为 HTTP 501。
def require_local_mock() -> None:
    """所有编译入口仅允许本地模拟环境。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise HTTPException(501, "TODO：接入可信用户身份和知识库权限校验")


# 将未实现异常转换为 HTTP 501。
# 响应详情使用异常中的消息。
@app.exception_handler(NotImplementedError)
async def unimplemented(request: Request, exc: NotImplementedError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=501)


@app.exception_handler(KnowledgeNotFoundError)
async def upstream_not_found(request: Request, exc: KnowledgeNotFoundError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=404)


@app.exception_handler(KnowledgeConflictError)
async def upstream_conflict(request: Request, exc: KnowledgeConflictError) -> JSONResponse:
    return JSONResponse({"detail": str(exc)}, status_code=409)


# 将知识库业务异常或上游 HTTP 异常转换为 HTTP 502。
# 向调用方返回统一的失败说明。
@app.exception_handler(KnowledgeError)
@app.exception_handler(httpx.HTTPError)
async def upstream_failure(request: Request, exc: Exception) -> JSONResponse:
    if isinstance(exc, httpx.HTTPStatusError):
        logging.getLogger(__name__).warning("上游请求失败：%s %s，HTTP %s",
                                            exc.request.url.host, exc.request.url.path, exc.response.status_code)
    elif isinstance(exc, httpx.RequestError):
        logging.getLogger(__name__).warning("上游连接失败：%s %s，%s",
                                            exc.request.url.host, exc.request.url.path, type(exc).__name__)
    return JSONResponse({"detail": "知识库或模型服务请求失败"}, status_code=502)


@app.exception_handler(LLMResponseError)
async def invalid_model_response(request: Request, exc: LLMResponseError) -> JSONResponse:
    # HTTP 请求成功也可能返回截断或无效 JSON，将这类模型响应错误标记为上游失败。
    return JSONResponse({"detail": str(exc)}, status_code=502)


@app.exception_handler(CompileBudgetExceeded)
async def compile_budget_exceeded(request: Request, exc: CompileBudgetExceeded) -> JSONResponse:
    # 让编译表单直接显示超限的阶段和字节数，并保留失败状态供重试。
    return JSONResponse({"detail": str(exc)}, status_code=422)


# 【编译接口】传入 userId、kbId、docId 和可选的 force，返回处理状态、页面 ID 列表及可用的浏览链接。
# 接收指定用户、知识库和文档的导入请求。
# 通过本地 Mock 门禁后调用导入流程。
@app.post("/wiki/ingest", response_model=IngestResponse)
async def ingest_route(body: IngestRequest, request: Request) -> IngestResponse:
    capture_request_body(request, userId=body.user_id, kbId=body.kb_id, docId=body.doc_id)
    require_local_mock()
    # 上游接口 A01（间接）：导入流程按文档 ID 读取文档和分片。
    result = (await ingest(body.user_id, body.kb_id, body.doc_id, force=True) if body.force
              else await ingest(body.user_id, body.kb_id, body.doc_id))
    if result.status in {"completed", "unchanged"}:
        result.browse_url = wiki_url(Scope(user_id=body.user_id, kb_id=body.kb_id), doc_id=body.doc_id)
    return result


# 用 userId 和 kbId 校验知识库并返回 Scope。两者都省略时返回 None，只给一项时返回 400。
async def browse_scope(
    user_id: Annotated[NonEmpty | None, Query(alias="userId")] = None,
    kb_id: Annotated[NonEmpty | None, Query(alias="kbId")] = None,
) -> Scope | None:
    require_local_mock()
    if user_id is None and kb_id is None:
        return None
    if user_id is None or kb_id is None:
        raise HTTPException(400, "请同时提供用户 ID 和知识库 ID")
    scope = Scope(user_id=user_id, kb_id=kb_id)
    try:
        await get_kb_config(scope)
    except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
        if is_not_found_error(exc):
            raise HTTPException(404, "当前范围内无此知识库") from exc
        raise
    return scope


async def read_browsable_page(scope: Scope | None, page_id: str) -> WikiPage:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    page = await resolve_page(scope, page_id)
    if page is None:
        raise HTTPException(404, "当前范围内无此 Wiki 页面")
    return page


async def document_summary_html(scope: Scope, document: Document) -> str:
    profile = await get_profile(document, cached_only=True)
    if profile is None and schedule_profile(document):
        return render_pending_profile(scope, document)
    names = await page_entity_names(scope) if profile else {}
    return render_profile(scope, profile, names)


# 【页面列表】按知识库和可选的 docId 筛选页面，返回目录 HTML。
@app.get("/wiki/pages", response_class=HTMLResponse)
async def wiki_pages_route(
    scope: Annotated[Scope | None, Depends(browse_scope)],
    doc_id: Annotated[NonEmpty | None, Query(alias="docId")] = None,
) -> HTMLResponse:
    if scope is None:
        return render_page_list(None, [])
    merge_review = None
    if doc_id is None:
        pages = sorted(await list_pages(scope), key=lambda page: (page.title.casefold(), page.page_id))
    else:
        # 编译结果沿用本次文档的页面 ID，保留编译顺序并读取页面的当前版本。
        state = await get_ingest_state(scope, doc_id)
        if state and state.merge_review_report_id:
            merge_review = await read_lint_report(scope, state.merge_review_report_id)
        ids = state.page_ids if state else []
        found = await batch_read_pages(scope, ids)
        # 历史导入记录可能指向归档页，展示时按最终主页面 ID 去重。
        resolved = {}
        for page_id in ids:
            page = found.get(page_id)
            if page and page.page_type == MERGED_PAGE_TYPE:
                page = await resolve_page(scope, page_id)
            if page:
                resolved[page.page_id] = page
        # 本地编译记录可能为空或不完整，从当前 Wiki 的原文证据补回已保存的页面。
        referenced = await find_pages_by_doc(scope, doc_id, include_relations=False)
        for page in sorted(referenced, key=lambda page: (page.title.casefold(), page.page_id)):
            resolved.setdefault(page.page_id, page)
        pages = list(resolved.values())
        try:
            document = await read_browsable_document(scope, doc_id)
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        else:
            return render_page_list(scope, pages, doc_id, doc_name=document.doc_name,
                                    original_available=document.original_available,
                                    profile_html=await document_summary_html(scope, document),
                                    merge_review=merge_review)
    return render_page_list(scope, pages, doc_id, merge_review=merge_review)


# 【工作区】根据知识库范围和排序参数 sort 生成文档列表 HTML，展示解析与编译进度。
@app.get("/wiki/workspace", response_class=HTMLResponse)
async def wiki_workspace_route(scope: Annotated[Scope | None, Depends(browse_scope)],
                               sort: Literal["reports", "latest", "name"] | None = None) -> HTMLResponse:
    if scope is None:
        return render_workspace(None, [])
    documents = await list_documents(scope)
    statuses = await compile_statuses(scope, documents)
    progresses = {doc.doc_id: compile_progress(scope, doc.doc_id, statuses.get(doc.doc_id, "")) for doc in documents}
    return render_workspace(scope, documents, statuses, progresses, sort=sort)


# 【编译状态】按知识库查询，返回以文档 ID 为键的编译状态表。
@app.get("/wiki/ingest/status")
async def wiki_ingest_status_route(scope: Annotated[Scope | None, Depends(browse_scope)]) -> dict[str, str]:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    return await compile_statuses(scope)


# 【工作区轮询】按知识库查询，返回各文档的解析和编译进度。
@app.get("/wiki/workspace/progress", response_model=dict[str, WorkspaceDocumentProgress])
async def wiki_workspace_progress_route(
    scope: Annotated[Scope | None, Depends(browse_scope)],
) -> dict[str, WorkspaceDocumentProgress]:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    documents = await list_documents(scope)
    statuses = await compile_statuses(scope, documents)
    return {
        doc.doc_id: WorkspaceDocumentProgress(
            parse_status=doc.status, parse_progress=doc.effective_parse_progress,
            compile_status=statuses.get(doc.doc_id, ""),
            compile_progress=compile_progress(scope, doc.doc_id, statuses.get(doc.doc_id, "")),
            processing_error=doc.processing_error, doc_summary=doc.doc_summary,
        ) for doc in documents
    }


# 【问答界面】根据当前知识库范围返回聊天页面 HTML。
@app.get("/wiki/chat", response_class=HTMLResponse)
async def wiki_chat_route(scope: Annotated[Scope | None, Depends(browse_scope)]) -> HTMLResponse:
    return render_chat(scope)


# 【图谱界面】根据知识库和可选的 pageId 返回全局或聚焦视图的 HTML。
@app.get("/wiki/graph", response_class=HTMLResponse)
async def wiki_graph_route(
    scope: Annotated[Scope | None, Depends(browse_scope)],
    page_id: Annotated[str | None, Query(alias="pageId")] = None,
) -> HTMLResponse:
    return render_graph(scope, focused=bool(page_id))


# 【行业关系】按根节点、深度、主题和线索开关筛选当前图谱，返回行业关系 JSON。
@app.get("/wiki/industry/data")
async def industry_route(scope: Annotated[Scope | None, Depends(browse_scope)],
                         root: str | None = None, depth: int = Query(2, ge=1, le=4), topic: str = "",
                         include_clues: bool = Query(True, alias="includeClues")):
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    graph = await local_graph(scope)
    if root is not None and all(node.page_id != root for node in graph.nodes):
        raise HTTPException(404, "当前知识库没有该词条")
    data = await asyncio.to_thread(industry_data, scope, graph, root, depth, topic, include_clues)
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


# 【图谱数据】按知识库读取图谱快照，返回节点、连边等 JSON 数据。
@app.get("/wiki/graph/data", response_model=GraphSnapshot)
async def wiki_graph_data_route(scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    snapshot = await get_graph(scope)
    return JSONResponse(snapshot.model_dump(mode="json"), headers={"Cache-Control": "no-store"})


# 【前端资源】无需参数，返回图谱页面使用的 JavaScript 文件。
@app.get("/wiki/graph/assets/graph.js", include_in_schema=False)
async def wiki_graph_script_route() -> FileResponse:
    return FileResponse(Path(__file__).with_name("static") / "graph.bundle.js", media_type="text/javascript",
                        headers={"Cache-Control": "no-cache"})


# 【向量用量】按知识库和 operation 筛选记录，返回用量统计 HTML。
@app.get("/wiki/performance/embedding", response_class=HTMLResponse)
async def embedding_usage_route(
    scope: Annotated[Scope | None, Depends(browse_scope)],
    operation: Literal["all", "query", "compile"] = "all",
) -> HTMLResponse:
    records = await asyncio.to_thread(read_performance, scope) if scope else []
    turns = [r["turn_id"] for r in records if r.get("turn_id")]
    questions = await asyncio.to_thread(chat.question_labels, scope, turns) if scope and turns else {}
    return render_embedding_usage(scope, records, questions, operation)


# 【性能分析】按知识库读取运行记录，可用 compareKbId 指定对照库，返回统计页面 HTML。
@app.get("/wiki/performance", response_class=HTMLResponse)
async def wiki_performance_route(
    scope: Annotated[Scope | None, Depends(browse_scope)],
    compare_kb_id: Annotated[NonEmpty | None, Query(alias="compareKbId")] = None,
) -> HTMLResponse:
    records = await asyncio.to_thread(read_performance, scope) if scope else []
    comparison = None
    paired = None
    snapshot = await asyncio.to_thread(read_paired_snapshot, scope) if scope else None
    if scope and snapshot and snapshot["peer"] != scope.kb_id:
        try:
            peer = await browse_scope(scope.user_id, snapshot["peer"])
        except HTTPException as exc:
            if exc.status_code != 404:
                raise
        else:
            other = await asyncio.to_thread(read_paired_snapshot, peer)
            if other and other["peer"] == scope.kb_id and other["names"] == snapshot["names"]:
                paired = (snapshot, other)
    #支持两个知识库的对比
    if scope and compare_kb_id:
        if compare_kb_id == scope.kb_id:
            raise HTTPException(400, "请选择不同的对比知识库")
        compare_scope = await browse_scope(scope.user_id, compare_kb_id)
        comparison = await asyncio.to_thread(read_performance, compare_scope)
    reused = await asyncio.to_thread(read_reused_parse_times, scope) if scope else []
    return render_performance(scope, records, compare_kb_id=compare_kb_id, comparison=comparison,
                              paired=paired, reused_parse_times=reused)


# 【页面详情】根据页面 ID 和可选的 docId 返回正文 HTML，旧页面合并后跳转到主页面。
@app.get("/wiki/pages/{page_id}", response_class=HTMLResponse)
async def wiki_page_route(
    page_id: str, scope: Annotated[Scope | None, Depends(browse_scope)],
    doc_id: Annotated[NonEmpty | None, Query(alias="docId")] = None,
) -> Response:
    page = await read_browsable_page(scope, page_id)
    page_scope = Scope(user_id=page.user_id, kb_id=page.kb_id)
    # 已合并页面的旧链接跳转至主页面，并保留原有文档筛选参数。
    if page.page_id != page_id:
        return RedirectResponse(wiki_url(page_scope, doc_id=doc_id, page_id=page.page_id))
    documents = {}
    try:
        documents = await get_source_documents(page_scope, [ref for ref in page.sources if ref.kb_id == page.kb_id])
    except (httpx.HTTPError, KnowledgeError):
        # 上游暂不可用时仍可浏览已发布 Wiki，引用标记为暂不可用。
        pass
    terms = {}
    connections = await list_page_connections(page_scope, page, terms)
    refs = set(page.sources)
    titles = {chunk.source_ref: document.doc_name for document in documents.values() for chunk in document.citation_chunks
              if chunk.source_ref in refs}
    charts = [(document, chunk) for document in documents.values() for chunk in document.citation_chunks
              if chunk.chart and chunk.source_ref in refs]
    previews = {chunk.source_ref: chunk.content for document in documents.values() for chunk in document.citation_chunks
                if chunk.source_ref in refs}
    return render_page(page_scope, page, doc_id, source_titles=titles, connections=connections, charts=charts,
                       source_previews=previews, terms=terms)


# 【引用关系】按知识库和页面 ID 查找关联页面，分别返回显式链接和词条提及。
@app.get("/wiki/pages/{page_id}/references")
async def wiki_references(page_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]):
    page = await read_browsable_page(scope, page_id)
    return await asyncio.to_thread(page_references, scope, page, iter_reference_pages(scope))


# 【页面导出】按页面 ID 读取当前知识库的页面，返回 Markdown 文件。
@app.get("/wiki/pages/{page_id}/download", response_class=Response, responses={
    200: {"content": {"text/markdown": {"schema": {"type": "string"}}}},
})
async def wiki_download_route(page_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    return download_page(await read_browsable_page(scope, page_id))


# 【删除页面】按知识库和页面 ID 删除指定页面，成功返回 204，无响应体。
@app.delete("/wiki/pages/{page_id}", status_code=204)
async def wiki_delete_page_route(page_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    async with publication_lock, page_write_lock:
        # 删除使用准确页面 ID，旧版跳转 URL 不会删除合并后的主页面。
        page = await read_page(scope, page_id)
        if page is None or page.page_type == MERGED_PAGE_TYPE:
            raise HTTPException(404, "当前范围内无此 Wiki 页面")
        await delete_page(scope, page_id)
    return Response(status_code=204)


async def read_browsable_document(scope: Scope, doc_id: str) -> Document:
    try:
        return await get_document(scope, doc_id)
    except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
        if is_not_found_error(exc):
            raise HTTPException(404, "当前范围内无此原文文档") from exc
        raise


# 【页面来源】用页面 ID 和文档 ID 定位来源，返回引用片段列表 HTML。
@app.get("/wiki/pages/{page_id}/sources/{doc_id}", response_class=HTMLResponse)
async def wiki_source_document_route(page_id: str, doc_id: str,
                                     scope: Annotated[Scope | None, Depends(browse_scope)]) -> HTMLResponse:
    page = await read_browsable_page(scope, page_id)
    if not any(ref.kb_id == page.kb_id and ref.doc_id == doc_id for ref in page.sources):
        raise HTTPException(404, "该页面未引用此原文文档")
    page_scope = Scope(user_id=page.user_id, kb_id=page.kb_id)
    document = await read_browsable_document(page_scope, doc_id)
    return render_document_sources(page_scope, page, document,
                                   profile_html=await document_summary_html(page_scope, document))


# 【来源定位】用页面、文档和片段 ID 定位证据，返回原文片段 HTML。
@app.get("/wiki/pages/{page_id}/sources/{doc_id}/{chunk_id}", response_class=HTMLResponse)
async def wiki_source_route(page_id: str, doc_id: str, chunk_id: str,
                            scope: Annotated[Scope | None, Depends(browse_scope)]) -> HTMLResponse:
    page = await read_browsable_page(scope, page_id)
    source = SourceRef(kb_id=page.kb_id, doc_id=doc_id, chunk_id=chunk_id)
    if source not in page.sources:
        raise HTTPException(404, "该页面未引用此原文片段")
    page_scope = Scope(user_id=page.user_id, kb_id=page.kb_id)
    document, chunk = await read_browsable_chunk(page_scope, source)
    return render_source(page_scope, document, chunk, page=page, profile_html=await document_summary_html(page_scope, document))


async def read_browsable_chunk(scope: Scope, source: SourceRef) -> tuple[Document, Chunk]:
    document = await read_browsable_document(scope, source.doc_id)
    chunk = next((item for item in document.citation_chunks if item.source_ref == source), None)
    if chunk is None:
        raise HTTPException(404, "此原文片段已不可用")
    return document, chunk


async def read_original_bytes(scope: Scope, doc_id: str) -> bytes:
    try:
        return await download_original(scope, doc_id)
    except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
        if is_not_found_error(exc):
            raise HTTPException(404, "原文件已不可用") from exc
        raise


# 【原文预览】按知识库和文档 ID 读取原文，返回内嵌 PDF 或文本预览 HTML。
@app.get("/wiki/documents/{doc_id}/view", response_class=Response)
async def view_document_route(doc_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    document = await read_browsable_document(scope, doc_id)
    # PDF 可在解析前或解析失败后直接阅读，其他格式使用转义后的解析正文。
    if document.original_available and document.doc_name.lower().endswith(".pdf"):
        content = await read_original_bytes(scope, doc_id)
        if content.startswith(b"%PDF-"):
            return Response(content, media_type="application/pdf", headers={
                "Content-Disposition": "inline; filename*=UTF-8''" + quote(document.doc_name, safe=""),
                "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
            })
    return render_document_text(scope, document)


# 【下载原件】按知识库和文档 ID 读取文件，返回带下载文件名的原始内容。
@app.get("/wiki/documents/{doc_id}/download", response_class=Response)
async def download_document_route(doc_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    document = await read_browsable_document(scope, doc_id)
    if not document.original_available:
        raise HTTPException(404, "当前文档缺少原始文件")
    content = await read_original_bytes(scope, doc_id)
    return Response(content, media_type="application/octet-stream",
                    headers={"Content-Disposition": "attachment; filename*=UTF-8''" + quote(document.doc_name, safe=""),
                             "Cache-Control": "private, no-store"})


# 【问答引用】根据文档和片段 ID 返回引用原文的 HTML 视图。
@app.get("/wiki/documents/{doc_id}/chunks/{chunk_id}", response_class=HTMLResponse)
async def wiki_document_chunk_route(doc_id: str, chunk_id: str,
                                    scope: Annotated[Scope | None, Depends(browse_scope)]) -> HTMLResponse:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    # 问答可以直接从原文召回证据。通过 A01 校验范围后，按三元标识读取原文块。
    document, chunk = await read_browsable_chunk(scope, SourceRef(kb_id=scope.kb_id, doc_id=doc_id, chunk_id=chunk_id))
    return render_source(scope, document, chunk, profile_html=await document_summary_html(scope, document))


# 【图表预览】根据文档和片段 ID 返回对应的 PNG 图片。
@app.get("/wiki/documents/{doc_id}/chunks/{chunk_id}/preview.png", response_class=Response)
async def wiki_chart_preview_route(doc_id: str, chunk_id: str,
                                   scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    # 知识库、文档和 Chunk 均通过回查后，才向上游读取该图的 PNG。
    _, chunk = await read_browsable_chunk(scope, SourceRef(kb_id=scope.kb_id, doc_id=doc_id, chunk_id=chunk_id))
    if chunk.chart is None or not chunk.chart.has_preview:
        raise HTTPException(404, "此片段没有图表预览")
    try:
        image = await get_chart_preview(scope, doc_id, chunk_id)
    except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
        if is_not_found_error(exc):
            raise HTTPException(404, "图表预览已不可用") from exc
        raise
    return Response(image, media_type="image/png", headers={
        "Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff",
    })


# 将上游文档的当前状态转换成前端轮询使用的进度对象。
def document_progress(document: Document) -> DocumentProgress:
    return DocumentProgress(doc_id=document.doc_id, doc_name=document.doc_name, status=document.status,
                            chunk_count=len(document.chunks), processing_error=document.processing_error,
                            parse_progress=document.effective_parse_progress, file_size_bytes=document.file_size_bytes,
                            page_count=document.page_count, page_count_source=document.page_count_source)


# 【文件上传】接收知识库范围和上传文件，受理后返回 202 及文档解析进度。
@app.post("/wiki/documents", response_model=DocumentProgress, status_code=202)
# 校验上传文件，将上游创建的文档转换成前端轮询所需的进度信息。
async def wiki_upload_route(request: Request, scope: Annotated[Scope | None, Depends(browse_scope)],
                            file: Annotated[UploadFile, File()]) -> DocumentProgress:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    filename, content = await read_upload(file)
    capture_request_body(request, filename=filename)
    return document_progress(await upload_document(scope, filename, content))


# 【重新解析】传入知识库范围和文档 ID，受理后返回 202 及新进度，任务冲突时返回 409。
@app.post("/wiki/documents/{doc_id}/reparse", response_model=DocumentProgress, status_code=202)
async def wiki_document_reparse_route(
    doc_id: str, scope: Annotated[Scope | None, Depends(browse_scope)],
) -> DocumentProgress:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    key = (scope.user_id, scope.kb_id, doc_id)
    if key in active_ingests or key in active_reparse_requests:
        raise HTTPException(409, "文档正在编译或已提交重新解析")
    active_reparse_requests.add(key)
    try:
        document = await read_browsable_document(scope, doc_id)
        if document.status not in {"COMPLETED", "FAILED", "PAUSED"}:
            raise HTTPException(409, "文档正在解析，请等待当前任务完成")
        if not document.original_available:
            raise HTTPException(409, "当前文档没有可重新解析的原件")
        result = await retry_document(scope, doc_id)
        if result is None:
            raise HTTPException(502, "解析服务未返回重试状态")
        return document_progress(result)
    finally:
        active_reparse_requests.discard(key)


# 【解析轮询】按知识库和文档 ID 查询，返回单份文档的解析状态与进度。
@app.get("/wiki/documents/{doc_id}", response_model=DocumentProgress)
async def wiki_document_progress_route(doc_id: str,
                                       scope: Annotated[Scope | None, Depends(browse_scope)]) -> DocumentProgress:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    return document_progress(await read_browsable_document(scope, doc_id))


# 【文档摘要】按文档 ID 读取缓存，返回状态和摘要 HTML，尚无摘要时 HTML 为空。
@app.get("/wiki/documents/{doc_id}/profile")
async def wiki_document_profile_route(
    doc_id: str, scope: Annotated[Scope | None, Depends(browse_scope)],
) -> JSONResponse:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    document = await read_browsable_document(scope, doc_id)
    profile = await get_profile(document, cached_only=True)
    if profile is not None:
        html = render_profile(scope, profile, await page_entity_names(scope))
        result = {"status": "ready", "html": html}
    else:
        result = {"status": "pending" if profile_pending(document) else "unavailable", "html": ""}
    return JSONResponse(result, headers={"Cache-Control": "no-store"})


# 【删除文档】按知识库和文档 ID 删除文档，成功返回 204，无响应体。
@app.delete("/wiki/documents/{doc_id}", status_code=204)
async def wiki_delete_document_route(doc_id: str, scope: Annotated[Scope | None, Depends(browse_scope)]) -> Response:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    async with publication_lock, page_write_lock:
        await read_browsable_document(scope, doc_id)
        # 活动页面可能同时引用多个文档。先显示引用页，由用户决定如何处理这些 Wiki。
        pages = await find_pages_by_doc(scope, doc_id)
        if pages:
            titles = "、".join(page.title for page in pages[:5])
            remaining = f"等 {len(pages)} 页" if len(pages) > 5 else ""
            raise HTTPException(409, f"此文档仍被 Wiki 引用（{titles}{remaining}）。删除引用页后可再删除文档。")
        await delete_document(scope, doc_id)
    return Response(status_code=204)


# 【异步问答】接收知识库范围、任务 ID 和问题，提交后台任务后返回 202 和任务 ID。
# 接收指定用户和知识库范围内的提问。
# 通过本地 Mock 门禁后调用 Wiki 问答。
@app.post("/wiki/chat/jobs", status_code=202)
async def submit_chat(body: ChatRequest):
    scope = await browse_scope(body.user_id, body.kb_id)
    try:
        await chat.submit(scope, body.job_id, body.query, query)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"id": str(body.job_id)}


# 【历史问答】按知识库分页读取，可用 before 翻页或用 jobId 定位任务，返回对话记录及游标。
@app.get("/wiki/chat/history")
async def chat_history(
    scope: Annotated[Scope | None, Depends(browse_scope)],
    before: Annotated[int | None, Query(gt=0, le=2**63 - 1)] = None,
    job_id: Annotated[UUID | None, Query(alias="jobId")] = None,
):
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    page = await asyncio.to_thread(chat.history, scope, before, job_id)
    for turn in page["turns"]:
        if result := turn["result"]:
            sources = [QuerySource.model_validate(ref) for ref in result.pop("sources")]
            result["answer_html"] = render_answer_html(scope, result["answer"], sources)
    return JSONResponse(page, headers={"Cache-Control": "no-store"})


# 【同步问答】传入 userId、kbId 和 query，返回回答模式、答案、相关页面、文档及引用。
@app.post("/wiki/query", response_model=QueryResponse)
async def query_route(body: QueryRequest, request: Request) -> QueryResponse:
    capture_request_body(request, userId=body.user_id, kbId=body.kb_id, query=body.query)
    require_local_mock()
    # 上游接口 A04、A02、A01（间接）：检查范围，读取原文供本地召回并回查引用。
    result = await query(body.user_id, body.kb_id, body.query)
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    return result.model_copy(update={"answer_html": render_answer_html(scope, result.answer, result.sources)})


@app.get("/wiki/lint", response_class=HTMLResponse)
async def lint_browser(scope: Annotated[Scope | None, Depends(browse_scope)],
                       report_id: Annotated[UUID | None, Query(alias="reportId")] = None):
    if scope is None:
        return render_lint(None, [], None, {})
    history = await lint_history(scope)
    if report_id is None and history:
        report_id = next((rid for _, rid, ingest in history if not ingest), history[0][1])
    report = await read_lint_report(scope, report_id) if report_id else None
    if report_id and report is None:
        raise HTTPException(404, "当前知识库内没有此巡检报告")
    pages = {}
    if report:
        ids = list(dict.fromkeys(pid for issue in report.issues for pid in
                                 (issue.page_id, issue.related_page_id) if pid))
        for start in range(0, len(ids), 100):
            pages.update(await batch_read_pages(scope, ids[start:start + 100]))
    return render_lint(scope, history, report, pages)


# 【巡检接口】传入 userId、kbId 和可选的 enableSemantic，返回巡检报告和发现的问题。
# 接收知识库巡检请求及可选的语义检查开关。
# 通过本地 Mock 门禁后执行巡检并转换为路由响应模型。
@app.post("/wiki/lint", response_model=LintResponse)
async def lint_route(body: LintRequest, request: Request) -> LintResponse:
    capture_request_body(request, userId=body.user_id, kbId=body.kb_id, enableSemantic=body.enable_semantic)
    require_local_mock()
    # 上游接口 A04、A01（间接）：巡检检查知识库范围，并在存在引用时回查原文。
    return LintResponse.model_validate((await full_lint(body.user_id, body.kb_id, body.enable_semantic)).model_dump())


# 【报告查询】按知识库和报告 UUID 读取已保存的报告，返回问题及待确认方案。
# 按报告 ID 查看当前范围内的巡检结果及待确认方案。
# 此入口供人工审核报告。
@app.get("/wiki/lint/reports/{report_id}", response_model=LintResponse)
async def lint_report_route(report_id: UUID, scope: Annotated[Scope | None, Depends(browse_scope)]) -> LintResponse:
    if scope is None:
        raise HTTPException(400, "请提供用户 ID 和知识库 ID")
    report = await read_lint_report(scope, report_id)
    if report is None:
        raise HTTPException(404, "当前知识库内没有此巡检报告")
    return LintResponse.model_validate(report.model_dump())


# 【确认合并】传入报告 ID、方案 ID 和可选的主页面 ID，返回合并状态及主页面和归档页面 ID。
# 接收人工确认后的合并请求。
# 校验知识库范围后，将已保存的方案交给合并服务执行。
@app.post("/wiki/lint/merge", response_model=LintMergeResponse)
async def lint_merge_route(body: LintMergeRequest) -> LintMergeResponse:
    require_local_mock()
    scope = Scope(user_id=body.user_id, kb_id=body.kb_id)
    # 上游接口 A04：检查当前知识库范围。
    await get_kb_config(scope)
    try:
        return await apply_page_merge(scope, body)
    except MergeConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
