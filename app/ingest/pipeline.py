"""串联文档读取、查重、知识抽取、页面编译、关系生成和发布前检查，将通过检查的页面写入 Milvus。

页面的保存和更新由 storage 目录中的模块执行。
"""

import asyncio
from collections import Counter
from collections.abc import AsyncIterator, Callable
from itertools import zip_longest
from typing import Any
from uuid import uuid4

from app.clients.knowledge_client import get_document
from app.documents.profile import get_profile, schedule_profile
from app.ingest.compiler import PreparedPage, compile_page, normalize_name, prepare_page
from app.ingest.ranking import adaptive_count, rank_candidates
from app.ingest.dedup import detect_duplicate_documents
from app.ingest.extractor import extract_knowledge, prepare_context
from app.ingest.graph import build_relations, collect_relation_evidence, prepare_relation_pages, select_candidate_pages, validate_relations
from app.ingest.identity import route_document_topics, composite_section_owner, distribute_parallel_entities, merge_repeated_knowledge, route_subject_sections
from app.lint.pipeline import light_lint
from app.models import Chunk, CompileResult, Document, IngestResponse, IngestState, KnowledgeObject, LintReport, Scope, TaskProgress, WikiPage
from app.storage.state_store import get_ingest_state, list_ingest_states, save_dedup_result, save_ingest_state, save_lint_report
from app.storage.wiki_store import MERGED_PAGE_TYPE, batch_read_pages, coordinated_parts, identity_names, list_graph_pages, resolve_page, upsert_page, upsert_pages
from app.utils.hashing import hash_chunks
from app.utils.logger import log_activity, log_event, timed_event
from app.utils.performance import performance_run, record_document_metadata
from app.wiki_config import WikiConfig, get_wiki_config
from app.page_browser.types import remember_published_subtypes


# 本地服务的删除和 Ingest 发布共用此锁，LLM 编译可以在锁外执行。
publication_lock = asyncio.Lock()
# 本地单进程内登记真实运行中的导入，持久化 pending 记录可能来自上次异常退出。
active_ingests: set[tuple[str, str, str]] = set()
active_reparse_requests: set[tuple[str, str, str]] = set()
active_compile_progress: dict[tuple[str, str, str], TaskProgress] = {}


def compile_progress(scope: Scope, doc_id: str, status: str) -> TaskProgress:
    if status == "compiling":
        return active_compile_progress.get((scope.user_id, scope.kb_id, doc_id),
                                           TaskProgress(stage="prepare", label="准备编译", percent=0))
    labels = {"completed": "编译完成", "failed": "编译失败", "interrupted": "上次编译中断", "stale": "待重新编译"}
    return TaskProgress(stage=status or "idle", label=labels.get(status, "未编译"),
                        percent=100 if status == "completed" else 0)


def _set_compile_progress(scope: Scope, doc_id: str, stage: str, label: str, percent: int,
                          *, completed: int | None = None, total: int | None = None) -> None:
    key = (scope.user_id, scope.kb_id, doc_id)
    if key in active_ingests:
        active_compile_progress[key] = TaskProgress(stage=stage, label=label, percent=percent,
                                                    completed=completed, total=total)


# 根据知识库和可选的文档清单，返回文档 ID 到编译状态的映射。
async def compile_statuses(scope: Scope, documents: list[Document] | None = None) -> dict[str, str]:
    revisions = {doc.doc_id: doc.parse_revision for doc in documents or []}
    statuses = {state.doc_id: (
        "stale" if state.status == "completed" and revisions.get(state.doc_id, state.parse_revision) != state.parse_revision
        else "interrupted" if state.status == "pending" else state.status
    ) for state in await list_ingest_states(scope)}
    statuses.update({doc_id: "compiling" for user_id, kb_id, doc_id in active_ingests
                     if (user_id, kb_id) == (scope.user_id, scope.kb_id)})
    return statuses


# 按配置分批抽取文档片段并更新任务进度，按批次返回知识对象列表。
async def _extract_batches(doc_id: str, chunks: list[Chunk], config: WikiConfig,
                           progress: Callable[[int, int], None] | None = None, *, document_name: str = "", document_type: str = "") -> list[list[KnowledgeObject]]:
    batches = prepare_context(chunks, config, document_name=document_name, document_type=document_type)
    results: list[list[KnowledgeObject]] = [[] for _ in batches]
    pending = iter(enumerate(batches))
    completed = 0
    if progress:
        progress(completed, len(batches))

    async def extract() -> None:
        nonlocal completed
        for index, batch in pending:
            # 批次只依赖自身输入。按批次下标保存结果，完成先后不会改变合并顺序。
            with (log_activity(f"抽取第 {index + 1} 批知识对象"),
                  timed_event("ingest.extract", doc_id=doc_id, batch=index + 1,
                              total_batches=len(batches), chunks=len(batch)) as event):
                result = await extract_knowledge(batch, config, document_name=document_name, document_type=document_type)
                results[index] = result
                event["knowledge_objects"] = len(result)
                completed += 1
                if progress:
                    progress(completed, len(batches))

    workers = [asyncio.create_task(extract()) for _ in range(min(config.extract_concurrency, len(batches)))]
    try:
        await asyncio.gather(*workers)
    finally:
        # 有一批失败或导入请求被取消时，取消还在进行的抽取，再由导入流程记录失败。
        for worker in workers:
            if not worker.done():
                worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return results


# 结合原文片段编译知识对象，逐个产出对象及对应的编译结果或异常。
async def _compile_objects(
    scope: Scope, objects: list[KnowledgeObject], chunks: list[Chunk], config: WikiConfig,
    staged: dict[str, WikiPage], *, metrics: dict[str, Any] | None = None, document_summary: str = "",
) -> AsyncIterator[tuple[KnowledgeObject, CompileResult | Exception]]:
    """复用匹配结果，先选定新建名额，再并发编译。已有页更新不消耗名额。"""
    width = config.compile_concurrency
    plans: list[PreparedPage | CompileResult | BaseException] = []
    blocks: dict[int, str] = {}
    order = list(range(len(objects)))
    # 小文档不触发动态截断且一定在上限内时，沿用原有逐批匹配路径。
    if len(objects) >= 6 or len(objects) > config.max_pages_per_ingest:
        for start in range(0, len(objects), width):
            plans.extend(await asyncio.gather(*(
                prepare_page(scope, obj, chunks, config, staged=staged) for obj in objects[start:start + width]
            ), return_exceptions=True))
        with timed_event("ingest.rank") as event:
            candidates = {i: plan.knowledge for i, plan in enumerate(plans)
                          if isinstance(plan, PreparedPage) and plan.can_create(config)}
            # 已有页可作为图节点，但不参与新建名额竞争。
            context = {i: plan.knowledge for i, plan in enumerate(plans) if isinstance(plan, PreparedPage)}
            ranked = rank_candidates(candidates, config.rrf_k, summary=document_summary, context=context)
            count = adaptive_count([score for _, score in ranked], config.max_pages_per_ingest)
            event.update(candidates=len(ranked), selected=count, limit=config.max_pages_per_ingest)
            if metrics is not None:
                metrics.update(new_candidate_count=len(ranked), selected_candidate_count=count)
            for rank, (i, score) in enumerate(ranked, 1):
                if rank > count:
                    blocks[i] = f"新建候选排名 {rank}/{len(ranked)}，本篇选取前 {count}，RRF={score:.6f}"
            # 先处理已有页和入选对象，让其余对象仍有机会匹配本轮暂存页。
            order = [i for i in order if i not in candidates] + [i for i, _ in ranked]

    async def run(i: int, snapshot: dict[str, WikiPage], *, retry: bool = False) -> CompileResult:
        if not plans:
            return await compile_page(scope, objects[i], chunks, config, staged=snapshot)
        plan = plans[i]
        if isinstance(plan, BaseException):
            raise plan
        if isinstance(plan, CompileResult):
            return plan
        # 预匹配之后暂存页可能已改变归属或内容。重新匹配时也不能新增名额。
        name = normalize_name(plan.knowledge.name)
        stale = retry or not snapshot.keys().isdisjoint(plan.available) or any(
            name in identity_names(value) for page in snapshot.values()
            for value in (page.title, page.normalized_name, *page.aliases)
        )
        block = blocks.get(i, "")
        if block and not stale and not plan.available:
            return CompileResult(action="skip", knowledge=plan.knowledge, reason=block,
                                 related_page_ids=plan.recalled_ids)
        if stale and not plan.can_create(config):
            block = "原匹配对象仅允许更新已有页面"
        return await compile_page(scope, objects[i], chunks, config, staged=snapshot,
                                  prepared=None if stale else plan, creation_block=block)

    for start in range(0, len(order), width):
        batch = order[start:start + width]
        snapshot = staged.copy()
        with timed_event("ingest.compile_batch", objects=len(batch), concurrency=width):
            results = await asyncio.gather(*(run(i, snapshot) for i in batch), return_exceptions=True)
        for i, result in zip(batch, results, strict=True):
            knowledge = objects[i]
            if isinstance(result, Exception):
                yield knowledge, result
                continue
            if isinstance(result, BaseException):
                raise result
            # 前序对象可能更新同一个候选页，也可能创建了与当前对象同名的页面。
            # 不能把基于旧正文生成的完整页面直接覆盖最新暂存结果。
            changed = {pid: page for pid, page in staged.items() if snapshot.get(pid) != page}
            candidate_ids = set(result.related_page_ids)
            names = {normalize_name(name) for name in [result.knowledge.name, *result.knowledge.aliases]}
            if result.page:
                candidate_ids.add(result.page.page_id)
                names.update(normalize_name(name) for name in [result.page.title, *result.page.aliases])
            if candidate_ids.intersection(changed) or any(
                names.intersection(normalize_name(name) for name in [page.title, page.normalized_name, *page.aliases])
                for page in changed.values()
            ):
                log_event("ingest.compile_conflict_retry", knowledge_name=knowledge.name)
                try:
                    result = await run(i, staged, retry=True)
                except Exception as exc:
                    result = exc
            # 调用方在下一次迭代前完成暂存，后续结果才能检测到冲突。
            yield knowledge, result


# 根据用户、知识库、文档 ID 和强制编译开关执行导入，返回编译状态及涉及的页面 ID。
# 读取原文、检查变更，并依次执行抽取、编译和发布。
# 记录跳过项、已发布页面和完成或失败状态。
async def ingest(user_id: str, kb_id: str, doc_id: str, *, force: bool = False) -> IngestResponse:
    scope = Scope(user_id=user_id, kb_id=kb_id)
    key = (user_id, kb_id, doc_id)
    # 同一文档重复提交时复用正在运行的任务状态，避免同时编译和覆盖状态。
    if key in active_ingests:
        return IngestResponse(status="in_progress")
    if key in active_reparse_requests:
        return IngestResponse(status="not_ready")
    active_ingests.add(key)
    _set_compile_progress(scope, doc_id, "prepare", "读取原文", 0)
    try:
        log_event("ingest.started", doc_id=doc_id, **scope.model_dump(), status="compiling")
        return await _tracked_ingest(scope, doc_id, force=force) if force else await _tracked_ingest(scope, doc_id)
    finally:
        active_ingests.discard(key)
        active_compile_progress.pop(key, None)


async def _tracked_ingest(scope: Scope, doc_id: str, *, force: bool = False) -> IngestResponse:
    # HTTP 导入和定时导入都从这里计时，覆盖取原文到发布及状态保存。
    with (performance_run(scope, "compile", doc_id=doc_id) as metrics,
          timed_event("ingest.result", minutes=True, doc_id=doc_id, page_titles=[], **scope.model_dump()) as summary):
        try:
            result = await _ingest_document(scope, doc_id, summary, force=force)
            summary.update(status=result.status, page_count=len(result.page_ids))
            metrics["status"] = result.status
            return result
        finally:
            for key in ("extracted_object_count", "organized_object_count", "created_page_count", "updated_page_count",
                        "new_candidate_count", "selected_candidate_count"):
                if key in summary:
                    metrics[key] = summary[key]
            metrics.update(page_count=summary.get("page_count", 0), published_count=len(summary["page_titles"]),
                           doc_name=summary.get("doc_name"), skipped=summary.get("skipped", 0),
                           compile_errors=summary.get("compile_errors", 0))


# 对指定文档执行查重、抽取、页面编译与保存，返回本次导入结果。
async def _ingest_document(scope: Scope, doc_id: str, summary: dict[str, Any], *, force: bool = False) -> IngestResponse:
    config = get_wiki_config()
    # 上游接口 A01：读取待导入文档及其原文分片。
    document = await get_document(scope, doc_id)
    record_document_metadata(document)
    summary["doc_name"] = document.doc_name
    if document.status != "COMPLETED":
        return IngestResponse(status="not_ready")
    schedule_profile(document)
    if not document.chunks:
        raise ValueError("已完成的文档缺少原文 Chunk")
    chunks = sorted(document.chunks, key=lambda chunk: (chunk.order, chunk.chunk_id))
    content_hash = hash_chunks(chunks)
    previous = await get_ingest_state(scope, doc_id)
    retained_page_ids = []
    # 逐对象异常会保留在 skipped。允许对已有部分结果的旧文档再次编译。
    has_compile_errors = previous and any(item.reason.startswith("编译异常（") for item in previous.skipped)
    if previous and previous.status == "completed" and previous.content_hash == content_hash and previous.parse_revision == document.parse_revision:
        existing = await batch_read_pages(scope, previous.page_ids)
        missing = any(page_id not in existing for page_id in previous.page_ids)
        for page in existing.values():
            if page.page_type == MERGED_PAGE_TYPE and await resolve_page(scope, page.page_id) is None:
                missing = True
                break
        if not missing and not has_compile_errors and not force:
            summary["page_titles"] = [existing[page_id].title for page_id in previous.page_ids]
            return IngestResponse(status="unchanged", page_ids=previous.page_ids,
                                  merge_review_report_id=previous.merge_review_report_id)
        if not missing:
            retained_page_ids = previous.page_ids.copy()
    if previous and previous.status != "completed":
        retained_page_ids = previous.page_ids.copy()
    state = IngestState(**scope.model_dump(), doc_id=doc_id, content_hash=content_hash, parse_revision=document.parse_revision, status="pending",
                        page_ids=retained_page_ids)
    await save_ingest_state(state)
    try:
        _set_compile_progress(scope, doc_id, "dedup", "检查文档重复", 5)
        # 检查wiki重复，调depup.py
        with (log_activity("检查文档重复"),
              timed_event("ingest.dedup", doc_id=doc_id, semantic=config.enable_semantic_dedup) as event):
            # 上游接口 P01（可选）：召回语义重复候选，记录结果后继续导入。
            dedup = await detect_duplicate_documents(
                scope, document, content_hash, await list_ingest_states(scope), semantic=config.enable_semantic_dedup,
            )
            event.update(duplicate_doc_ids=dedup.matches, dedup_status=dedup.status)
            if dedup.error_type:
                event["error_type"] = dedup.error_type
        await save_dedup_result(scope, doc_id, dedup.matches)
        state = state.model_copy(update={"dedup_status": dedup.status})
        await save_ingest_state(state)
        staged: dict[str, WikiPage] = {}
        subtype_labels: dict[str, str] = {}
        compiled_candidates: list[list[str]] = []
        relation_lookup_ids: list[str] = []
        objects: dict[tuple, KnowledgeObject] = {}

        def extraction_progress(done: int, total: int) -> None:
            _set_compile_progress(scope, doc_id, "extract", "抽取知识对象",
                                  10 + round(25 * done / max(total, 1)), completed=done, total=total)

        profile = await get_profile(document, cached_only=True)
        batches = await _extract_batches(
            doc_id, chunks, config, extraction_progress,
            document_name=document.doc_name, document_type=profile.doc_type if profile else "",
        )
        summary["extracted_object_count"] = sum(map(len, batches))
        for extracted in batches:
            for knowledge in extracted:
                # 重叠 Chunk 的完全相同抽取只处理一次，同名且证据不同的对象保留用于消歧。
                key = (normalize_name(knowledge.name), knowledge.page_type, knowledge.model_dump_json())
                objects[key] = knowledge

        extracted = route_document_topics(list(objects.values()), document.doc_name)
        _set_compile_progress(scope, doc_id, "organize", "整理独立知识对象", 35)
        has_parallel = any(item.page_type == "entity" and item.independent and len(coordinated_parts(item.name)) > 1
                           for item in extracted)
        repeated = Counter((normalize_name(item.name), item.page_type) for item in extracted if item.independent)
        has_subtopic = any(item.independent and item.page_type == "concept" and composite_section_owner(item.name)
                           for item in extracted)
        published = await list_graph_pages(scope) if (has_parallel or has_subtopic or (
            config.enable_exact_name_match and any(count > 1 for count in repeated.values())
        )) else []
        if has_parallel:
            extracted = distribute_parallel_entities(extracted, published)
        # 同名且存在共同来源、明确别名或唯一已发布目标时，合并证据再编译。
        extracted = merge_repeated_knowledge(extracted, published if config.enable_exact_name_match else [])
        extracted = route_subject_sections(extracted, published)
        total_objects = len(extracted)
        summary["organized_object_count"] = total_objects
        new_page_ids: set[str] = set()
        summary["created_page_count"] = summary["updated_page_count"] = 0
        done = 0
        first_compile_error: Exception | None = None
        _set_compile_progress(scope, doc_id, "compile", "匹配并编译 Wiki",
                              35, completed=0, total=total_objects)
        if not profile and not document.doc_summary:
            profile = await get_profile(document, cached_only=True)
        async for knowledge, result in _compile_objects(
            scope, extracted, chunks, config, staged, metrics=summary,
            document_summary=document.doc_summary or (profile.summary if profile else ""),
        ):
            try:
                if isinstance(result, Exception):
                    raise result
                page = result.page
                if page is None:
                    # 跳过记录保留抽取对象和原文引用，便于排查或在补齐证据后重新处理。
                    log_event("ingest.skip", doc_id=doc_id, knowledge_name=knowledge.name, reason=result.reason)
                    state.skipped.append(result)
                    await save_ingest_state(state)
                    continue
                if result.action == "create":
                    new_page_ids.add(page.page_id)
                if page.page_id in staged:
                    page = page.model_copy(update={"version": staged[page.page_id].version})
                staged[page.page_id] = page
                if result.knowledge.subtype and result.knowledge.page_type == page.page_type:
                    subtype_labels[page.page_id] = result.knowledge.subtype
                compiled_candidates.append(result.related_page_ids[:config.relation_candidate_top_k])
                if not result.related_page_ids:
                    relation_lookup_ids.append(page.page_id)
            except Exception as exc:
                summary["compile_errors"] = summary.get("compile_errors", 0) + 1
                if first_compile_error is None:
                    first_compile_error = exc
                log_event("ingest.compile_error", doc_id=doc_id, knowledge_name=knowledge.name,
                          error_type=type(exc).__name__, error=str(exc)[:200])
                error_result = CompileResult(
                    action="skip", knowledge=knowledge,
                    reason=f"编译异常（{type(exc).__name__}），请检查模型输出或重试",
                )
                state.skipped.append(error_result)
                await save_ingest_state(state)
            finally:
                done += 1
                _set_compile_progress(scope, doc_id, "compile", "匹配并编译 Wiki",
                                      35 + round(40 * done / max(total_objects, 1)),
                                      completed=done, total=total_objects)

        # 正常跳过可以没有产出。出现异常且本轮没有可发布页面时，保留原始错误。
        if not staged and first_compile_error is not None:
            raise first_compile_error
        if staged:
            _set_compile_progress(scope, doc_id, "relations", "构建知识关系", 75)
            pages = list(staged.values())
            # 按各对象的候选排名轮流收集，避免前几个对象占满全文关系候选名额。
            compiled_candidate_ids = [pid for row in zip_longest(*compiled_candidates) for pid in row if pid]
            # 模型接口 Chat Completions（间接）：有可用页面和证据时生成关系。
            with timed_event("ingest.relations"):
                nearby_matches = {}
                related = await select_candidate_pages(scope, pages, compiled_candidate_ids, relation_lookup_ids, nearby_matches, chunks)
                relation_chunks = await collect_relation_evidence(scope, pages, related, chunks)
                rejected_existing = set()
                duplicate_issues = []
                relations = validate_relations(
                    await build_relations(pages, related, relation_chunks, rejected_existing, nearby_matches, duplicate_issues),
                    {*staged, *(page.page_id for page in related)},
                    {chunk.source_ref for chunk in relation_chunks},
                )
            pages, related_updates = prepare_relation_pages(pages, related, relations, rejected_existing)
            publish_pages = [*pages, *related_updates]
            if config.lint_after_ingest:
                _set_compile_progress(scope, doc_id, "lint", "发布前巡检", 87)
                # 上游接口 A01（间接）：发布前检查引用时回查原文。
                with timed_event("ingest.lint"):
                    report = await light_lint(scope, publish_pages)
                if any(issue.severity == "error" for issue in report.issues):
                    raise ValueError("Light Lint 阻止发布")
            _set_compile_progress(scope, doc_id, "publish", "写入 Wiki 页面", 93)
            async with publication_lock:
                # 模型运行期间文档可能已删除，发布前回查 A01，避免写入失效引用。
                current_document = await get_document(scope, doc_id)
                if current_document.status != "COMPLETED" or current_document.parse_revision != document.parse_revision:
                    raise ValueError("原文解析版本已变化，请重新编译")
                # 标准起点可能属于未编译的相关页，所有涉及的页面一起校验版本、发布。
                batch = len(publish_pages) > 1 or bool(relations or related_updates or any(page.relations for page in pages))
                if batch:
                    with timed_event("ingest.publish", doc_id=doc_id, page_count=len(publish_pages)):
                        await upsert_pages(scope, publish_pages)
                for page in pages:
                    if not batch:
                        with timed_event("ingest.publish", doc_id=doc_id, page_id=page.page_id,
                                         title=page.title, version=page.version):
                            await upsert_page(scope, page)
                    summary["created_page_count" if page.page_id in new_page_ids else "updated_page_count"] += 1
                    summary["page_titles"].append(page.title)
                    if page.page_id not in state.page_ids:
                        state.page_ids.append(page.page_id)
                    await save_ingest_state(state)
                await remember_published_subtypes(scope, pages, subtype_labels)
                if duplicate_issues:
                    versions = {page.page_id: page.version for page in publish_pages}
                    for issue in duplicate_issues:
                        proposal = issue.merge_proposal
                        proposal.page_versions = {pid: versions.get(pid, version)
                                                  for pid, version in proposal.page_versions.items()}
                    report = LintReport(report_id=uuid4(), issues=duplicate_issues)
                    await save_lint_report(scope, report, from_ingest=True)
                    state = state.model_copy(update={"merge_review_report_id": report.report_id})
        _set_compile_progress(scope, doc_id, "finish", "保存编译结果", 99)
        await save_ingest_state(state.model_copy(update={"status": "completed"}))
    except Exception:
        # 已写入的页面 ID 保留给后续恢复，失败批次绝不能记为完成。
        await save_ingest_state(state.model_copy(update={"status": "failed"}))
        summary.update(status="failed", page_count=len(state.page_ids), skipped=len(state.skipped))
        raise
    summary["skipped"] = len(state.skipped)
    return IngestResponse(status="completed", page_ids=state.page_ids,
                          merge_review_report_id=state.merge_review_report_id)
