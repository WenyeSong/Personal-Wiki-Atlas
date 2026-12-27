"""验证 Wiki 质量巡检、人工确认合并、文档变更检测和每日调度。"""

from app.ingest.graph import calculate_weight
from app.lint.structural import check_duplicates, check_orphans
from app.models import SourceRef, WikiPage


# 检查同一文档的多个片段只计一次关系权重。
# 确认没有关系的页面会触发孤立页告警。
def test_weights_count_unique_documents_and_orphans_warn():
    refs = [SourceRef(kb_id="kb", doc_id="doc", chunk_id=str(index)) for index in range(5)]
    assert calculate_weight(refs) == 1
    page = WikiPage(user_id="u", kb_id="kb", page_id="p", title="标题",
                    normalized_name="标题", page_type="concept", content="正文")
    orphan = check_orphans([page])[0]
    assert orphan.severity == "warning"
    assert "原文证据" in orphan.suggestion
    duplicate = check_duplicates([page, page.model_copy(update={"page_id": "duplicate"})])[0]
    assert (duplicate.page_id, duplicate.related_page_id) == ("duplicate", "p")
    assert "主页面" in duplicate.suggestion


# 搭建带 Mock 原文和模型替身的全量巡检测试。
# 分别覆盖纯结构检查和启用语义检查的结果。
def test_full_lint_runs_structural_and_optional_semantic_checks(monkeypatch, tmp_path):
    import asyncio
    import json
    from functools import partial

    import httpx
    import pytest

    from app.clients import knowledge_client
    from app.lint import pipeline, semantic
    from app.models import Scope
    from app.storage import state_store
    from mock_service.main import app as mock_app

    scope = Scope(user_id="user001", kb_id="kb001")
    page = WikiPage(**scope.model_dump(), page_id="p", title="胡桃", normalized_name="胡桃",
                    page_type="character", content="# 胡桃", sources=[
                        SourceRef(kb_id="kb001", doc_id="doc001", chunk_id="1"),
                        SourceRef(kb_id="kb001", doc_id="doc001", chunk_id="missing"),
                    ])
    candidate = page.model_copy(update={"page_id": "candidate", "sources": []})
    merge_issue = {
        "code": "duplicate", "message": "页面指向同一实体", "page_id": page.page_id,
        "related_page_id": candidate.page_id, "suggested_primary_page_id": page.page_id,
        "suggestion": "保留胡桃页面，合并候选页面的别名及有原文依据的内容。",
    }

    # 为巡检返回测试页面。
    # 断言读页请求使用设定的范围。
    async def list_pages(authorized):
        assert authorized == scope
        return [page]

    # 为当前页面返回一个相似候选。
    # 检查待检页面和授权范围。
    async def find_candidates(authorized, target):
        assert authorized == scope and target == page
        return [candidate]

    # 确保语义巡检只收到仍能找到的原文片段。
    # 返回一个针对测试页面的语义问题。
    async def lint_response(system, body, **kwargs):
        context = json.loads(body)
        assert [chunk["chunk_id"] for chunk in context["chunks"]] == ["1"]
        return {"issues": [
            {"code": "missing_fact", "message": "检查摘要及证据", "page_id": page.page_id},
            merge_issue,
        ]}

    transport = httpx.ASGITransport(app=mock_app)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    monkeypatch.setattr(pipeline, "list_pages", list_pages)
    monkeypatch.setattr(pipeline, "find_duplicate_candidates", find_candidates)
    monkeypatch.setattr(semantic, "call_llm", lint_response)
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    # 分别运行结构巡检和开启语义巡检的全量检查。
    # 断言问题集合符合预期，并确认两份报告都已保存。
    async def check():
        # 上游接口 A04、A01（间接）：全量结构检查确认范围并回查引用。
        structural = await pipeline.full_lint(scope.user_id, scope.kb_id)
        assert {issue.code for issue in structural.issues} == {"source", "orphan"}
        assert all(issue.suggestion for issue in structural.issues)
        # 上游接口 A04、A01（间接）：结构与语义检查都使用当前范围的引用。
        combined = await pipeline.full_lint(scope.user_id, scope.kb_id, enable_semantic=True)
        assert {issue.code for issue in combined.issues} == {"source", "orphan", "missing_fact", "duplicate"}
        assert all(issue.suggestion for issue in combined.issues)
        reports = [json.loads(path.read_text())["report"]["issues"] for path in tmp_path.glob("*/lint/*.json")]
        assert len(reports) == 2
        stored_merge = next(issue for report in reports for issue in report if issue["code"] == "duplicate")
        assert stored_merge.pop("merge_proposal")["page_versions"] == {"p": 1, "candidate": 1}
        assert stored_merge == {**merge_issue, "severity": "warning"}

        merge_issue["suggested_primary_page_id"] = "unseen"
        with pytest.raises(ValueError, match="主页面"):
            await pipeline.full_lint(scope.user_id, scope.kb_id, enable_semantic=True)

    asyncio.run(check())


def test_human_can_apply_reviewed_merge_and_open_old_link(monkeypatch, tmp_path):
    import asyncio
    from uuid import uuid4

    import httpx

    from app import main
    from app.lint import repair
    from app.models import LintIssue, LintReport, PageMergeProposal, Relation, Scope
    from app.storage import state_store, wiki_store

    scope = Scope(user_id="u", kb_id="kb")
    sources = [SourceRef(kb_id="kb", doc_id=doc_id, chunk_id="1") for doc_id in ("a", "b")]
    primary = WikiPage(**scope.model_dump(), page_id="full", title="大语言模型",
                       normalized_name="大语言模型", page_type="concept", content="定义", sources=sources[:1])
    other = primary.model_copy(update={
        "page_id": "short", "title": "LLM", "content": "使用示例", "sources": sources[1:],
    })
    neighbor = primary.model_copy(update={"page_id": "neighbor", "relations": [
        Relation(from_page_id="neighbor", to_page_id="short", relation_type="mentions",
                 reason="原文提及", sources=sources[1:], weight=1),
    ]})
    pages = {page.page_id: page for page in (primary, other, neighbor)}
    writes = []
    proposal = PageMergeProposal(proposal_id=uuid4(), page_versions={"full": 1, "short": 1})
    report = LintReport(report_id=uuid4(), issues=[
        LintIssue(code="duplicate", message="同一概念", page_id="short", related_page_id="full",
                  suggested_primary_page_id="full", merge_proposal=proposal),
    ])

    async def get_kb_config(authorized):
        assert authorized.kb_id == scope.kb_id
        return {}

    async def get_sources(authorized, refs):
        assert authorized == scope
        return dict.fromkeys(refs)

    async def list_pages(authorized):
        assert authorized == scope
        return list(pages.values())

    async def write(authorized, updates):
        assert authorized == scope
        writes.append(updates)
        pages.update({page.page_id: page for page in updates})

    async def read_pages(authorized, ids):
        assert authorized == scope
        return {page_id: pages[page_id] for page_id in ids if page_id in pages}

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(main, "get_kb_config", get_kb_config)
    monkeypatch.setattr(repair, "get_sources", get_sources)
    monkeypatch.setattr(repair, "list_pages", list_pages)
    monkeypatch.setattr(repair, "upsert_existing_pages", write)
    monkeypatch.setattr(repair, "batch_read_pages", read_pages)
    monkeypatch.setattr(main, "batch_read_pages", read_pages)
    monkeypatch.setattr(wiki_store, "batch_read_pages", read_pages)

    async def check():
        await state_store.save_lint_report(scope, report)
        body = {"userId": "u", "kbId": "kb", "reportId": str(report.report_id),
                "proposalId": str(proposal.proposal_id)}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            scoped = {"userId": "u", "kbId": "kb"}
            view = await client.get("/wiki/lint", params=scoped)
            assert view.status_code == 200 and f'data-proposal="{proposal.proposal_id}"' in view.text
            assert 'value="full" selected' in view.text and 'value="short"' in view.text
            assert not writes
            lookup = await client.get(f"/wiki/lint/reports/{report.report_id}", params=scoped)
            assert lookup.json()["issues"][0]["merge_proposal"]["proposal_id"] == str(proposal.proposal_id)
            assert (await client.post("/wiki/lint/merge", json={**body, "userId": "other"})).status_code == 404
            pages["short"] = other.model_copy(update={"version": 2})
            stale = await client.get("/wiki/lint", params=scoped)
            assert "页面版本已变化" in stale.text and "<form data-proposal" not in stale.text
            assert (await client.post("/wiki/lint/merge", json=body)).status_code == 409
            assert not writes
            pages["short"] = other

            result = await client.post("/wiki/lint/merge", json=body)
            assert result.json() == {"status": "merged", "primary_page_id": "full", "merged_page_id": "short"}
            assert pages["full"].sources == sources and pages["full"].aliases == ["LLM"]
            assert pages["full"].content == "定义\n\n使用示例"
            assert pages["short"].content == other.content
            assert pages["neighbor"].relations[0].to_page_id == "full"
            merged = await client.get("/wiki/lint", params=scoped)
            assert "已合并至" in merged.text and "<form data-proposal" not in merged.text
            repeated = await client.post("/wiki/lint/merge", json=body)
            assert repeated.json()["status"] == "already_merged"
            assert len(writes) == 1
            old_link = await client.get("/wiki/pages/short", params=scoped)
            assert old_link.status_code == 307 and "/wiki/pages/full?" in old_link.headers["location"]

    asyncio.run(check())


# 用模拟知识库和临时状态目录验证同步检查。
# 覆盖未编译文档和内容未变化的已编译文档。
def test_sync_detects_changed_or_uncompiled_mock_documents(monkeypatch, tmp_path):
    import asyncio
    from functools import partial

    import httpx

    from app.clients import knowledge_client
    from app.lint.sync import sync_documents
    from app.models import IngestState, Scope
    from app.storage import state_store
    from app.utils.hashing import hash_chunks
    from mock_service.main import app as mock_app

    scope = Scope(user_id="user001", kb_id="kb001")
    transport = httpx.ASGITransport(app=mock_app)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    # 首次同步确认同一知识库的五份文档均待编译。
    # 保存其中一份文档的成功记录后，确认同步不再返回它。
    async def check():
        # 上游接口 A02、A01（间接）：同步读取文档列表和详情。
        expected = {"doc001", "doc002", "doc004", "doc005", "doc006"}
        first = await sync_documents(scope)
        assert {item.doc_id for item in first} == expected
        assert all(item.reason == "uncompiled" for item in first)
        # 上游接口 A01：读取文档详情作为已编译状态的基准。
        original = await knowledge_client.get_document(scope, "doc001")
        await state_store.save_ingest_state(IngestState(
            **scope.model_dump(), doc_id=original.doc_id,
            content_hash=hash_chunks(original.chunks), status="completed",
        ))
        await state_store.save_ingest_state(IngestState(
            **scope.model_dump(), doc_id="doc002", content_hash="older-hash", status="completed",
        ))
        await state_store.save_ingest_state(IngestState(
            **scope.model_dump(), doc_id="doc004", content_hash="previous-attempt", status="failed",
        ))
        found = {item.doc_id: item for item in await sync_documents(scope)}
        assert set(found) == expected - {"doc001"}
        assert found["doc002"].reason == "content_changed"
        assert found["doc002"].doc_name == "原神料理介绍.pdf"
        assert found["doc004"].reason == "retry" and found["doc004"].previous_status == "failed"

    asyncio.run(check())


def test_daily_scheduler_registers_a_single_job_per_scope(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from app import scheduler
    from app.config import Settings
    from app.models import Scope

    scope = Scope(user_id="user001", kb_id="kb002")
    settings = Settings(scheduler_scopes=[scope, scope], scheduler_hour=2, scheduler_minute=15)
    monkeypatch.setattr(scheduler, "get_settings", lambda: settings)
    jobs = scheduler.create_scheduler().get_jobs()
    assert len(jobs) == 1
    job = jobs[0]
    shanghai = ZoneInfo("Asia/Shanghai")
    now = datetime(2026, 12, 11, 2, 16, tzinfo=shanghai)
    assert job.trigger.get_next_fire_time(None, now) == datetime(2026, 12, 12, 2, 15, tzinfo=shanghai)
    assert job.kwargs == {"scope": scope, "auto_ingest": False}
    assert job.max_instances == 1 and job.coalesce


def test_daily_job_records_detected_docs_and_isolates_sync_failures(monkeypatch, tmp_path):
    import asyncio
    import json

    import pytest

    from app import scheduler
    from app.models import DocumentChange, Scope
    from app.storage import state_store
    from app.wiki_config import WikiConfig

    scope = Scope(user_id="user001", kb_id="kb002")
    checked = []

    async def list_pending(authorized):
        assert authorized == scope
        return [DocumentChange(doc_id="doc004", doc_name="入职通知", reason="content_changed",
                               previous_status="completed")]

    async def lint(user_id, kb_id, *, enable_semantic):
        checked.append((user_id, kb_id, enable_semantic))

    async def unexpected_ingest(*args):
        pytest.fail("普通每日巡检不得触发自动 Ingest")

    monkeypatch.setattr(scheduler, "sync_documents", list_pending)
    monkeypatch.setattr(scheduler, "full_lint", lint)
    monkeypatch.setattr(scheduler, "ingest", unexpected_ingest)
    monkeypatch.setattr(scheduler, "get_wiki_config", WikiConfig)
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    asyncio.run(scheduler.run_daily_maintenance(scope, auto_ingest=False))
    report, = list(tmp_path.glob("*/sync/*.json"))
    payload = json.loads(report.read_text())
    assert payload["pending_doc_ids"] == ["doc004"]
    assert payload["changes"] == [{"doc_id": "doc004", "doc_name": "入职通知",
                                   "reason": "content_changed", "previous_status": "completed"}]
    assert payload["auto_ingest"] is False
    assert checked == [("user001", "kb002", False)]

    async def unavailable(authorized):
        raise OSError("A02 unavailable")

    monkeypatch.setattr(scheduler, "sync_documents", unavailable)
    with pytest.raises(RuntimeError, match="原文同步"):
        asyncio.run(scheduler.run_daily_maintenance(scope, auto_ingest=False))
    assert len(checked) == 2


def test_daily_job_continues_after_a_document_fails_to_recompile(monkeypatch, tmp_path):
    import asyncio
    import json

    import pytest

    from app import scheduler
    from app.models import DocumentChange, IngestResponse, Scope
    from app.storage import state_store
    from app.wiki_config import WikiConfig

    scope = Scope(user_id="user001", kb_id="kb002")
    called = []

    async def list_pending(authorized):
        assert authorized == scope
        return [DocumentChange(doc_id=doc_id, doc_name=doc_id, reason="uncompiled")
                for doc_id in ("doc004", "doc005")]

    async def compile_doc(user_id, kb_id, doc_id):
        assert (user_id, kb_id) == (scope.user_id, scope.kb_id)
        called.append(doc_id)
        if doc_id == "doc004":
            raise RuntimeError("模型返回失败")
        return IngestResponse(status="completed")

    async def lint(user_id, kb_id, *, enable_semantic):
        assert (user_id, kb_id, enable_semantic) == (scope.user_id, scope.kb_id, True)
        called.append("lint")

    monkeypatch.setattr(scheduler, "sync_documents", list_pending)
    monkeypatch.setattr(scheduler, "ingest", compile_doc)
    monkeypatch.setattr(scheduler, "full_lint", lint)
    monkeypatch.setattr(scheduler, "get_wiki_config", lambda: WikiConfig(daily_semantic_lint=True))
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    with pytest.raises(RuntimeError, match="原文同步"):
        asyncio.run(scheduler.run_daily_maintenance(scope, auto_ingest=True))

    assert called == ["doc004", "doc005", "lint"]
    report, = list(tmp_path.glob("*/sync/*.json"))
    payload = json.loads(report.read_text())
    assert payload["processed_doc_ids"] == ["doc005"]
    assert payload["failed_doc_ids"] == ["doc004"]


def test_subtopic_repair_preserves_section_and_does_not_create_alias(monkeypatch, tmp_path):
    import asyncio

    from app.lint import repair
    from app.lint.structural import check_subtopic_pages
    from app.models import LintMergeRequest, LintReport, Relation, Scope
    from app.storage import state_store
    from app.storage.wiki_store import merged_page_target
    from uuid import uuid4

    scope = Scope(user_id="u", kb_id="kb")
    source = SourceRef(kb_id="kb", doc_id="d", chunk_id="1")
    primary = WikiPage(**scope.model_dump(), page_id="quantum", title="量子计算", normalized_name="量子计算",
                       page_type="concept", summary="量子计算的基本机制", aliases=["Quantum computing"],
                       content="# 量子计算\n\n## 原理\n\n使用量子比特。")
    child = WikiPage(**scope.model_dump(), page_id="fusion", title="量子计算与AI融合", normalized_name="量子计算与ai融合",
                     page_type="concept", content="# 量子计算与AI融合\n\n## AI赋能量子计算\n\n利用AI进行纠错。",
                     sources=[source])
    issues = check_subtopic_pages([primary, child])
    issue, = issues
    assert issue.code == "subtopic" and issue.suggested_primary_page_id == primary.page_id
    assert issue.merge_proposal is not None
    report = LintReport(report_id=uuid4(), issues=issues)
    pages = {page.page_id: page for page in [primary, child]}

    async def read(scope, ids):
        return {pid: pages[pid] for pid in ids}

    async def all_pages(scope):
        return list(pages.values())

    async def sources(scope, refs):
        return dict.fromkeys(refs)

    async def write(scope, updates):
        pages.update({page.page_id: page for page in updates})

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(repair, "batch_read_pages", read)
    monkeypatch.setattr(repair, "list_pages", all_pages)
    monkeypatch.setattr(repair, "get_sources", sources)
    monkeypatch.setattr(repair, "upsert_existing_pages", write)

    async def check():
        await state_store.save_lint_report(scope, report)
        request = LintMergeRequest(userId="u", kbId="kb", reportId=report.report_id,
                                   proposalId=issue.merge_proposal.proposal_id)
        result = await repair.apply_page_merge(scope, request)
        assert result.status == "merged"
        assert "## 量子计算与AI融合\n\n### AI赋能量子计算" in pages["quantum"].content
        assert pages["quantum"].aliases == ["Quantum computing"]
        assert pages["quantum"].sources == [source]
        assert pages["quantum"].summary == primary.summary
        assert merged_page_target(pages["fusion"]) == "quantum"
        assert pages["fusion"].content == child.content

    asyncio.run(check())

    linked = child.model_copy(update={"relations": [
        Relation(from_page_id="fusion", to_page_id="quantum", relation_type="part_of", reason="已有关联", sources=[source])
    ]})
    assert check_subtopic_pages([primary, linked])[0].merge_proposal is None


def test_lint_html_history_scope_and_subtopic(monkeypatch, tmp_path):
    import asyncio
    from uuid import uuid4

    import httpx
    from app import main
    from app.models import LintIssue, LintReport, PageMergeProposal, Scope
    from app.storage import state_store

    scope = Scope(user_id="u", kb_id="kb")
    scoped = {"userId": "u", "kbId": "kb"}
    page = WikiPage(**scope.model_dump(), page_id="a", title="量子计算", normalized_name="量子计算",
                    page_type="concept", content="<script>bad()</script>")
    pages = {"a": page, "b": page.model_copy(update={"page_id": "b", "title": "量子计算与 AI 融合"})}
    proposal = PageMergeProposal(proposal_id=uuid4(), page_versions={"a": 1, "b": 1})
    report = LintReport(report_id=uuid4(), issues=[
        LintIssue(code="subtopic", message="章节", page_id="b", related_page_id="a",
                  merge_proposal=proposal, suggested_primary_page_id="a"),
        LintIssue(code="duplicate", message="仅提示", page_id="a", related_page_id="b"),
        *[LintIssue(code="orphan", message="孤立页面", page_id=f"orphan-{i}") for i in range(100)],
    ])
    ingest = LintReport(report_id=uuid4(), issues=[LintIssue(code="duplicate", message="仅编译报告")])

    async def config(scope):
        return {}

    async def read(current, ids):
        assert current == scope
        return {k: pages[k] for k in ids if k in pages}

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(main, "get_kb_config", config)
    monkeypatch.setattr(main, "batch_read_pages", read)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            assert "还没有报告" in (await client.get("/wiki/lint", params=scoped)).text
            await state_store.save_lint_report(scope, report)
            await state_store.save_lint_report(scope, ingest, from_ingest=True)
            html = (await client.get("/wiki/lint", params=scoped)).text
            assert "102 条警告" in html and "孤立页面 · 100" in html and "仅编译报告" not in html
            assert html.count("<form data-proposal") == 1 and '<select name="primary" disabled>' in html
            assert 'value="b"' not in html and "&lt;script&gt;bad()" in html
            selected = await client.get("/wiki/lint", params={**scoped, "reportId": str(ingest.report_id)})
            assert "仅编译报告" in selected.text and "<form data-proposal" not in selected.text
            other = await client.get("/wiki/lint", params={**scoped, "kbId": "other", "reportId": str(report.report_id)})
            assert other.status_code == 404
    asyncio.run(check())
