"""验证编译结果链接、Markdown 预览和下载的范围隔离。"""

import asyncio
import re
from urllib.parse import quote

import httpx

from app import main
from app.documents import profile as document_profile
from app.models import Chunk, Document, IngestResponse, IngestState, Relation, Scope, SourceRef, WikiPage
from mock_service import repository
from mock_service.main import app as mock_app


def test_document_profile_retries_invalid_fields_and_caches(monkeypatch, tmp_path):
    from app.documents import profile as document_profile
    from app.storage import state_store

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    document = Document(user_id="user001", kb_id="kb001", doc_id="doc005", doc_name="短文",
                        status="COMPLETED", chunks=[
                            Chunk(kb_id="kb001", doc_id="doc005", chunk_id="1", content="周一报道。"),
                        ])
    calls = []

    async def llm(system, sample, **kwargs):
        assert kwargs["unwrap_single_object"] is True
        calls.append(system)
        if len(calls) == 1:
            return {"text": "周一报道。"}
        return {"summary": "周一报道。", "gist": "报道安排", "topics": ["报道"], "doc_type": "通知",
                "typical_question": "何时报道？", "sections": []}

    monkeypatch.setattr(document_profile, "call_llm", llm)

    async def check():
        profile = await document_profile.get_profile(document)
        assert profile.summary == "周一报道。"
        assert await document_profile.get_profile(document, cached_only=True) == profile
        assert await document_profile.get_profile(document) == profile
        assert len(calls) == 2

    asyncio.run(check())


def test_wiki_sources_group_by_document_and_show_only_cited_chunks():
    from app.page_browser.browser import render_document_sources, render_page, render_page_list, render_source

    scope = Scope(user_id="user001", kb_id="kb001")
    refs = [SourceRef(kb_id=scope.kb_id, doc_id=doc_id, chunk_id=chunk_id)
            for doc_id, chunk_id in [("doc_a", "1"), ("doc_a", "2"), ("doc_b", "1")]]
    page = WikiPage(**scope.model_dump(), page_id="p", title="概念", normalized_name="概念",
                    page_type="concept", content="# 概念", sources=refs)
    titles = {ref: "甲.pdf" if ref.doc_id == "doc_a" else "乙.pdf" for ref in refs}
    preview = render_page(scope, page, source_titles=titles).body.decode()
    assert preview.count(">甲.pdf</a>") == 1 and preview.count(">乙.pdf</a>") == 1
    listing = render_page_list(scope, [page]).body.decode()
    assert 'value="original"' not in listing
    assert '<option value="related-desc" selected disabled>关联最多</option>' in listing
    assert "2 篇文档 · 3 个 Chunk" in listing
    assert 'data-sources="2"' in listing and '2 篇来源<span class="related-count"' in listing
    for field in ("sources", "related"):
        for direction in ("desc", "asc"):
            assert f'value="{field}-{direction}"' in listing
    document = Document(**scope.model_dump(), doc_id="doc_a", doc_name="甲.pdf", status="COMPLETED",
                        original_available=True, chunks=[
                            Chunk(**ref.model_dump(), content="引用内容 " + ref.chunk_id) for ref in refs[:2]
                        ] + [Chunk(kb_id=scope.kb_id, doc_id="doc_a", chunk_id="3", content="未引用内容")])
    details = render_document_sources(scope, page, document, profile_html="<h2>文档摘要</h2>").body.decode()
    assert "查看原文" in details and "下载原文件" in details and "文档摘要" in details
    assert "引用内容 1" in details and "引用内容 2" in details
    assert "未引用内容" not in details
    fragment = render_source(scope, document, document.chunks[0],
                             profile_html='<section id="document-profile">文档摘要</section>').body.decode()
    assert "查看原文" in fragment and "下载原文件" in fragment and "下载摘要" in fragment
    assert '/wiki/documents/doc_a/view?userId=user001&amp;kbId=kb001' in fragment
    assert '/wiki/documents/doc_a/download?userId=user001&amp;kbId=kb001' in fragment
    assert 'data-summary-download="甲.pdf"' in fragment


def test_workspace_reports_active_ingest_across_requests(monkeypatch, tmp_path, caplog):
    from app.ingest import pipeline
    from app.storage import state_store

    scope = Scope(user_id="user001", kb_id="kb001")
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")

    async def authorized(requested):
        return {}

    async def documents(requested):
        return [Document(**requested.model_dump(), doc_id="doc004", doc_name="测试文章", status="COMPLETED")]

    async def check():
        started = asyncio.Event()
        release = asyncio.Event()

        async def compile_(requested, doc_id):
            await state_store.save_ingest_state(IngestState(**requested.model_dump(), doc_id=doc_id,
                                                             content_hash="test", status="pending"))
            pipeline._set_compile_progress(requested, doc_id, "compile", "匹配并编译 Wiki", 55, completed=2, total=4)
            started.set()
            await release.wait()
            await state_store.save_ingest_state(IngestState(**requested.model_dump(), doc_id=doc_id,
                                                             content_hash="test", status="completed"))
            return IngestResponse(status="completed")

        monkeypatch.setattr(pipeline, "_tracked_ingest", compile_)
        monkeypatch.setattr(main, "get_kb_config", authorized)
        monkeypatch.setattr(main, "list_documents", documents)
        task = asyncio.create_task(pipeline.ingest(scope.user_id, scope.kb_id, "doc004"))
        try:
            await started.wait()
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
                params = {"userId": scope.user_id, "kbId": scope.kb_id}
                states = await client.get("/wiki/ingest/status", params=params)
                assert states.json() == {"doc004": "compiling"}
                other = await client.get("/wiki/ingest/status", params={**params, "kbId": "kb002"})
                assert other.json() == {}
                workspace = await client.get("/wiki/workspace", params=params)
                assert 'data-compile-status="compiling"' in workspace.text
                assert 'id="compile-progress"' in workspace.text and 'id="parse-progress"' in workspace.text
                assert 'value="55"' in workspace.text and "2/4" in workspace.text
                assert 'data-progress-kind="parse" data-state="completed" hidden' in workspace.text
                assert 'data-progress-kind="compile" data-state="compiling">' in workspace.text
                assert 'data-parse-status="COMPLETED">解析完成</span>' in workspace.text
                progress = (await client.get("/wiki/workspace/progress", params=params)).json()["doc004"]
                assert progress["compile_progress"]["percent"] == 55
                assert progress["compile_progress"]["completed"] == 2
                assert progress["parse_progress"]["percent"] == 100
                repeat = await pipeline.ingest(scope.user_id, scope.kb_id, "doc004")
                assert repeat.status == "in_progress"
                release.set()
                await task
                states = await client.get("/wiki/ingest/status", params=params)
                assert states.json() == {"doc004": "completed"}
                completed = (await client.get("/wiki/workspace/progress", params=params)).json()["doc004"]
                assert completed["compile_progress"]["percent"] == 100
                workspace = await client.get("/wiki/workspace", params=params)
                assert 'data-progress-kind="compile" data-state="completed" hidden' in workspace.text
                assert 'data-compile-status="completed">编译完成</span>' in workspace.text
                assert (await client.get("/wiki/ingest/status")).status_code == 400
                poll_logs = [record.message for record in caplog.records
                             if "path=/wiki/ingest/status" in record.message]
                assert len(poll_logs) == 1 and "status_code=400" in poll_logs[0]
                assert any("[ingest.started]" in record.message for record in caplog.records)
        finally:
            release.set()
            await task

    asyncio.run(check())


def test_status_poll_access_filter():
    import logging
    from app.utils.logger import StatusPollAccessFilter, is_status_poll_path

    filter_ = StatusPollAccessFilter()

    def access(path, status, method="GET"):
        return logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "%s %s HTTP/%s" %d',
                                 ("127.0.0.1", method, path, "1.1", status), None)

    assert not filter_.filter(access("/wiki/ingest/status?userId=u", 200))
    assert filter_.filter(access("/wiki/ingest/status", 500))
    assert not filter_.filter(access("/wiki/documents/doc004?userId=u&kbId=k", 200))
    assert filter_.filter(access("/wiki/documents/doc004", 500))
    assert filter_.filter(access("/wiki/documents/doc004/chunks/chunk1", 200))
    assert filter_.filter(access("/wiki/query", 200, "POST"))
    assert filter_.filter(access("/wiki/pages", 200))
    assert is_status_poll_path("/wiki/ingest/status?userId=u")
    assert is_status_poll_path("/wiki/documents/doc004?userId=u")
    assert not is_status_poll_path("/wiki/documents/doc004/chunks/chunk1")


def test_ingest_browser_and_download_share_the_scoped_page(monkeypatch, caplog, tmp_path):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    scope = Scope(user_id="user001", kb_id="kb001")
    markdown = "# 入职手册\n\n| 项目 | 内容 |\n| --- | --- |\n| 材料 | 简历 |\n\n<script>alert(1)</script>"
    markdown += "\n\n引用 [kb001/doc004/1]、[kb001:doc004:1]，失效引用 [kb001/doc004/999]。"
    page = WikiPage(**scope.model_dump(), page_id="page-1", title="入职手册", normalized_name="入职手册",
                    content=markdown, page_type="concept", sources=[SourceRef(kb_id="kb001", doc_id="doc004",
                    chunk_id="1")])
    relation = Relation(from_page_id=page.page_id, to_page_id="tool", relation_type="uses_tool",
                        reason="入职需要使用<办公工具>", sources=page.sources, weight=1)
    page = page.model_copy(update={"relations": [relation]})
    tool = WikiPage(**scope.model_dump(), page_id="tool", title="办公工具", normalized_name="办公工具",
                    content="工具说明", page_type="concept")

    def scan_relations(requested, fields):
        assert requested == scope and "content" not in fields
        return (item.model_dump(include=set(fields)) for item in (page, tool))

    async def ingest(user_id, kb_id, doc_id):
        assert (user_id, kb_id, doc_id) == (scope.user_id, scope.kb_id, "doc004")
        return IngestResponse(status="completed", page_ids=[page.page_id])

    async def get_kb_config(requested):
        if requested.kb_id == "missing":
            request = httpx.Request("POST", "http://mock/detail.json")
            httpx.Response(404, request=request).raise_for_status()
        return {}

    async def get_state(requested, doc_id):
        assert requested == scope and doc_id == "doc004"
        return IngestState(**scope.model_dump(), doc_id=doc_id, content_hash="test", status="completed",
                           page_ids=[page.page_id])

    async def list_pages(requested):
        return [page, tool] if requested == scope else []

    async def read_page(requested, page_id):
        return {page.page_id: page, tool.page_id: tool}.get(page_id) if requested == scope else None

    async def read_document(requested, doc_id):
        assert requested == scope and doc_id == "doc004"
        return Document(**scope.model_dump(), doc_id=doc_id, doc_name="入职文档.pdf", status="COMPLETED", chunks=[
            Chunk(**page.sources[0].model_dump(), content="入职手册 原始材料 <script>内容</script>", heading_path=["第一页"]),
        ])

    async def batch_read_pages(requested, page_ids):
        if not page_ids:
            return {}
        assert page_ids == [page.page_id]
        return {page.page_id: page} if requested == scope else {}

    async def list_documents(requested):
        return [await read_document(requested, "doc004")] if requested == scope else []

    generated = []
    release_profile = asyncio.Event()

    async def profile_llm(prompt, sample, **kwargs):
        generated.append(sample)
        await release_profile.wait()
        return {"summary": "入职手册说明原始材料。", "gist": "入职材料", "topics": ["入职"],
                "doc_type": "通知", "typical_question": "入职需要哪些材料？",
                "sections": [{"heading": "材料", "points": ["请准备简历。"]}]}

    monkeypatch.setattr("app.documents.profile.call_llm", profile_llm)
    monkeypatch.setattr("app.storage.state_store.STATE_DIR", tmp_path)
    monkeypatch.setattr(main, "ingest", ingest)
    monkeypatch.setattr(main, "get_kb_config", get_kb_config)
    monkeypatch.setattr(main, "get_ingest_state", get_state)
    monkeypatch.setattr(main, "list_pages", list_pages)
    monkeypatch.setattr("app.storage.wiki_store.list_pages", list_pages)
    monkeypatch.setattr(main, "list_documents", list_documents)
    monkeypatch.setattr(main, "resolve_page", read_page)
    monkeypatch.setattr(main, "get_document", read_document)
    monkeypatch.setattr("app.query.citation.get_document", read_document)
    monkeypatch.setattr(main, "batch_read_pages", batch_read_pages)
    monkeypatch.setattr("app.storage.wiki_store._iterate_pages", scan_relations)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            assert (await client.get("/wiki/pages")).status_code == 200
            response = await client.post("/wiki/ingest", json={"userId": "user001", "kbId": "kb001", "docId": "doc004"})
            assert response.status_code == 200
            result = response.json()
            assert result["page_ids"] == [page.page_id]
            listing = await asyncio.wait_for(client.get(result["browse_url"]), timeout=2)
            assert listing.status_code == 200
            assert "文档 入职文档.pdf 的编译结果" in listing.text and page.title in listing.text
            assert listing.text.index("文档摘要") < listing.text.index("相关 Wiki 页面")
            assert 'id="document-profile-pending"' in listing.text
            params = {"userId": scope.user_id, "kbId": scope.kb_id}
            profile_url = "/wiki/documents/doc004/profile"
            pending = await client.get(profile_url, params=params)
            assert pending.json()["status"] == "pending"
            task = document_profile._profile_tasks[(scope.user_id, scope.kb_id, "doc004")]
            release_profile.set()
            await task
            ready = await client.get(profile_url, params=params)
            assert ready.json()["status"] == "ready"
            assert "请准备简历。" in ready.json()["html"]
            listing = await client.get(result["browse_url"])
            assert 'page-1?userId=user001&amp;kbId=kb001">入职手册</a>说明' in listing.text
            with monkeypatch.context() as patch:
                async def failed_state(requested, doc_id):
                    state = await get_state(requested, doc_id)
                    return state.model_copy(update={"status": "failed", "page_ids": []})

                patch.setattr(main, "get_ingest_state", failed_state)
                recovered = await client.get(result["browse_url"])
                assert recovered.status_code == 200
                assert page.title in recovered.text and tool.title not in recovered.text
                assert "下载 Markdown" in recovered.text
            assert any("started_at=" in record.message and "method=GET" in record.message
                       and "params=(userId=user001, kbId=kb001, docId=doc004)" in record.message
                       for record in caplog.records)

            params = {"userId": scope.user_id, "kbId": scope.kb_id}
            listing = await client.get("/wiki/pages", params=params)
            assert listing.status_code == 200 and page.title in listing.text
            assert "版本 1 · 1 篇文档 · 1 个 Chunk" in listing.text
            assert 'id="ingest-form"' not in listing.text and 'id="query-form"' not in listing.text
            assert '/wiki/workspace?userId=user001&amp;kbId=kb001' in listing.text
            workspace = await client.get("/wiki/workspace", params=params)
            assert workspace.status_code == 200 and "编译文档" in workspace.text
            assert 'id="ingest-form"' in workspace.text and 'id="query-form"' not in workspace.text
            assert '/wiki/chat?userId=user001&amp;kbId=kb001' in workspace.text
            assert "知识库文档" in workspace.text and "入职文档.pdf" in workspace.text
            view = "/wiki/documents/doc004/view"
            assert view + "?userId=user001&amp;kbId=kb001" in workspace.text and "查看文档" in workspace.text
            text_view = await client.get(view, params=params)
            assert text_view.status_code == 200 and "原始材料 &lt;script&gt;" in text_view.text
            with monkeypatch.context() as patch:
                async def failed_pdf(requested, doc_id):
                    original = await read_document(requested, doc_id)
                    return original.model_copy(update={"status": "FAILED", "chunks": [], "original_available": True})

                async def pdf_bytes(requested, doc_id):
                    assert requested == scope and doc_id == "doc004"
                    return b"%PDF-1.7"

                patch.setattr(main, "get_document", failed_pdf)
                patch.setattr(main, "download_original", pdf_bytes)
                pdf = await client.get(view, params=params)
                assert pdf.content == b"%PDF-1.7" and pdf.headers["content-type"] == "application/pdf"
                assert pdf.headers["content-disposition"].startswith("inline;")
            assert 'data-delete="/wiki/documents/doc004?' in workspace.text
            chat = await client.get("/wiki/chat", params=params)
            assert chat.status_code == 200 and '<h1>知识库问答</h1>' in chat.text
            assert chat.text.index('id="chat-history"') < chat.text.index('id="query-form"')
            assert 'id="ingest-form"' not in chat.text
            assert '/wiki/pages?userId=user001&amp;kbId=kb001' in chat.text
            assert 'id="query-form"' not in (await client.get("/wiki/chat")).text
            assert (await client.get("/wiki/chat", params={**params, "kbId": "missing"})).status_code == 404

            url = f"/wiki/pages/{page.page_id}"
            preview = await client.get(url, params=params)
            assert preview.status_code == 200
            assert preview.text.count(">入职文档.pdf</a>") == 1
            assert preview.text.count(">[1]</a></sup>") == 2
            assert "[kb001/" not in preview.text and "[kb001:" not in preview.text
            assert "〔来源暂不可用〕" in preview.text
            assert "<table>" in preview.text and "1 篇文档 · 1 个 Chunk" in preview.text
            assert "&lt;script&gt;alert(1)&lt;/script&gt;" in preview.text
            assert "<script>alert(1)</script>" not in preview.text
            assert "页面关系" in preview.text and "使用工具" in preview.text
            assert '/wiki/pages/tool?userId=user001&amp;kbId=kb001' in preview.text
            assert "入职需要使用&lt;办公工具&gt;" in preview.text
            reverse = await client.get("/wiki/pages/tool", params=params)
            assert reverse.status_code == 200 and "使用工具" in reverse.text
            assert '/wiki/pages/page-1?userId=user001&amp;kbId=kb001' in reverse.text
            source_url = f"{url}/sources/doc004/1"
            grouped_url = f"{url}/sources/doc004"
            scoped_url = grouped_url + "?userId=user001&amp;kbId=kb001"
            assert f'href="{scoped_url}">入职文档.pdf</a>' in preview.text
            assert f'href="{scoped_url}#cited-chunks">查看原文片段' in preview.text
            assert f'href="{source_url}?' in preview.text
            grouped = await client.get(grouped_url, params=params)
            assert grouped.status_code == 200 and "文档摘要" in grouped.text
            assert 'id="cited-chunks"' in grouped.text
            highlight = '<mark class="wiki-highlight">入职手册</mark>'
            assert highlight in grouped.text
            assert "查看原文" in grouped.text and "当前 Wiki 引用的原文片段" in grouped.text
            assert "原始材料 &lt;script&gt;内容&lt;/script&gt;" in grouped.text
            assert (await client.get(f"{url}/sources/unknown", params=params)).status_code == 404
            assert (await client.get(grouped_url, params={**params, "kbId": "another"})).status_code == 404
            source = await client.get(source_url, params=params)
            assert highlight in source.text
            assert source.status_code == 200 and "第一页" in source.text
            assert any("查看 Wiki 的原文引用" in record.message for record in caplog.records)
            assert "原始材料 &lt;script&gt;内容&lt;/script&gt;" in source.text
            assert (await client.get(f"{url}/sources/doc004/2", params=params)).status_code == 404
            assert (await client.get(source_url, params={**params, "kbId": "another"})).status_code == 404
            direct_source = await client.get("/wiki/documents/doc004/chunks/1", params=params)
            assert "请准备简历。" in direct_source.text and "请准备简历。" in source.text
            assert generated == ["入职手册 原始材料 <script>内容</script>"]
            assert highlight not in direct_source.text
            assert direct_source.status_code == 200 and "入职文档.pdf" in direct_source.text
            assert '/wiki/chat?userId=user001&amp;kbId=kb001' in direct_source.text
            assert "原始材料 &lt;script&gt;内容&lt;/script&gt;" in direct_source.text
            assert (await client.get("/wiki/documents/doc004/chunks/2", params=params)).status_code == 404
            assert (await client.get("/wiki/documents/doc004/chunks/1")).status_code == 400

            download = await client.get(f"{url}/download", params=params)
            assert download.status_code == 200 and download.text == markdown
            assert download.headers["content-type"].startswith("text/markdown")
            assert f"filename*=UTF-8''{quote(page.title + '.md')}" in download.headers["content-disposition"]
            assert (await client.get(f"{url}/download", params={**params, "kbId": "another"})).status_code == 404
            assert (await client.get(url, params={**params, "kbId": "missing"})).status_code == 404
            assert (await client.get(url)).status_code == 400

    asyncio.run(check())


def test_scoped_deletion_preserves_wiki_evidence_and_an_empty_mock_kb(monkeypatch):
    scope = Scope(user_id="user001", kb_id="kb001")
    other_scope = Scope(user_id="user002", kb_id="kb001")
    original = Document(**scope.model_dump(), doc_id="doc1", doc_name="原文.txt", status="COMPLETED", chunks=[
        Chunk(kb_id=scope.kb_id, doc_id="doc1", chunk_id="1", content="实习着装要求"),
    ])
    other = original.model_copy(update={"user_id": other_scope.user_id, "doc_id": "doc2", "chunks": []})
    monkeypatch.setattr(repository, "load_documents", lambda: [original, other])
    page = WikiPage(**scope.model_dump(), page_id="page1", title="实习手册", normalized_name="实习手册",
                    page_type="concept", content="Wiki 正文", sources=[original.chunks[0].source_ref])
    saved_pages = [page]

    async def list_pages(requested):
        return [item for item in saved_pages if (item.user_id, item.kb_id) == (requested.user_id, requested.kb_id)]

    async def read_page(requested, page_id):
        return next((item for item in await list_pages(requested) if item.page_id == page_id), None)

    async def delete_page(requested, page_id):
        saved_pages.remove(await read_page(requested, page_id))

    monkeypatch.setattr(main, "list_pages", list_pages)
    monkeypatch.setattr(main, "read_page", read_page)
    monkeypatch.setattr(main, "delete_page", delete_page)
    monkeypatch.setattr("app.storage.wiki_store.list_pages", list_pages)

    async def check():
        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://mock") as mock_client,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as wiki,
        ):
            # Wiki 客户端请求真实的 Mock 路由，同时保持网络和 Milvus 数据隔离。
            async def mock_request(base_url, path, requested, **params):
                result = await mock_client.post(path, json={"userId": requested.user_id, "kbId": requested.kb_id,
                                                           **params})
                result.raise_for_status()
                return result.json()["data"]

            monkeypatch.setattr("app.clients.knowledge_client._mock_request", mock_request)
            params = {"userId": scope.user_id, "kbId": scope.kb_id}
            foreign = {**params, "userId": other_scope.user_id}
            document_url = "/wiki/documents/doc1"
            page_url = "/wiki/pages/page1"
            assert (await wiki.delete(document_url, params=foreign)).status_code == 404
            assert (await wiki.get(f"{document_url}/chunks/1", params=foreign)).status_code == 404
            assert (await wiki.delete(page_url, params=foreign)).status_code == 404
            blocked = await wiki.delete(document_url, params=params)
            assert blocked.status_code == 409 and page.title in blocked.json()["detail"]
            assert (await wiki.delete(page_url, params=params)).status_code == 204
            assert (await wiki.delete(page_url, params=params)).status_code == 404
            assert (await wiki.delete(document_url, params=params)).status_code == 204
            assert (await wiki.get(document_url, params=params)).status_code == 404
            listing = await wiki.get("/wiki/workspace", params=params)
            assert listing.status_code == 200 and "知识库里还没有文档" in listing.text
            recall = await mock_client.post("/api/knowledgecorpus/retrieval/recall.json",
                                            json={"userId": scope.user_id, "kbIds": [scope.kb_id], "query": "实习着装"})
            assert recall.status_code == 200 and recall.json()["data"] == {"chunks": [], "total": 0, "docs": []}
            assert repository.load_documents()[0] == original

    asyncio.run(check())


def test_workspace_count_and_sort_order():
    from datetime import UTC, datetime

    from app.page_browser.browser import render_workspace

    scope = Scope(user_id="user001", kb_id="kb001")
    documents = [
        Document(**scope.model_dump(), doc_id="old", doc_name="A.pdf", status="COMPLETED",
                 uploaded_at=datetime(2026, 1, 1, tzinfo=UTC)),
        Document(**scope.model_dump(), doc_id="new", doc_name="Z.pdf", status="PENDING",
                 uploaded_at=datetime(2026, 2, 1, tzinfo=UTC)),
        Document(**scope.model_dump(), doc_id="legacy", doc_name="B.pdf", status="COMPLETED"),
    ]
    latest = render_workspace(scope, documents).body.decode()
    assert 'id="document-count" aria-live="polite">（3 篇）' in latest
    assert 'value="latest" selected' in latest

    assert latest.index('data-doc-id="new"') < latest.index('data-doc-id="old"') < latest.index('data-doc-id="legacy"')
    by_name = render_workspace(scope, documents, sort="name").body.decode()
    assert 'value="name" selected' in by_name
    assert by_name.index('data-doc-id="old"') < by_name.index('data-doc-id="legacy"') < by_name.index('data-doc-id="new"')
    empty = render_workspace(scope, []).body.decode()
    assert 'id="document-count" aria-live="polite">（0 篇）' in empty


def test_profile_stitches_quote_split_points_and_preserves_entity_links():
    from app.documents.profile import DocumentProfile
    from app.page_browser.browser import render_profile

    scope = Scope(user_id="user001", kb_id="kb001")
    profile = DocumentProfile.model_validate({
        "summary": "量子计算进展。",
        "gist": "硬件突破",
        "topics": ["量子计算"],
        "doc_type": "研报",
        "typical_question": "有哪些硬件进展？",
        "sections": [{
            "heading": "多元技术路线硬件进展",
            "points": [
                "超导路线：IBM发布120比特", "夜鹰", "芯片；本源量子推出180物理比特", "本源悟空-180",
                "；浙江大学研制32比特", "昆仑", "处理器，双比特门保真度99.22%。",
                "光量子路线：中国科大研制", "九章四号", "，实现1024量子压缩态输入。",
            ],
        }],
    })
    assert profile.sections[0].points == [
        "超导路线：IBM发布120比特「夜鹰」芯片；本源量子推出180物理比特「本源悟空-180」；浙江大学研制32比特「昆仑」处理器，双比特门保真度99.22%。",
        "光量子路线：中国科大研制「九章四号」，实现1024量子压缩态输入。",
    ]
    html = render_profile(scope, profile, {"本源悟空-180": "p-wukong", "九章四号": "p-jiuzhang"})
    assert "「<a href=" in html and "本源悟空-180</a>」" in html


def test_profile_insight_cards_link_to_sections_and_keep_export_content():
    from bs4 import BeautifulSoup
    from app.documents.profile import DocumentProfile
    from app.page_browser.browser import render_profile

    scope = Scope(user_id="user001", kb_id="kb001")
    profile = DocumentProfile(
        summary="技术路线与研究结论。", gist="核心技术发展", topics=["量子计算"],
        doc_type="研报", typical_question="有哪些技术路线？",
        sections=[
            {"heading": "量子计算发展", "points": ["量子计算技术进展。"]},
            {"heading": "风险与限制 <待验证>", "points": ["仍存在研究限制。"]},
        ],
    )
    soup = BeautifulSoup(render_profile(scope, profile, {"量子计算": "quantum"}), "html.parser")
    cards = soup.select(".profile-insight-card")
    assert [card.get_text() for card in cards] == ["量子计算发展", "风险与限制 <待验证>"]
    assert soup.select_one(".profile-gist").get_text() == "核心技术发展"
    for card in cards:
        section = soup.select_one(card["href"])
        assert section.select_one("h4").get_text() == card.get_text()
        assert section.select_one("li")
    assert soup.select_one(".profile-section h4 a")["href"].endswith("userId=user001&kbId=kb001")
    assert soup.select_one("待验证") is None
    export_blocks = soup.select("[data-profile-export]")
    assert all(not block.select(".profile-insight-card") for block in export_blocks)
    assert sum(block.get_text().count("仍存在研究限制。") for block in export_blocks) == 1

    short = BeautifulSoup(render_profile(scope, profile.model_copy(update={"sections": [], "gist": ""}), {}), "html.parser")
    assert short.select_one(".profile-insights") is None
    assert short.select_one(".profile-summary").get_text() == profile.summary


def test_source_highlights_literal_title_without_changing_text():
    from bs4 import BeautifulSoup
    from app.utils.source_layout import render_readable_source

    title = "C++ & <script>"
    original = f"{title} 和 {title}。\n• {title}。"
    soup = BeautifulSoup(render_readable_source(original, highlight=title), "html.parser")
    assert [mark.text for mark in soup.select(".source-reading mark")] == [title] * 3
    assert soup.select_one(".source-raw pre").text == original
    assert not soup.select("script")


def test_readable_source_layout_keeps_raw_evidence_and_escapes_html():
    from bs4 import BeautifulSoup
    from app.utils.source_layout import render_readable_source

    original = ("能力到场景变现，产业趋势加速兑现。\n"
                "\uf06e 聚焦四类核心应用。\n"
                "超级入口：大模型量收共振。\n"
                "AI Infra：Databricks 年化营收超 48 亿美元（+55%）。\n"
                "项目\t金额\n货币资金\t637\n\n"
                "<script>alert(1)</script>")
    soup = BeautifulSoup(render_readable_source(original), "html.parser")
    assert soup.select_one(".source-list li").text == "聚焦四类核心应用。"
    assert [item.text for item in soup.select(".source-keyed strong")] == ["超级入口：", "AI Infra："]
    assert [cell.text for cell in soup.select(".source-table td")] == ["项目", "金额", "货币资金", "637"]
    assert soup.select_one(".source-raw pre").text == original
    assert soup.select_one("script") is None


def test_card_and_detail_show_specific_subtype():
    from app.page_browser.browser import render_page_list, render_page
    from app.page_browser.types import infer_page_subtype

    scope = Scope(user_id="user001", kb_id="kb001")
    index = WikiPage(**scope.model_dump(), page_id="index", title="液冷服务器指数（A股）",
                     normalized_name="液冷服务器指数", page_type="entity", content="# 液冷服务器指数")
    metric = index.model_copy(update={"page_id": "metric", "title": "营收增长率", "page_type": "concept"})
    fund = index.model_copy(update={"page_id": "fund", "title": "科创创业人工智能ETF联接", "page_type": "entity"})
    assert [infer_page_subtype(page) for page in [index, metric, fund]] == ["指数", "指标", "基金"]
    rendered = render_page_list(scope, [index, metric, fund]).body.decode()
    assert '<span class="wiki-type">entity</span> <span class="wiki-subtype">指数</span>' in rendered
    assert '<span class="wiki-type">concept</span> <span class="wiki-subtype">指标</span>' in rendered
    detail = render_page(scope, index).body.decode()
    assert '<span class="wiki-subtype">指数</span>' in detail


def test_published_subtype_metadata_is_reused_without_schema_change():
    import asyncio

    from app.page_browser.types import cached_page_subtypes, remember_published_subtypes

    scope = Scope(user_id="user001", kb_id="kb001")
    page = WikiPage(**scope.model_dump(), page_id="custom-product", title="XYZ", normalized_name="xyz",
                    page_type="entity", summary="专用设计", content="详细资料")
    asyncio.run(remember_published_subtypes(scope, [page], {page.page_id: "产品"}))
    assert cached_page_subtypes(scope, [page])[page.page_id] == "产品"
    asyncio.run(remember_published_subtypes(scope, [page], {page.page_id: "技术"}))
    assert cached_page_subtypes(scope, [page])[page.page_id] == "产品"


def test_concept_subtypes_cover_phenomena_applications_and_content_forms():
    import asyncio

    from app.page_browser.types import cached_page_subtypes, classify_page_subtypes, remember_published_subtypes

    scope = Scope(user_id="user001", kb_id="kb001")
    examples = {"CPU涨价潮": "现象", "AI应用": "应用领域", "AI漫剧": "内容形态",
                "AI影视内容创作": "应用场景", "行业长期发展趋势": "趋势", "营收增长率": "指标",
                "量子计算": "技术"}
    pages = [WikiPage(**scope.model_dump(), page_id=str(index), title=title,
                      normalized_name=title, page_type="concept", content=title)
             for index, title in enumerate(examples)]
    expected = {page.page_id: examples[page.title] for page in pages}

    async def unexpected_model(*args, **kwargs):
        raise AssertionError("明确的类型可以直接判断")

    assert cached_page_subtypes(scope, pages) == expected
    assert asyncio.run(classify_page_subtypes(scope, pages, model="test", enabled=True,
                                             call_model=unexpected_model)) == expected
    unusual = pages[0].model_copy(update={"page_id": "custom", "title": "供应波动"})
    asyncio.run(remember_published_subtypes(scope, [unusual], {unusual.page_id: "现象"}))
    assert cached_page_subtypes(scope, [unusual]) == {unusual.page_id: "现象"}


def test_upstream_document_summary_is_reused(monkeypatch, tmp_path):
    from app.config import Settings
    from app.storage import state_store

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(document_profile, "get_settings", lambda: Settings(_env_file=None, mock_mode=False))
    document = Document(user_id="user001", kb_id="kb001", doc_id="doc005", doc_name="研报",
                        status="COMPLETED", chunks=[
                            Chunk(kb_id="kb001", doc_id="doc005", chunk_id="1", content="原文。"),
                        ])
    calls = []

    async def upstream(scope, doc_id):
        calls.append(doc_id)
        return "上游接口摘要"

    async def llm(*args, **kwargs):
        raise AssertionError("已有上游摘要无需生成")

    monkeypatch.setattr(document_profile, "get_document_summary", upstream)
    monkeypatch.setattr(document_profile, "call_llm", llm)

    async def check():
        existing = document.model_copy(update={"doc_summary": "文档详情摘要"})
        assert (await document_profile.get_profile(existing, cached_only=True)).summary == "文档详情摘要"
        assert (await document_profile.get_profile(document)).summary == "上游接口摘要"
        assert (await document_profile.get_profile(document, cached_only=True)).summary == "上游接口摘要"
        assert calls == [document.doc_id]

    asyncio.run(check())


def test_wiki_numbered_passages():
    from app.models import Fact
    from app.page_browser.browser import render_page

    scope = Scope(user_id="user001", kb_id="kb001")
    a, b, c = refs = [SourceRef(kb_id="kb001", doc_id=doc, chunk_id=chunk)
                      for doc, chunk in [("a", "1"), ("b", "1"), ("a", "2")]]
    statement = "语音助手支持跨应用操作"
    page = WikiPage(**scope.model_dump(), page_id="p", title="概念", normalized_name="概念",
                    page_type="concept", sources=refs, facts=[Fact(statement=statement, sources=[b])],
                    content=f"## {statement}\n\n- **语音助手**支持跨应用操作。\n- 上海子公司负责供应链运营。\n\n"
                            f"{statement}。[kb001/a/2]\n\n没有依据的内容。\n\n`{statement}`")
    html = render_page(scope, page, source_titles={a: "甲", b: '乙"<', c: "甲"},
                       source_previews={a: "公司在中国设立的上海子公司负责供应链运营。"}).body.decode()
    article = html.split('<article aria-label="概念">')[1].split("</article>")[0]
    assert article.count('class="wiki-citation"') == 3
    assert article.count('>[1]</a></sup>') == 2 and article.count('>[2]</a></sup>') == 1
    assert 'title="自动匹配 · 乙&quot;&lt;"' in article
    assert '/sources/a/2?' in article and '/sources/a/1?' in article
    assert '<span class="source-number">[1]</span>' in html
    assert '<span class="source-number">[2]</span>' in html


def test_passage_sources_skip_ambiguous_matches():
    from app.page_browser.citations import PassageSources

    a, b = [SourceRef(kb_id="kb001", doc_id=doc, chunk_id="1") for doc in ("a", "b")]
    shared = "2026 年 12 月 14 日，OpenAI 发布语音助手。"
    page = WikiPage(user_id="user001", kb_id="kb001", page_id="p", title="概念", normalized_name="概念",
                    page_type="concept", sources=[a, b], content=shared)
    sources = PassageSources(page, {a: "甲", b: "乙"}, {a: shared, b: shared + "支持跨应用操作。"})
    assert sources.match(shared) == []
    assert sources.match("2026 年 12 月 14 日，OpenAI 完成融资。") == []
    assert sources.match("支持跨应用操作。") == [b]


def test_workspace_prioritizes_reports_and_preserves_explicit_sort():
    from datetime import UTC, datetime

    from app.page_browser.browser import render_workspace

    scope = Scope(user_id="user001", kb_id="kb001")
    names = ["脑机接口-中银证券37页.pdf", "具身智能-中国信通院67页.pdf", "笔记.md", "游戏行业-中原证券31页.pdf"]
    documents = [
        Document(**scope.model_dump(), doc_id=str(day), doc_name=name, status="COMPLETED",
                 uploaded_at=datetime(2026, 1, day, tzinfo=UTC))
        for day, name in enumerate(names, 1)
    ]
    default = render_workspace(scope, documents).body.decode()
    assert 'value="reports" selected' in default
    assert re.findall(r'data-doc-name="([^"]+)"', default) == names
    latest = render_workspace(scope, documents, sort="latest").body.decode()
    assert re.findall(r'data-doc-name="([^"]+)"', latest) == names[::-1]
