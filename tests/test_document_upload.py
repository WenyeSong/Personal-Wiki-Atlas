"""验证本地文件上传、解析切块和文档详情查询流程，包括切块长度与重叠范围。"""

import asyncio
from functools import partial
from io import BytesIO
from threading import Event

import httpx
from docx import Document as WordDocument

from app.documents import profile as document_profile
from app.clients import knowledge_client
from app.ingest import pipeline
from app.main import app as wiki_app
from app.models import Scope
from app.storage import state_store
from app.utils.performance import read_performance
from app.wiki_config import WikiConfig
from mock_service import uploads
from mock_service.document_parser import parse_document, split_section
from mock_service.main import app as mock_app


def test_split_prefers_paragraph_boundary_and_preserves_text():
    text = f"{'甲' * 800}\n\n{'乙' * 90}。{'丙' * 1300}"
    chunks = list(split_section(text))
    assert chunks[0] == f"{'甲' * 800}\n\n"
    assert max(map(len, chunks)) == 1024
    assert all(first[-80:] == second[:80] for first, second in zip(chunks, chunks[1:]))
    assert chunks[0] + "".join(chunk[80:] for chunk in chunks[1:]) == text


def test_split_at_chapter_boundary_and_preserve_the_previous_tail():
    word = WordDocument()
    word.add_heading("第一章", level=1)
    word.add_paragraph("甲" * 330)
    word.add_heading("第二章", level=1)
    word.add_paragraph("乙" * 180)
    content = BytesIO()
    word.save(content)
    scope = Scope(user_id="user001", kb_id="kb001")
    first, second = parse_document(scope, "doc", "材料.docx", content.getvalue())
    assert first.heading_path == ["第一章"] and second.heading_path == ["第二章"]
    assert first.content[-80:] == second.content[:80]
    assert len(first.content) < 1024 and len(second.content) < 1024


def test_html_uses_article_content_and_keeps_inline_text_in_the_same_paragraph():
    content = "<nav>菜单</nav><article><h1>标题</h1><p>段落中的<b>重点</b>内容。</p><p>第二段。</p></article>"
    scope = Scope(user_id="user001", kb_id="kb001")
    chunk, = parse_document(scope, "doc", "网页.html", content.encode())
    assert chunk.heading_path == ["标题"]
    assert chunk.content == "标题\n\n段落中的重点内容。\n\n第二段。"


def test_upload_above_ten_mib_reaches_mock_storage(monkeypatch):
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=wiki_app), base_url="http://wiki")
    upstream = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=mock_app))
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", upstream)
    monkeypatch.setattr("mock_service.routes.aggregator.process_upload", lambda path: None)

    async def check():
        content = b"x" * (10 * 1024 * 1024) + b"end"
        async with client:
            response = await client.post("/wiki/documents", params={"userId": "user001", "kbId": "kb001"},
                                         files={"file": ("large.txt", content)})
            assert response.status_code == 202
            assert response.json()["file_size_bytes"] == len(content)

    asyncio.run(check())


def test_upload_parses_into_ingest_and_reports_failures(monkeypatch, tmp_path):
    scope = Scope(user_id="user001", kb_id="kb001")
    params = {"userId": scope.user_id, "kbId": scope.kb_id}
    wiki_client = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=wiki_app), base_url="http://wiki")
    upstream = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=mock_app))
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", upstream)
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(enable_semantic_dedup=False))

    seen = set()

    async def extract(batch, config, **kwargs):
        seen.update(chunk.chunk_id for chunk in batch)
        return []

    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def entity_names(scope):
        return {}

    monkeypatch.setattr("app.main.page_entity_names", entity_names)

    async def summarize(prompt, sample, **kwargs):
        parsed = next(doc for doc in uploads.list_uploaded_documents(scope) if doc.doc_name in ("材料.md", "待恢复.txt") and doc.profile_status == "pending")
        assert parsed.status == "COMPLETED"
        assert any(row["operation"] == "parse" and row["doc_id"] == parsed.doc_id
                   for row in read_performance(scope))
        return {"summary": "测试摘要", "gist": "", "topics": [], "doc_type": "文档",
                "typical_question": "", "sections": []}

    monkeypatch.setattr(document_profile, "call_llm", summarize)

    async def check():
        async with wiki_client() as http:
            original = ("# 定义\n\n" + "描述。" * 460).encode()
            submitted = await http.post("/wiki/documents", params=params, files={
                "file": ("材料.md", original),
            })
            assert submitted.status_code == 202 and submitted.json()["status"] == "PENDING"
            assert submitted.json()["parse_progress"]["percent"] == 0
            assert submitted.json()["file_size_bytes"] == len(original)
            doc_id = submitted.json()["doc_id"]
            current = await http.get(f"/wiki/documents/{doc_id}", params=params)
            assert current.status_code == 200 and current.json()["status"] == "COMPLETED"
            assert current.json()["parse_progress"]["percent"] == 100
            document = await knowledge_client.get_document(scope, doc_id)
            assert document.profile_status == "completed"
            assert await document_profile.get_profile(document, cached_only=True) is not None
            assert current.json()["chunk_count"] == len(document.chunks) == 2
            assert document.chunks[0].content[-80:] == document.chunks[1].content[:80]
            assert document.chunks[0].heading_path == ["定义"]
            assert await knowledge_client.get_all_chunks(scope, doc_id) == document.chunks
            assert (await http.get(f"/wiki/documents/{doc_id}", params={**params, "userId": "other"})).status_code == 404

            ingested = await http.post("/wiki/ingest", json={**params, "docId": doc_id})
            assert ingested.status_code == 200 and ingested.json()["status"] == "completed"
            assert seen == {"1", "2"}
            measurements = [row for row in read_performance(scope) if row["doc_id"] == doc_id]
            assert {row["operation"] for row in measurements} == {"parse", "compile"}
            assert all(row["file_size_bytes"] == len(original) and row["document_page_count"] is None
                       for row in measurements)

            workspace = await http.get("/wiki/workspace", params=params)
            assert "测试摘要" in workspace.text and 'id="search-name" checked' in workspace.text
            assert 'id="search-summary" checked' in workspace.text and 'id="batch-reparse"' in workspace.text
            assert 'id="batch-recompile"' in workspace.text and 'class="document-select"' in workspace.text
            reparse = await http.post(f"/wiki/documents/{doc_id}/reparse", params=params)
            assert reparse.status_code == 202 and reparse.json()["doc_id"] == doc_id
            assert reparse.json()["status"] == "PENDING"
            parsed_again = await knowledge_client.get_document(scope, doc_id)
            assert parsed_again.parse_revision == 1
            assert [c.chunk_id for c in parsed_again.chunks] == ["1-r1", "2-r1"]
            assert [c.chunk_id for c in parsed_again.archived_chunks] == ["1", "2"]
            assert await knowledge_client.get_all_chunks(scope, doc_id) == parsed_again.chunks
            from app.query.citation import get_sources
            old_ref = document.chunks[0].source_ref
            assert (await get_sources(scope, [old_ref]))[old_ref].content == document.chunks[0].content
            old_chunk = await http.get(f"/wiki/documents/{doc_id}/chunks/1", params=params)
            assert old_chunk.status_code == 200
            progress = (await http.get("/wiki/workspace/progress", params=params)).json()[doc_id]
            assert progress["parse_status"] == "COMPLETED" and progress["compile_status"] == "stale"
            seen.clear()
            ingested = await http.post("/wiki/ingest", json={**params, "docId": doc_id, "force": True})
            assert ingested.status_code == 200 and ingested.json()["status"] == "completed"
            assert seen == {"1-r1", "2-r1"}
            progress = (await http.get("/wiki/workspace/progress", params=params)).json()[doc_id]
            assert progress["compile_status"] == "completed"
            assert (await http.post(f"/wiki/documents/{doc_id}/reparse",
                                    params={**params, "userId": "other"})).status_code == 404

            broken = await http.post("/wiki/documents", params=params, files={"file": ("空.txt", b" \n")})
            failed = await http.get(f"/wiki/documents/{broken.json()['doc_id']}", params=params)
            assert failed.json()["status"] == "FAILED" and failed.json()["processing_error"]
            assert failed.json()["parse_progress"]["stage"] == "failed"

        uploads.stage_upload(scope, "待恢复.txt", "恢复任务".encode())
        release = Event()
        resume = uploads.resume_pending_uploads

        def delayed_resume(paths):
            if not release.wait(timeout=5):
                raise AssertionError("恢复任务阻塞了服务启动")
            resume(paths)

        monkeypatch.setattr(uploads, "resume_pending_uploads", delayed_resume)
        async with mock_app.router.lifespan_context(mock_app):
            try:
                restored = next(doc for doc in await knowledge_client.list_documents(scope) if doc.doc_name == "待恢复.txt")
                assert restored.status == "PENDING"
            finally:
                release.set()
        restored = next(doc for doc in await knowledge_client.list_documents(scope) if doc.doc_name == "待恢复.txt")
        assert restored.status == "COMPLETED"

    asyncio.run(check())


def test_hybrid_pdf_skips_text_tables_and_uses_txt_parse_method(monkeypatch, tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
    from app.config import Settings
    from mock_service import mineru_parser
    from mock_service.hybrid_pdf import prepare_pdf

    writer = PdfWriter()
    for text in ("Table 1 Revenue summary", "Figure 2 Cash trend"):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    pdf_bytes = BytesIO()
    writer.write(pdf_bytes)
    content = pdf_bytes.getvalue()

    # 纯文字“Table 1”页不送 MinerU，仅“Figure 2”页送入 MinerU
    _, selected, _ = prepare_pdf(content)
    assert selected == [2]

    settings = Settings(_env_file=None, mock_parse_backend="hybrid")
    monkeypatch.setattr(uploads, "get_settings", lambda: settings)
    monkeypatch.setattr(mineru_parser, "get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)

    captured_methods = []

    def fake_parse(filename, data, *, page_numbers=None, cache_dir=None, source_digest=None, parse_method="auto"):
        captured_methods.append((page_numbers, parse_method))
        return mineru_parser._convert_result({"version": "3.3.1", "results": {"sample": {"content_list": [
            {"page_idx": 0, "type": "chart", "chart_caption": ["Figure 2 Cash trend"], "content": "2026 | 120"},
        ]}}}, page_numbers)

    monkeypatch.setattr(mineru_parser, "parse_with_mineru", fake_parse)
    path, _ = uploads.stage_upload(Scope(user_id="user001", kb_id="kb001"), "report.pdf", content)
    uploads.process_upload(path)
    assert captured_methods == [([2], "txt")]
