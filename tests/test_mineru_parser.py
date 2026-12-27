"""验证 MinerU 3.x HTTP 契约和本地上传分流。"""

import base64
import json
from functools import partial
from io import BytesIO

import httpx
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.config import Settings
from app.models import Document, Scope
from app.utils.performance import read_performance
from mock_service import mineru_parser, pdf_charts, uploads
from mock_service.hybrid_pdf import prepare_pdf


def test_hybrid_pdf_upload_preserves_original_page_numbers(monkeypatch, tmp_path):
    writer = PdfWriter()
    for text in ("Ordinary text", "", "Another ordinary page", "Figure 22 Cash flow"):
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): font})})
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 12 Tf 20 200 Td ({text}) Tj ET".encode())
        page[NameObject("/Contents")] = writer._add_object(stream)
    output = BytesIO()
    writer.write(output)
    content = output.getvalue()
    _, selected, _ = prepare_pdf(content)
    assert selected == [2, 4]
    settings = Settings(_env_file=None, mock_parse_backend="hybrid")
    monkeypatch.setattr(uploads, "get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)

    def parse(filename, data, *, page_numbers, cache_dir, source_digest):
        assert data.startswith(b"%PDF")
        assert page_numbers == [2, 4]
        return mineru_parser._convert_result({"version": "3.3.1", "results": {"sample": {"content_list": [
            {"page_idx": 0, "type": "text", "text": "Scanned text"},
            {"page_idx": 1, "type": "chart", "chart_caption": ["图表 22 现金"], "content": "100"},
        ]}}}, page_numbers)

    monkeypatch.setattr(mineru_parser, "parse_with_mineru", parse)
    path, _ = uploads.stage_upload(Scope(user_id="user001", kb_id="kb001"), "sample.pdf", content)
    uploads.process_upload(path)
    document = Document.model_validate_json(path.read_bytes())
    assert document.status == "COMPLETED"
    assert document.page_count == 4 and document.file_size_bytes == len(content)
    metrics = read_performance(Scope(user_id="user001", kb_id="kb001"))[0]
    assert metrics["document_page_count"] == 4 and metrics["file_size_bytes"] == len(content)
    assert metrics["stages"]["document.pdfium_queue"]["calls"] == 1
    assert [chunk.heading_path[0] for chunk in document.chunks] == ["第 1 页", "第 2 页", "第 3 页", "第 4 页", "第 4 页"]
    assert document.chunks[-1].chunk_id == "chart-p4-n22"


def test_mineru_upload_preserves_headings_tables_charts_and_original_image(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, mock_parse_backend="mineru", mineru_effort="high")
    for module in (mineru_parser, pdf_charts, uploads):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)
    scope = Scope(user_id="user001", kb_id="kb001")
    image = BytesIO()
    Image.new("RGB", (3, 4), "white").save(image, format="JPEG")
    jpeg_uri = "data:image/jpeg;base64," + base64.b64encode(image.getvalue()).decode()
    blocks = [
        {"type": "text", "text": "资产结构", "text_level": 2, "page_idx": 9},
        {"type": "text", "text": "原文内容。", "page_idx": 9},
        {"type": "equation", "text": r"x^2", "page_idx": 9},
        {"type": "table", "table_caption": ["财务摘要"], "page_idx": 9,
         "table_body": "<table><tr><th>项目</th><th>金额</th></tr><tr><td>货币资金</td><td>637</td></tr></table>"},
        {"type": "chart", "chart_caption": ["图表 22 现金及同比"], "page_idx": 9,
         "img_path": "images/chart.jpg", "content": "| 年份 | 现金 |\n| --- | --- |\n| 2025 | 100 |"},
        {"type": "chart", "chart_caption": ["现金走势"], "page_idx": 9, "img_path": "images/missing.jpg"},
    ]

    requests = []

    def respond(request):
        requests.append(request)
        active = Document.model_validate_json(path.read_bytes())
        assert active.status == "PENDING"
        assert active.parse_progress.stage == "mineru" and active.parse_progress.percent == 25
        assert request.url == "http://127.0.0.1:8002/file_parse"
        assert b'name="files"; filename="sample.pdf"' in request.content
        assert b'name="effort"\r\n\r\nhigh' in request.content
        assert b'name="image_analysis"\r\n\r\ntrue' in request.content
        assert b'name="return_content_list"\r\n\r\ntrue' in request.content
        assert b'name="return_images"\r\n\r\ntrue' in request.content
        return httpx.Response(200, json={"version": "3.3.1", "results": {"sample": {
            "content_list": json.dumps(blocks), "images": {"chart.jpg": jpeg_uri},
        }}})

    monkeypatch.setattr(mineru_parser.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(respond)))
    path, pending = uploads.stage_upload(scope, "sample.pdf", b"mock PDF")
    uploads.process_upload(path)
    doc = Document.model_validate_json(path.read_bytes())
    assert doc.status == "COMPLETED"
    assert doc.parse_progress.percent == 100
    prose, table, chart, unnumbered = doc.chunks
    assert prose.heading_path == ["第 10 页", "资产结构"]
    assert "财务摘要" not in prose.content and r"x^2" in prose.content
    assert table.content == "财务摘要\n项目\t金额\n货币资金\t637"
    assert chart.chunk_id == "chart-p10-n22" and chart.chart.page_number == 10
    assert chart.chart.table_rows == [["年份", "现金"], ["2025", "100"]] and "2025 | 100" in chart.content
    preview = uploads.chart_preview_path(scope, pending.doc_id, chart.chunk_id)
    assert preview.read_bytes().startswith(b"\x89PNG")
    assert uploads.chart_preview_path(scope.model_copy(update={"user_id": "other"}), pending.doc_id,
                                      chart.chunk_id) is None
    assert unnumbered.chunk_id == "chart-p10-b2" and unnumbered.chart.figure_number is None
    # 重复上传复用缓存，但仍生成新文档 ID 和独立的预览文件。
    duplicate_path, duplicate = uploads.stage_upload(scope, "renamed.pdf", b"mock PDF")
    uploads.process_upload(duplicate_path)
    duplicate_doc = Document.model_validate_json(duplicate_path.read_bytes())
    assert duplicate_doc.status == "COMPLETED"
    assert duplicate_doc.chunks[-2].doc_id == duplicate.doc_id
    assert uploads.chart_preview_path(scope, duplicate.doc_id, chart.chunk_id).read_bytes() == preview.read_bytes()
    assert not unnumbered.chart.has_preview and uploads.chart_preview_path(scope, pending.doc_id,
                                                                           unnumbered.chunk_id) is None
    assert len(requests) == 1
    retried = uploads.retry_uploaded_document(scope, pending.doc_id)
    assert retried is not None and retried[1].status == "PENDING"
    import pytest
    from mock_service.document_parser import DocumentParseError
    with pytest.raises(DocumentParseError, match="正在解析"):
        uploads.retry_uploaded_document(scope, pending.doc_id)
    uploads.process_upload(path)
    reparsed = Document.model_validate_json(path.read_bytes())
    assert reparsed.status == "COMPLETED" and reparsed.parse_revision == 1
    assert len(requests) == 2  # explicit reparse bypasses cache
    assert [c.chunk_id for c in reparsed.archived_chunks] == [c.chunk_id for c in doc.chunks]
    assert reparsed.chunks[-2].chunk_id == "chart-p10-n22-r1"
    assert uploads.chart_preview_path(scope, pending.doc_id, chart.chunk_id).is_file()
    assert uploads.chart_preview_path(scope, pending.doc_id, reparsed.chunks[-2].chunk_id).is_file()


def test_mineru_service_failure_is_visible_in_document_status(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, mock_parse_backend="mineru")
    for module in (mineru_parser, uploads):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)
    transport = httpx.MockTransport(lambda request: httpx.Response(503))
    monkeypatch.setattr(mineru_parser.httpx, "Client", partial(httpx.Client, transport=transport))
    path, _ = uploads.stage_upload(Scope(user_id="user001", kb_id="kb001"), "report.xlsx", b"mock XLSX")
    uploads.process_upload(path)

    result = Document.model_validate_json(path.read_bytes())
    assert result.status == "FAILED" and result.chunks == []
    assert result.processing_error == "MinerU 解析服务返回 HTTP 503，请查看服务日志"


def test_mineru_cache_respects_scope_and_configuration(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, mineru_formula_enable=False)
    monkeypatch.setattr(mineru_parser, "get_settings", lambda: settings)
    requests = []

    def respond(request):
        requests.append(request.content)
        return httpx.Response(200, json={"version": "3.3.1", "results": {"sample": {
            "content_list": [{"type": "text", "text": "Cached text", "page_idx": 0}],
        }}})

    monkeypatch.setattr(mineru_parser.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(respond)))
    for directory in ("scope-a", "scope-a", "scope-b"):
        mineru_parser.parse_with_mineru("sample.pdf", b"PDF", cache_dir=tmp_path / directory)
    assert len(requests) == 2
    assert b'name="formula_enable"\r\n\r\nfalse' in requests[0]
    assert b'name="image_analysis"\r\n\r\nfalse' in requests[0]
    settings.mineru_formula_enable = True
    mineru_parser.parse_with_mineru("sample.pdf", b"PDF", cache_dir=tmp_path / "scope-a")
    assert len(requests) == 3
    assert b'name="formula_enable"\r\n\r\ntrue' in requests[-1]


def test_medium_mode_retains_chart_preview_and_ocr_text(monkeypatch, tmp_path):
    from mock_service import ocr

    settings = Settings(_env_file=None, mock_parse_backend="mineru", mineru_effort="medium",
                        mock_ocr_backend="macos_vision")
    for module in (mineru_parser, pdf_charts, uploads):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)
    image = BytesIO()
    Image.new("RGB", (3, 4), "white").save(image, format="PNG")
    crop = pdf_charts.ChartCrop(1, 2, "现金走势", "图表2 现金走势", image.getvalue(),
                                text_source="mineru")
    monkeypatch.setattr(mineru_parser, "parse_with_mineru",
                        lambda *args, **kwargs: ([], [crop]))
    monkeypatch.setattr(ocr, "recognize_text", lambda *args, **kwargs: "2026 100 2025 80")
    scope = Scope(user_id="user001", kb_id="kb001")
    path, doc = uploads.stage_upload(scope, "sample.pdf", b"PDF")
    uploads.process_upload(path)
    result = Document.model_validate_json(path.read_bytes())
    assert result.status == "COMPLETED"
    assert "2026 100 2025 80" in result.chunks[0].content
    assert result.chunks[0].chart.has_preview
    assert uploads.chart_preview_path(scope, doc.doc_id, "chart-p1-n2").is_file()


def test_long_table_boundaries_and_neighbors(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock
    from app.query import retriever
    from mock_service.document_parser import chunks_from_sections

    scope = Scope(user_id="u", kb_id="kb")
    rows = [f"公司{i:03d}\t{10000+i}\t{20000+i}" for i in range(160)]
    body = ('<table><tr><td rowspan="2">公司</td><td colspan="2">利润</td></tr>'
            '<tr><td>2026E</td><td>2027E</td></tr>' +
            ''.join('<tr><td>' + row.replace('\t', '</td><td>') + '</td></tr>' for row in rows) + '</table>')
    blocks = [dict(type="text", page_idx=0, text="前文"),
              dict(type="table", page_idx=0, table_caption=["重点公司"], table_body=body),
              dict(type="text", page_idx=0, text="后文")]
    sections, _ = mineru_parser._convert_result(dict(version="3.3.1", results={"doc": {"content_list": blocks}}))
    chunks = chunks_from_sections(scope, "doc", iter(sections))
    assert chunks[0].content == "前文" and chunks[-1].content == "后文"
    parts = chunks[1:-1]
    assert len(parts) >= 3
    assert all(c.content.startswith("重点公司\n公司\t利润\n2026E\t2027E\n") for c in parts)
    assert [row for c in parts for row in c.content.splitlines()[3:]] == rows
    doc = Document(user_id="u", kb_id="kb", doc_id="doc", doc_name="doc", status="COMPLETED", chunks=chunks)
    monkeypatch.setattr(retriever, "get_source_documents", AsyncMock(return_value={"doc": doc}))
    result = asyncio.run(retriever._expand_tables(scope, [parts[1], parts[2], chunks[0]], 3))
    assert result == [parts[1], parts[0], parts[2]]
    result = asyncio.run(retriever._expand_tables(scope, [parts[0]], 3))
    assert result == parts[:2]


def test_hybrid_table_continuation():
    from mock_service.document_parser import Section
    from mock_service.hybrid_pdf import join_table_continuations

    first = Section("甲\t1\t2\t3\t4%", ("第 5 页",), "公司\t一\t二\t三\t变动")
    second = Section("P.6\n乙 1 3 5 -6%\n丙 3 4 5 6%\n行业分析", ("第 6 页",))
    table, prose = join_table_continuations({5: [first], 6: [second]}, [5])
    assert table.table_header == first.table_header and "丙" in table.text
    assert prose.text == "P.6\n行业分析"
    unrelated = Section("表2\n乙 1 3 5 -6%\n丙 3 4 5 6%", ("第 6 页",))
    assert join_table_continuations({5: [first], 6: [unrelated]}, [5]) == [first, unrelated]
