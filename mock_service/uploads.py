"""保存上传的原始文件，安排后台解析和切块，并记录处理进度供文档详情和列表接口查询。"""

import asyncio
import hashlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import re
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from tempfile import NamedTemporaryFile
from uuid import uuid4

from app.config import get_settings
from app.documents.upload import MINERU_EXTENSIONS
from app.documents.profile import get_profile
from mock_service import source_index
from app.models import Chunk, Document, Scope, TaskProgress
from app.utils.hashing import hash_text
from app.utils.logger import log_event, timed_event
from app.utils.performance import performance_run, record_document_metadata
from mock_service.document_parser import DocumentParseError, chunks_from_sections, parse_document
from mock_service.file_metadata import document_page_count


UPLOADS = Path(__file__).resolve().parents[1] / "data" / "mock_uploads"
# 本地 MinerU 服务默认只同时解析一份文档。等待名额与 HTTP 读取超时分别计量。
_mineru_parse_lock = Lock()
_upload_state_lock = Lock()


def _scope_directory(scope: Scope) -> Path:
    return UPLOADS / hash_text(scope.model_dump_json())


def deletion_marker(scope: Scope, doc_id: str) -> Path:
    # 删除标记跟随本地数据目录持久化，夹具和上传原件共用同一套规则。
    return _scope_directory(scope) / "deleted" / hash_text(doc_id)


def _save_document(path: Path, document: Document) -> None:
    # 用原子替换发布完整状态，轮询读取不会撞上写到一半的 JSON。
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
        try:
            temp.write(document.model_dump_json())
            temp.flush()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def stage_raw_file(scope: Scope, filename: str, content: bytes) -> str:
    """将待上传字节暂存为受控文件标识，模拟对象存储生成 docUrl 的前置步骤。"""
    staging_id = uuid4().hex
    folder = _scope_directory(scope) / "_staged"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{staging_id}.bin").write_bytes(content)
    (folder / f"{staging_id}.name").write_text(filename, encoding="utf-8")
    return staging_id


def read_staged_file(scope: Scope, staging_id: str) -> bytes | None:
    if not re.fullmatch(r"[0-9a-f]{32}", staging_id):
        return None
    path = _scope_directory(scope) / "_staged" / f"{staging_id}.bin"
    return path.read_bytes() if path.is_file() else None


# 在指定知识库暂存文件及上传参数，返回任务路径和待解析文档。
def stage_upload(
    scope: Scope, filename: str, content: bytes, *,
    doc_visibility_type: str = "PRIVATE", content_time: str | None = None, expire_time: str | None = None,
) -> tuple[Path, Document]:
    doc_id = uuid4().hex
    folder = _scope_directory(scope) / doc_id
    folder.mkdir(parents=True)
    (folder / "source.bin").write_bytes(content)
    document = Document(**scope.model_dump(), doc_id=doc_id, doc_name=filename, status="PENDING",
                        doc_visibility_type=doc_visibility_type, content_time=content_time, expire_time=expire_time,
                        uploaded_at=datetime.now(UTC),
                        file_size_bytes=len(content),
                        parse_progress=TaskProgress(stage="queued", label="等待解析", percent=0))
    path = folder / "document.json"
    _save_document(path, document)
    return path, document


def uploaded_document_path(scope: Scope, doc_id: str) -> Path | None:
    if re.fullmatch(r"[0-9a-f]{32}", doc_id):
        path = _scope_directory(scope) / doc_id / "document.json"
        if path.is_file():
            return path
    return None


def update_uploaded_document(scope: Scope, doc_id: str, updates: dict) -> Document | None:
    path = uploaded_document_path(scope, doc_id)
    if path is None:
        return None
    document = Document.model_validate_json(path.read_bytes())
    updated = document.model_copy(update=updates)
    _save_document(path, updated)
    return updated


def retry_uploaded_document(scope: Scope, doc_id: str) -> tuple[Path, Document] | None:
    path = uploaded_document_path(scope, doc_id)
    if path is None or not path.with_name("source.bin").is_file():
        return None
    with _upload_state_lock:
        document = Document.model_validate_json(path.read_bytes())
        if document.status not in {"COMPLETED", "FAILED", "PAUSED"}:
            raise DocumentParseError("文档正在解析，请等待当前任务完成")
        # 旧证据 ID 继续可供已发布 Wiki 回查，新的切块使用新的解析版本。
        reset = document.model_copy(update={
            "status": "PENDING", "processing_error": None, "profile_status": None,
            "archived_chunks": [*document.archived_chunks, *document.chunks], "chunks": [],
            "chunk_count": None, "doc_summary": "", "parse_revision": document.parse_revision + 1,
            "parse_progress": TaskProgress(stage="queued", label="等待重新解析", percent=0),
        })
        _save_document(path, reset)
    source_index.refresh(scope, doc_id)
    return path, reset


def uploaded_original(scope: Scope, doc_id: str) -> Path | None:
    if re.fullmatch(r"[0-9a-f]{32}", doc_id):
        path = _scope_directory(scope) / doc_id / "source.bin"
        if path.is_file():
            return path
    return None


def chart_preview_path(scope: Scope, doc_id: str, chunk_id: str) -> Path | None:
    # 预览只读本地上传目录，路径组件由后端生成并再次校验。
    if not re.fullmatch(r"[0-9a-f]{32}", doc_id) or not re.fullmatch(r"chart-p[1-9]\d*-[nb][1-9]\d*(?:-r[1-9]\d*)?", chunk_id):
        return None
    path = _scope_directory(scope) / doc_id / f"{chunk_id}.png"
    return path if path.is_file() else None


def list_uploaded_documents(scope: Scope) -> list[Document]:
    if not _scope_directory(scope).is_dir():
        return []
    documents = []
    for path in _scope_directory(scope).glob("*/document.json"):
        document = Document.model_validate_json(path.read_bytes())
        if (document.user_id, document.kb_id) != (scope.user_id, scope.kb_id):
            continue
        if document.uploaded_at is None:
            # 历史文档没有上传时间，原件的时间比反复更新的 document.json 更接近上传时间。
            try:
                stat = path.with_name("source.bin").stat()
                timestamp = getattr(stat, "st_birthtime", stat.st_mtime)
                document = document.model_copy(update={"uploaded_at": datetime.fromtimestamp(timestamp, UTC)})
            except OSError:
                pass
        documents.append(document)
    return documents


# 从指定路径读取上传任务，解析文件并保存处理状态和结果，无返回值。
def process_upload(path: Path) -> None:
    document = Document.model_validate_json(path.read_bytes())
    if document.status != "PENDING":
        return
    scope = Scope(user_id=document.user_id, kb_id=document.kb_id)

    def progress(stage: str, label: str, percent: int) -> None:
        nonlocal document
        document = document.model_copy(update={
            "parse_progress": TaskProgress(stage=stage, label=label, percent=percent),
        })
        _save_document(path, document)

    with (performance_run(scope, "parse", doc_id=document.doc_id) as metrics,
          timed_event("document.parse", doc_id=document.doc_id, kb_id=scope.kb_id) as event):
        metrics["parse_queue_measured"] = True
        record_document_metadata(document)
        try:
            progress("prepare", "读取原始文件", 0)
            content = path.with_name("source.bin").read_bytes()
            page_count, page_count_source = document_page_count(document.doc_name, content)
            document = document.model_copy(update={
                "file_size_bytes": len(content), "page_count": page_count, "page_count_source": page_count_source,
            })
            record_document_metadata(document)
            _save_document(path, document)
            settings = get_settings()
            suffix = Path(document.doc_name).suffix.lower()
            if settings.mock_parse_backend in {"mineru", "hybrid"} and suffix in MINERU_EXTENSIONS:
                from mock_service.mineru_parser import parse_with_mineru

                event["parser"] = "mineru"
                source_digest = hashlib.sha256(content).hexdigest()
                page_numbers = None
                parse_method = "auto"
                if settings.mock_parse_backend == "hybrid" and suffix == ".pdf":
                    from mock_service.hybrid_pdf import is_garbled_text, join_table_continuations, prepare_pdf

                    event["parser"] = "hybrid"
                    progress("scan", "扫描 PDF 页面", 10)
                    with timed_event("document.fast_pdf") as scan:
                        fast_sections, page_numbers, content = prepare_pdf(content)
                        scan.update(total_pages=len(fast_sections), mineru_pages=page_numbers,
                                    fast_pages=len(fast_sections) - len(page_numbers))
                    # 所选页面全部具备清晰原生文字层时固定为 txt 模式，防止 MinerU 误判为扫描件将整页正文送入 VLM 串行识别。
                    if page_numbers and all(
                        fast_sections.get(num) and not is_garbled_text(fast_sections[num][0].text)
                        for num in page_numbers
                    ):
                        parse_method = "txt"
                sections, crops = [], []
                if page_numbers is None or page_numbers:
                    progress("mineru_queue", "等待 MinerU 解析名额", 20)
                    with timed_event("document.mineru_queue"):
                        _mineru_parse_lock.acquire()
                    try:
                        progress("mineru", "MinerU 正在解析文档", 25)
                        parse_kwargs = {
                            "page_numbers": page_numbers,
                            "cache_dir": _scope_directory(scope) / "mineru_cache",
                            "source_digest": source_digest,
                        }
                        if parse_method != "auto":
                            parse_kwargs["parse_method"] = parse_method
                        if document.parse_revision:
                            parse_kwargs["refresh_cache"] = True
                        sections, crops = parse_with_mineru(document.doc_name, content, **parse_kwargs)
                    finally:
                        _mineru_parse_lock.release()
                if page_numbers is not None:
                    parsed_pages = {}
                    for section in sections:
                        number = int(section.heading_path[0].split()[1])
                        parsed_pages.setdefault(number, []).append(section)
                    fast_sections.update(parsed_pages)
                    sections = join_table_continuations(fast_sections, page_numbers)
                with timed_event("document.chunking"):
                    progress("chunking", "正在整理正文并切块", 65)
                    chunks = chunks_from_sections(scope, document.doc_id, iter(sections))
            else:
                event["parser"] = "builtin"
                progress("builtin", "正在解析正文并切块", 25)
                crops, prose = [], {}
                if settings.mock_enable_pdf_charts and suffix == ".pdf":
                    from mock_service.pdf_charts import crop_pdf_charts

                    crops, prose = crop_pdf_charts(content)
                with timed_event("document.builtin_parse"):
                    chunks = parse_document(scope, document.doc_id, document.doc_name, content, pdf_prose=prose)
            if document.parse_revision:
                chunks = [chunk.model_copy(update={"chunk_id": f"{chunk.chunk_id}-r{document.parse_revision}"})
                          for chunk in chunks]
            if not chunks and not crops:
                raise DocumentParseError("文件中没有可用正文或图表")
            if crops:
                from mock_service.pdf_charts import read_chart_evidence

                progress("charts", f"正在读取 {len(crops)} 张图表", 75)
                if (event.get("parser") in {"mineru", "hybrid"} and settings.mineru_effort == "medium"
                        and settings.mock_ocr_backend == "macos_vision"):
                    from mock_service.ocr import OCRError, recognize_text

                    def read_chart_text(crop):
                        if not crop.png or crop.table_rows:
                            return crop
                        try:
                            text = recognize_text(crop.png, suffix=".png")
                        except OCRError:
                            return crop
                        return replace(crop, text="\n".join(part for part in (crop.text, text) if part))

                    with timed_event("document.chart_ocr"), ThreadPoolExecutor(max_workers=4) as executor:
                        crops = list(executor.map(read_chart_text, crops))
                charts = asyncio.run(read_chart_evidence(crops))
                chart_ids = set()
                for index, (crop, chart) in enumerate(zip(crops, charts, strict=True), 1):
                    prefix = f"chart-p{chart.page_number}"
                    numbered_id = f"{prefix}-n{chart.figure_number}" if chart.figure_number is not None else None
                    chunk_id = numbered_id if numbered_id and numbered_id not in chart_ids else f"{prefix}-b{index}"
                    chart_ids.add(chunk_id)
                    if document.parse_revision:
                        chunk_id = f"{chunk_id}-r{document.parse_revision}"
                    figure_label = f"图表 {chart.figure_number}" if chart.figure_number is not None else "图表"
                    heading = f"{figure_label} · {chart.title}"
                    # 已结构化的数据也写入证据文本，现有关键词召回和问答可直接读取。
                    lines = [heading]
                    size = len(heading.encode("utf-8"))
                    rows = [
                        (point.period, point.indicator, str(point.value) if point.value is not None else "未读取",
                         point.unit, point.axis)
                        for point in chart.points
                    ] or chart.table_rows
                    if chart.table_rows and not chart.points:
                        lines.append("以下为 MinerU 的自动读数，系列、坐标轴和数值须对照原图核对。")
                        size += len(lines[-1].encode("utf-8")) + 1
                    for row in rows:
                        line = " | ".join(row)
                        size += len(line.encode("utf-8")) + 1
                        if size > 3600:
                            lines.append("更多读数见该图表的完整数据表。")
                            break
                        lines.append(line)
                    if not rows and crop.text:
                        lines.extend(["以下为图表的文字提取结果，尚无已核对的逐点读数。", crop.text[:950]])
                    if crop.png:
                        path.with_name(f"{chunk_id}.png").write_bytes(crop.png)
                    chunks.append(Chunk(kb_id=scope.kb_id, doc_id=document.doc_id, chunk_id=chunk_id,
                                        order=len(chunks) + 1, heading_path=[f"第 {chart.page_number} 页", heading],
                                        content="\n".join(lines), chart=chart))
                event.update(charts=len(charts), charts_with_data=sum(bool(chart.points or chart.table_rows)
                                                                    for chart in charts))
            progress("saving", "保存解析结果", 95)
        except DocumentParseError as exc:
            result = document.model_copy(update={"status": "FAILED", "processing_error": str(exc)})
        except Exception as exc:
            log_event("document.parse_error", doc_id=document.doc_id, error_type=type(exc).__name__)
            result = document.model_copy(update={"status": "FAILED", "processing_error": "无法解析文件，请检查格式"})
        else:
            result = document.model_copy(update={"status": "COMPLETED", "chunks": chunks, "profile_status": "pending",
                                                "parse_progress": TaskProgress(stage="completed", label="解析完成",
                                                                               percent=100)})
        _save_document(path, result)
        event.update(status=result.status, chunks=len(result.chunks))
        metrics.update(status=result.status.lower(), parser=event.get("parser"),
                       doc_name=document.doc_name, chunk_count=len(result.chunks))
    # 解析状态和耗时已保存。摘要在解析任务之后生成，不阻塞解析状态轮询。
    if result.status == "COMPLETED":
        source_index.refresh(scope, result.doc_id)
        _generate_profile(path, result)


def _generate_profile(path: Path, document: Document) -> None:
    try:
        profile = asyncio.run(get_profile(document))
        status = "completed" if profile else "failed"
    except Exception as exc:
        log_event("document.profile_unavailable", doc_id=document.doc_id, error_type=type(exc).__name__)
        status = "failed"
    with _upload_state_lock:
        current = Document.model_validate_json(path.read_bytes())
        if current.parse_revision == document.parse_revision and current.status == "COMPLETED":
            _save_document(path, current.model_copy(update={"profile_status": status,
                                                            "doc_summary": current.doc_summary or (profile.summary if status == "completed" else "")}))


def resume_pending_uploads(paths: list[Path] | None = None) -> None:
    # 恢复尚未完成的解析或摘要，已删除的文档不再处理。
    if paths is None:
        paths = list(UPLOADS.glob("*/*/document.json"))
    for path in paths:
        document = Document.model_validate_json(path.read_bytes())
        scope = Scope(user_id=document.user_id, kb_id=document.kb_id)
        if deletion_marker(scope, document.doc_id).exists():
            continue
        if document.status == "COMPLETED" and document.profile_status == "pending":
            _generate_profile(path, document)
        else:
            process_upload(path)
