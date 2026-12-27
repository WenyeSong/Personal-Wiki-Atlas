"""将内部 Document / Chunk 对象格式化为上游接口（A01–A08 / R01–R04 / P01–P03）标准 JSON 结构。"""

from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from app.documents.profile import DocumentProfile
from app.models import Chunk, Document, Scope
from app.storage import state_store
from app.utils.hashing import hash_text
from mock_service import repository
from mock_service.uploads import chart_preview_path

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def aggregator_envelope(data: Any = None, *, code: str = "0000", message: str = "success") -> dict[str, Any]:
    return {"code": code, "message": message, "data": data}


def rag_envelope(data: Any = None, *, code: str = "200", message: str = "success") -> dict[str, Any]:
    return {"code": code, "message": message, "data": data}


def format_datetime(value: datetime | None) -> str:
    if value is None:
        return ""
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")


def parse_wire_time(value: str | None) -> datetime | None:
    if not value or not value.strip():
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


def cached_doc_summary(scope: Scope, document: Document) -> str:
    if document.doc_summary:
        return document.doc_summary
    profile_dir = state_store._scope_dir(scope) / "profiles" / hash_text(document.doc_id)
    if profile_dir.is_dir() and not document.parse_revision:
        for path in sorted(profile_dir.glob("*.json")):
            try:
                profile = DocumentProfile.model_validate_json(path.read_bytes())
                return " ".join(dict.fromkeys(filter(None, [profile.gist, profile.summary])))
            except (OSError, ValueError):
                continue
    if document.status == "COMPLETED" and document.chunks:
        ordered = sorted(document.chunks, key=lambda c: (c.order, c.chunk_id))
        snippet = " ".join(ordered[0].content.split())
        return snippet[:120] + ("…" if len(snippet) > 120 else "")
    return ""


# 将文档、片段、位置和得分等信息转换成上游接口格式的字典。
def serialize_chunk(
    scope: Scope, document: Document, chunk: Chunk, *,
    base_url: str = "http://mock", chunk_index: int | None = None, score: float | None = None,
) -> dict[str, Any]:
    chunk_type = "image" if chunk.chart else (chunk.chunk_type or "text")
    title = " / ".join(chunk.heading_path) if chunk.heading_path else ""
    metadata: dict[str, Any] = {
        "title": title,
        "type": chunk_type,
        "headingPath": list(chunk.heading_path),
        "order": chunk.order,
    }
    if chunk.chart is not None:
        metadata["chart"] = chunk.chart.model_dump(mode="json")

    upload_time = format_datetime(document.uploaded_at)
    row: dict[str, Any] = {
        "chunkId": str(chunk.chunk_id),
        "chunkType": chunk_type,
        "content": chunk.content,
        "metadata": metadata,
        "doc": {
            "kbId": document.kb_id,
            "docId": document.doc_id,
            "docName": document.doc_name,
            "contentTime": document.content_time or upload_time or "2026-01-01 00:00:00",
        },
    }
    if chunk_index is not None:
        row["chunkIndex"] = chunk_index
    if score is not None:
        row["score"] = f"{score:.4f}"
    if chunk.resource_url:
        row["resourceUrl"] = chunk.resource_url
    elif chunk.chart and chunk.chart.has_preview and chart_preview_path(scope, document.doc_id, chunk.chunk_id) is not None:
        query = urlencode({"kbId": document.kb_id, "docId": document.doc_id, "chunkId": chunk.chunk_id})
        row["resourceUrl"] = f"{base_url.rstrip('/')}/api/knowledgecorpus/file/resource?{query}"
    return row


# 将当前知识库中的文档转换为接口响应所需的文档字典。
def serialize_doc(scope: Scope, document: Document, *, base_url: str = "http://mock") -> dict[str, Any]:
    has_original = document.original_available or repository.original_path(scope, document) is not None
    doc_url = document.doc_url or ""
    if not doc_url and has_original:
        query = urlencode({"kbId": document.kb_id, "docId": document.doc_id})
        doc_url = f"{base_url.rstrip('/')}/api/knowledgecorpus/file/original?{query}"
    upload_time = format_datetime(document.uploaded_at)
    upload_iso = document.uploaded_at.isoformat() if document.uploaded_at else ""
    chunk_count = document.chunk_count if document.chunk_count is not None else len(document.chunks)
    return {
        "docId": document.doc_id,
        "docName": document.doc_name,
        "docUrl": doc_url,
        "docVisibilityType": document.doc_visibility_type or "PRIVATE",
        "contentTime": document.content_time or upload_time or "2026-01-01 00:00:00",
        "expireTime": document.expire_time or "",
        "chunkCount": chunk_count,
        "sourceType": document.source_type or "owned",
        "status": document.status,
        "errorMessage": document.processing_error or "",
        "docSummary": cached_doc_summary(scope, document) if document.status == "COMPLETED" else "",
        "docTags": list(document.doc_tags),
        "uploadTime": upload_iso or upload_time,
        "parseProgress": document.parse_progress.model_dump(mode="json") if document.parse_progress else None,
        "profileStatus": document.profile_status,
        "parseRevision": document.parse_revision,
        "fileSizeBytes": document.file_size_bytes,
        "pageCount": document.page_count,
        "pageCountSource": document.page_count_source,
    }


def serialize_kb_detail(scope: Scope, meta: dict[str, Any], documents: list[Document]) -> dict[str, Any]:
    total_chunks = sum(len(doc.chunks) for doc in documents)
    total_chars = sum(len(chunk.content) for doc in documents for chunk in doc.chunks)
    return {
        "kbId": scope.kb_id,
        "kbName": meta.get("kbName", f"个人知识库 ({scope.kb_id})"),
        "kbDescription": meta.get("kbDescription", ""),
        "kbType": meta.get("kbType", "general"),
        "docCount": str(len(documents)),
        "chunkCount": str(total_chunks),
        "totalTokens": str(total_chars),
        "createTime": meta.get("createTime", "2026-06-01 10:00:00"),
        "updateTime": meta.get("updateTime", "2026-06-01 10:00:00"),
        "config": dict(meta.get("config") or repository.DEFAULT_KB_CONFIG),
    }
