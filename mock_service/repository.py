"""读取本地示例文档和上传文件，根据用户、知识库及筛选条件返回文档，并维护知识库元数据。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from mock_service import source_index
from app.models import Document, Scope
from app.utils.hashing import hash_text
from mock_service.uploads import (
    _scope_directory, deletion_marker, list_uploaded_documents, update_uploaded_document, uploaded_original,
)

FIXTURES = Path(__file__).with_name("fixtures")

DEFAULT_KB_CONFIG = {
    "embeddingModel": "Qwen3-Embedding-4B",
    "rerankModel": "Qwen3-Reranker-4B",
    "similarityThreshold": "0.2",
    "vectorWeight": "0.35",
    "keywordWeight": "0.65",
    "topN": "100",
    "chunkSize": "1024",
    "chunkOverlap": "0",
    "timeWeight": "0.0",
}


def _kb_meta_path(scope: Scope) -> Path:
    return _scope_directory(scope) / "kb_meta.json"


def _kb_deleted_marker(scope: Scope) -> Path:
    return _scope_directory(scope) / "kb_deleted"


def _override_path(scope: Scope, doc_id: str) -> Path:
    return _scope_directory(scope) / "overrides" / f"{hash_text(doc_id)}.json"


def _apply_override(scope: Scope, document: Document) -> Document:
    path = _override_path(scope, document.doc_id)
    if not path.is_file():
        return document
    try:
        overrides = json.loads(path.read_text(encoding="utf-8"))
        return document.model_copy(update=overrides)
    except (OSError, ValueError):
        return document


# 按文件名排序后读取本地 JSON 夹具。
# 将每个文件验证并解析为文档对象。
def load_documents() -> list[Document]:
    return [Document.model_validate_json(path.read_text(encoding="utf-8"))
            for path in sorted(FIXTURES.glob("*.json"))]


# 读取本地模拟文档并按访问范围筛选。
# 返回用户 ID 和知识库 ID 均匹配的文档。
def _scope_documents(scope: Scope) -> list[Document]:
    if _kb_deleted_marker(scope).exists():
        return []
    fixtures = [_apply_override(scope, item) for item in load_documents()
                if (item.user_id, item.kb_id) == (scope.user_id, scope.kb_id)]
    return [*fixtures, *list_uploaded_documents(scope)]


def has_knowledge_base(scope: Scope) -> bool:
    if _kb_deleted_marker(scope).exists():
        return False
    if _kb_meta_path(scope).is_file():
        return True
    # 本地以已登记的文档识别知识库，删除最后一篇文档后仍允许进入和上传。
    return bool(_scope_documents(scope))


def get_knowledge_base_meta(scope: Scope) -> dict[str, Any] | None:
    if not has_knowledge_base(scope):
        return None
    meta: dict[str, Any] = {
        "kbId": scope.kb_id,
        "kbName": f"个人知识库 ({scope.kb_id})",
        "kbDescription": "",
        "kbType": "general",
        "createTime": "2026-06-01 10:00:00",
        "updateTime": "2026-06-01 10:00:00",
        "config": dict(DEFAULT_KB_CONFIG),
    }
    path = _kb_meta_path(scope)
    if path.is_file():
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            config = {**DEFAULT_KB_CONFIG, **(saved.get("config") or {})}
            meta.update(saved)
            meta["config"] = config
        except (OSError, ValueError):
            pass
    return meta


def create_knowledge_base(
    scope: Scope, kb_name: str, *, kb_type: str = "general", kb_description: str = "",
    config_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _kb_deleted_marker(scope).unlink(missing_ok=True)
    meta = {
        "kbId": scope.kb_id,
        "kbName": kb_name,
        "kbDescription": kb_description,
        "kbType": kb_type or "general",
        "createTime": now,
        "updateTime": now,
        "config": {**DEFAULT_KB_CONFIG, **(config_overrides or {})},
    }
    path = _kb_meta_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def update_knowledge_base_config(scope: Scope, updates: dict[str, Any]) -> dict[str, Any] | None:
    meta = get_knowledge_base_meta(scope)
    if meta is None:
        return None
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for field in ("kbName", "kbDescription", "kbType"):
        if updates.get(field) is not None:
            meta[field] = updates[field]
    config_updates = {k: str(v) for k, v in updates.items() if k in DEFAULT_KB_CONFIG and v is not None}
    meta["config"] = {**meta["config"], **config_updates}
    meta["updateTime"] = now
    path = _kb_meta_path(scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def delete_knowledge_base(scope: Scope) -> int | None:
    if not has_knowledge_base(scope):
        return None
    docs = list_documents(scope)
    for doc in docs:
        delete_document(scope, doc.doc_id)
    _kb_meta_path(scope).unlink(missing_ok=True)
    marker = _kb_deleted_marker(scope)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return len(docs)


def list_documents(scope: Scope) -> list[Document]:
    return [doc for doc in _scope_documents(scope) if not deletion_marker(scope, doc.doc_id).exists()]


# 根据用户和知识库范围汇总示例文档与上传文档，返回可见文档列表。
def list_all_documents(*, user_id: str | None = None, kb_ids: list[str] | None = None) -> list[Document]:
    """跨知识库枚举有效文档，用于模拟 R01/P01/P02 检索。"""
    scopes: dict[Scope, None] = {}
    for doc in load_documents():
        scopes.setdefault(Scope(user_id=doc.user_id, kb_id=doc.kb_id), None)
    uploads_root = _scope_directory(Scope(user_id="probe", kb_id="probe")).parent
    if uploads_root.is_dir():
        for doc_json in uploads_root.glob("*/*/document.json"):
            try:
                doc = Document.model_validate_json(doc_json.read_bytes())
                scopes.setdefault(Scope(user_id=doc.user_id, kb_id=doc.kb_id), None)
            except ValueError:
                continue
    allowed_kbs = set(kb_ids) if kb_ids is not None else None
    results: list[Document] = []
    for scope in scopes:
        if user_id is not None and scope.user_id != user_id:
            continue
        if allowed_kbs is not None and scope.kb_id not in allowed_kbs:
            continue
        results.extend(list_documents(scope))
    return results


# 在当前范围内按文档 ID 查找第一条匹配。
# 没有匹配时返回空值。
def get_document(scope: Scope, doc_id: str) -> Document | None:
    return next((item for item in list_documents(scope) if item.doc_id == doc_id), None)


def update_document(scope: Scope, doc_id: str, updates: dict[str, Any]) -> Document | None:
    current = get_document(scope, doc_id)
    if current is None:
        return None
    allowed = {k: v for k, v in updates.items()
               if k in {"doc_name", "doc_visibility_type", "content_time", "expire_time", "doc_summary"} and v is not None}
    uploaded = update_uploaded_document(scope, doc_id, allowed)
    if uploaded is not None:
        return uploaded
    path = _override_path(scope, doc_id)
    existing = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    existing.update(allowed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, ensure_ascii=False), encoding="utf-8")
    return current.model_copy(update=existing)


def delete_document(scope: Scope, doc_id: str) -> bool:
    """为当前范围内的文档写入删除标记，列表、详情和 Mock 召回随即排除该文档。"""
    if not any(doc.doc_id == doc_id for doc in _scope_documents(scope) if not deletion_marker(scope, doc.doc_id).exists()):
        return False
    marker = deletion_marker(scope, doc_id)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    source_index.refresh(scope, doc_id)
    return True


def original_path(scope: Scope, document: Document) -> Path | None:
    # 上传原件按文档 ID 定位；老夹具只有确实附带同名原件时才允许下载。
    uploaded = uploaded_original(scope, document.doc_id)
    if uploaded or len(document.doc_id) == 32:
        return uploaded
    if Path(document.doc_name).name == document.doc_name:
        path = (FIXTURES / document.doc_name).resolve()
        if path.parent == FIXTURES.resolve() and path.suffix.lower() != ".json" and path.is_file():
            return path
    return None
