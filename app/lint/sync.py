"""对比上游文档列表、文档详情和历史编译记录，找出新增或内容有变化、需要编译的文档。"""

import httpx

from app.clients.knowledge_client import KnowledgeNotFoundError, get_document, is_not_found_error, list_documents
from app.models import Document, DocumentChange, IngestState, Scope
from app.storage.state_store import list_ingest_states
from app.utils.hashing import hash_chunks


# 比对当前文档与历史编译状态，返回发生变化的文档及原因。
# 用同一范围的导入历史判断当前可编译文档需要处理的原因。
def detect_changes(documents: list[Document], states: list[IngestState]) -> list[DocumentChange]:
    previous = {(state.user_id, state.kb_id, state.doc_id): state for state in states}
    changes = []
    for doc in documents:
        if doc.status != "COMPLETED" or not doc.chunks:
            continue
        state = previous.get((doc.user_id, doc.kb_id, doc.doc_id))
        if state is None:
            reason = "uncompiled"
        elif state.status != "completed":
            reason = "retry"
        elif state.parse_revision != doc.parse_revision or state.content_hash != hash_chunks(doc.chunks):
            reason = "content_changed"
        else:
            continue
        changes.append(DocumentChange(
            doc_id=doc.doc_id, doc_name=doc.doc_name, reason=reason,
            previous_status=state.status if state else None,
        ))
    return changes


# 读取当前范围的文档列表，并为已处理完成的文档获取详情。
# 将详情与本地导入记录比较，返回待编译的文档及原因。
# 读取指定知识库的上游文档和编译记录，返回两者之间的变更清单。
async def sync_documents(scope: Scope) -> list[DocumentChange]:
    documents = []
    # 上游接口 A02：获取当前范围的文档列表。
    for item in await list_documents(scope):
        if item.status == "COMPLETED":
            # 上游接口 A01：读取已处理完成的文档及分片，用于比较内容哈希。
            try:
                documents.append(await get_document(scope, item.doc_id))
            except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
                # 文档可能在 A02 列出后被删除，巡检继续检查剩余文档。
                if not is_not_found_error(exc):
                    raise
    # TODO：确认正式删除事件与权限语义后，识别删除并定位受影响的页面。
    return detect_changes(documents, await list_ingest_states(scope))
