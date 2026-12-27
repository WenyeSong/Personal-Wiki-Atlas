"""通过知识库文档详情接口 A01 回查回答引用的原文，确认来源存在且在当前用户的访问范围内。"""

import httpx

from app.clients.knowledge_client import KnowledgeNotFoundError, get_document, is_not_found_error
from app.models import Chunk, Document, QuerySource, Scope, SourceRef
from app.utils.logger import log_event


# 按引用列表查找原文，返回以文档 ID 为键的文档表。
async def get_source_documents(scope: Scope, refs: list[SourceRef]) -> dict[str, Document]:
    """每份来源文档只回查一次，查是否在当前知识库范畴内，保留名称和原文片段。"""
    if any(ref.kb_id != scope.kb_id for ref in refs):
        raise PermissionError("引用超出当前知识库")
    found = {}
    for doc_id in dict.fromkeys(ref.doc_id for ref in refs):
        try:
            # 上游接口 A01（间接）：按文档回查其中的原文分片。
            found[doc_id] = await get_document(scope, doc_id)
        except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
            if not is_not_found_error(exc):
                raise
            continue
    return found


async def get_sources(scope: Scope, refs: list[SourceRef]) -> dict[SourceRef, Chunk]:
    requested = set(refs)
    documents = await get_source_documents(scope, refs)
    return {chunk.source_ref: chunk for document in documents.values() for chunk in document.citation_chunks
            if chunk.source_ref in requested}


# 回查单条来源引用对应的原文片段。
# 引用无法找到时返回空值。
async def get_source(scope: Scope, ref: SourceRef) -> Chunk | None:
    # 上游接口 A01（间接）：回查单条引用对应的原文。
    return (await get_sources(scope, [ref])).get(ref)


# 对照许可范围回查模型引用，返回可展示的来源及其对应文档。
# 按原顺序去除模型引用中的重复项。
# 确认引用已提供给模型且仍能查到原文。
async def validate_citations(scope: Scope, refs: list[SourceRef], allowed: set[SourceRef]) -> tuple[list[QuerySource], list[Document]]:
    unique = list(dict.fromkeys(refs))
    # 逐条筛除未提供给模型的引用，A01 只回查当前范围内的原文。
    eligible = [ref for ref in unique if ref.kb_id == scope.kb_id and ref in allowed]
    documents = await get_source_documents(scope, eligible)
    found = {chunk.source_ref for document in documents.values() for chunk in document.citation_chunks}
    valid = [ref for ref in eligible if ref in found]
    if len(valid) < len(unique):
        log_event("query.citation_filtered", outside_context=len(unique) - len(eligible),
                  unavailable=len(eligible) - len(valid), verified=len(valid))
    return ([QuerySource(**ref.model_dump(), doc_name=documents[ref.doc_id].doc_name) for ref in valid],
            [documents[doc_id] for doc_id in dict.fromkeys(ref.doc_id for ref in valid)])
