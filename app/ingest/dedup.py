"""通过原文哈希和切块相似度识别完全重复或内容高度重合的文档。

语义查重通过 P01 接口查找候选文档，只标记结果，保留所有导入文档。
"""

import asyncio
from dataclasses import dataclass, field

import httpx

from app.clients.embedding_client import batch_embed
from app.clients.knowledge_client import (
    KnowledgeError, KnowledgeNotFoundError, get_document, is_not_found_error, raw_search, raw_search_batch,
)
from app.config import get_settings
from app.models import DedupStatus, Document, IngestState, RawSearchHit, Scope
from app.utils.hashing import hash_chunks
from app.utils.logger import timed_event
from app.utils.vector_math import cosine_of_unit_vectors, unit_vector
from app.wiki_config import WikiConfig, get_wiki_config


@dataclass
class DedupResult:
    matches: list[str] = field(default_factory=list)
    status: DedupStatus = "completed"
    error_type: str | None = None


def check_exact_duplicate(content_hash: str, states: list[IngestState]) -> list[str]:
    """返回原文哈希相同且已有完成记录的文档。"""
    return [state.doc_id for state in states if state.content_hash == content_hash and state.status == "completed"]


def _has_bidirectional_coverage(
    current: list[list[float]], candidate: list[list[float]], config: WikiConfig,
) -> bool:
    normalized_candidate = [unit_vector(vector) for vector in candidate]
    covered_current = 0
    covered_candidate = set()

    # 用余弦相似度判定两个 Chunk 是否匹配，默认阈值为 0.85。
    # 每份文档的 Chunk 有至少一个匹配就计入覆盖率，同一个 Chunk 只计一次。
    for source in current:
        matches = {
            index for index, other in enumerate(normalized_candidate)
            if cosine_of_unit_vectors(source, other) >= config.semantic_dedup_similarity_threshold
        }
        if matches:
            covered_current += 1
            covered_candidate.update(matches)
    # 两份文档分别用各自的总 Chunk 数作分母，两边都要达到配置阈值（默认 80%）。
    # 这样只有一小段相似的长文档无法靠覆盖整篇短文档就被标成重复。
    return (
        covered_current / len(current) >= config.semantic_dedup_min_coverage
        and len(covered_candidate) / len(candidate) >= config.semantic_dedup_min_coverage
    )


async def _read_candidate(scope: Scope, doc_id: str) -> Document | None:
    try:
        candidate = await get_document(scope, doc_id)
    except (KnowledgeNotFoundError, httpx.HTTPStatusError) as exc:
        if is_not_found_error(exc):
            return None
        raise
    return candidate if candidate.status == "COMPLETED" and candidate.chunks else None


async def check_semantic_duplicate(scope: Scope, document: Document) -> list[str]:
    """用 P01 找候选文档，再通过 A01 读全量原文验证双向覆盖率。"""
    if (document.user_id, document.kb_id) != (scope.user_id, scope.kb_id):
        raise PermissionError("去重文档超出当前访问范围")
    if not document.chunks:
        return []
    config = get_wiki_config()
    vectors = await batch_embed([chunk.content for chunk in document.chunks])
    candidate_ids: dict[str, None] = {}
    settings = get_settings()
    concurrency = config.semantic_dedup_concurrency
    batch_enabled = settings.app_env == "local" and settings.mock_mode
    # 保留 P01 的召回数量和候选规则。本地 Mock 支持一次查询多条向量，旧服务及正式接口沿用逐块方式。
    with timed_event("ingest.p01_summary", doc_id=document.doc_id, chunks=len(vectors),
                     top_k=config.semantic_dedup_top_k, concurrency=concurrency, calls=0, hits_total=0) as summary:
        async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
            results: dict[int, list[RawSearchHit]] = {}
            if batch_enabled:
                try:
                    for start in range(0, len(vectors), 128):
                        summary["calls"] += 1
                        batch = await raw_search_batch(
                            scope, vectors[start:start + 128], config.semantic_dedup_top_k,
                            exclude_doc_id=document.doc_id, client=client,
                        )
                        results.update({start + index: hits for index, hits in enumerate(batch)})
                    summary["mode"] = "batch"
                    summary["concurrency"] = 1
                except KnowledgeNotFoundError:
                    # 兼容尚未部署批量扩展的 Mock。
                    results.clear()
                    batch_enabled = False
            if not batch_enabled:
                summary["mode"] = "single"
                queries = iter(enumerate(vectors))

                async def search() -> None:
                    for index, vector in queries:
                        summary["calls"] += 1
                        hits = await raw_search(scope, vector, config.semantic_dedup_top_k,
                                                exclude_doc_id=document.doc_id, client=client)
                        results[index] = hits

                workers = [asyncio.create_task(search()) for _ in range(min(concurrency, len(vectors)))]
                try:
                    await asyncio.gather(*workers)
                finally:
                    # 单次失败或整轮超时后取消剩余请求，等任务退出再关闭连接池。
                    for worker in workers:
                        if not worker.done():
                            worker.cancel()
                    await asyncio.gather(*workers, return_exceptions=True)
            summary["hits_total"] = sum(len(hits) for hits in results.values())
            for index in range(len(vectors)):
                for hit in results[index]:
                    if hit.score >= config.semantic_dedup_similarity_threshold:
                        candidate_ids.setdefault(hit.chunk.doc_id, None)
        summary["candidate_docs"] = len(candidate_ids)
    current = [unit_vector(vector) for vector in vectors]
    duplicates = []
    for doc_id in candidate_ids:
        # A01 读取候选的全量 Chunk，覆盖率计算也需要 P01 没命中的部分。
        candidate = await _read_candidate(scope, doc_id)
        if candidate is None:
            continue
        embeddings = await batch_embed([chunk.content for chunk in candidate.chunks])
        # 避免大文档的 CPU 比较堵住事件循环，整轮超时可以及时结束等待。
        if await asyncio.to_thread(_has_bidirectional_coverage, current, embeddings, config):
            duplicates.append(doc_id)
    return duplicates


# 比较当前文档与历史编译记录的摘要值，按需检查语义重复，返回判定状态和重复文档 ID。
async def detect_duplicate_documents(
    scope: Scope, document: Document, content_hash: str, states: list[IngestState], *, semantic: bool = False,
) -> DedupResult:
    """先检查哈希匹配，再按需执行有时限的语义查重。"""
    matches = check_exact_duplicate(content_hash, [
        item for item in states if item.doc_id != document.doc_id
        and (item.user_id, item.kb_id) == (scope.user_id, scope.kb_id)
    ])
    if not matches and not semantic:
        return DedupResult(status="disabled")
    try:
        async with asyncio.timeout(get_wiki_config().semantic_dedup_timeout_seconds):
            exact = []
            for doc_id in dict.fromkeys(matches):
                # 历史哈希可能对应已更新或删除的文档，回查当前版本再决定是否跳过 P01。
                candidate = await _read_candidate(scope, doc_id)
                if candidate is not None and hash_chunks(candidate.chunks) == content_hash:
                    exact.append(doc_id)
            if exact:
                return DedupResult(exact, status="exact_match")
            if semantic:
                return DedupResult(await check_semantic_duplicate(scope, document))
            return DedupResult(status="disabled")
    except TimeoutError as exc:
        return DedupResult(status="timeout", error_type=type(exc).__name__)
    except (httpx.HTTPError, KnowledgeError, NotImplementedError, ValueError) as exc:
        # 查重依赖不可用时标记未完成，导入仍可继续抽取和编译。
        return DedupResult(status="upstream_error", error_type=type(exc).__name__)
