"""合并多路检索结果，为问答排列相关页面，为文档编译筛选可能需要更新的已有页面。

问答使用倒数排名融合算法（RRF）综合各路结果的名次。
"""

import asyncio
from collections import defaultdict
from itertools import zip_longest

from app.models import RetrievalResult, Scope
from app.retrieval.dense import dense_search
from app.retrieval.keyword import keyword_search
from app.utils.logger import log_event
from app.wiki_config import WikiConfig


# 按名次，交替合并各通道的候选页面。
def merge_candidates(*channels: list[RetrievalResult], limit: int = 10) -> dict[str, list[RetrievalResult]]:
    merged: dict[str, list[RetrievalResult]] = {}
    for rank_hits in zip_longest(*channels):
        for hit in rank_hits:
            if hit is None:
                continue
            if hit.page_id in merged or len(merged) < limit:
                merged.setdefault(hit.page_id, []).append(hit) # limit 限制收集多少个不同页面；已经收进来的页面，即使达到上限，也继续记录它后续的命中。
    return merged


# 用各通道中每页的最佳名次，计算RRF 倒数排名融合分数。
# 按融合分数排序，同分时用页面 ID 决定顺序。
# 按各路候选的名次累加倒数排名分，返回融合后前 top_k 条页面命中记录。
def rrf_fusion(*channels: list[RetrievalResult], k: int = 60, top_k: int = 5) -> list[RetrievalResult]:
    scores: dict[str, float] = defaultdict(float)
    for channel in channels:
        # 在每一路中，同一页面只取最好的 rank，给该页面加上 1/(k+rank)
        for page_id, hits in merge_candidates(channel, limit=len(channel)).items():
            scores[page_id] += 1 / (k + min(hit.rank for hit in hits))
    ordered = sorted(scores, key=lambda page_id: (-scores[page_id], page_id))[:top_k]
    return [
        RetrievalResult(page_id=page_id, rank=rank, score=scores[page_id], channel="rrf")
        for rank, page_id in enumerate(ordered, 1)
    ]


def select_compile_candidates(
    *channels: list[RetrievalResult], config: WikiConfig,
) -> dict[str, list[RetrievalResult]]:
    # 先过滤弱标题命中，再做 RRF，避免仅凭通道第一名让无关页进入编译。
    # 同一页若另有 BM25 命中，仍按正文通道的原始名次参与融合。
    eligible = [[hit for hit in channel if hit.channel != "title_dense" or hit.score >= config.match_title_min_score]
                for channel in channels]
    dropped = sum(map(len, channels)) - sum(map(len, eligible))
    if dropped:
        log_event("ingest.title_filter", min_score=config.match_title_min_score, dropped=dropped)
    merged = merge_candidates(*eligible, limit=sum(map(len, eligible)))
    ranked = rrf_fusion(*eligible, k=config.rrf_k, top_k=len(merged))
    base_limit = min(config.match_candidate_top_k, config.max_match_candidates)
    selected = [hit.page_id for hit in ranked[:base_limit]]
    # RRF 用排名融合。额外名额只看标题余弦分数，BM25 原始分数使用不同尺度。
    extra_ids = [hit.page_id for hit in ranked[base_limit:] if any(
        match.channel == "title_dense" and match.score >= config.match_extra_title_min_score
        for match in merged[hit.page_id]
    )]
    selected.extend(extra_ids[:config.max_match_candidates - base_limit])
    return {page_id: merged[page_id] for page_id in selected}


# 并行执行 Wiki 的 BM25 和 稠密向量检索。
# 按配置RRF融合名次，并同时返回原始通道命中。
# 对指定知识库执行关键词和向量检索，分别返回融合排名和各通道的原始命中。
async def hybrid_search_with_channels(
    scope: Scope, query: str, config: WikiConfig,
) -> tuple[list[RetrievalResult], list[RetrievalResult]]:
    keyword, dense = await asyncio.gather(
        keyword_search(scope, query, config.keyword_top_k),
        dense_search(scope, query, config.dense_top_k),
    )
    #把BM25关键词、dense作为两个channel放入RRF
    ranked = rrf_fusion(keyword, dense, k=config.rrf_k, top_k=config.wiki_top_k)
    return ranked, [*keyword, *dense]


# 同上，Wiki 的 BM25 和稠密向量检索，只返回ranked命中名次列表
# 按配置执行多路页面检索，返回与问题相关的融合排名。
async def hybrid_search(scope: Scope, query: str, config: WikiConfig) -> list[RetrievalResult]:
    ranked, _ = await hybrid_search_with_channels(scope, query, config)
    return ranked
