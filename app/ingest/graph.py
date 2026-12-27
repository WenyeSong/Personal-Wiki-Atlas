"""为新编译的 Wiki 页面查找相关页面，生成页面之间的关系，并校验每条关系的原文依据。"""

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import combinations, zip_longest
from typing import Literal
from uuid import uuid4

import httpx
from pydantic import BaseModel, Field, StrictBool, ValidationError

from app.clients.knowledge_client import KnowledgeError
from app.clients.llm_client import CHAT_TEMPLATE_RESERVE, INPUT_TOKEN_LIMIT, LLMResponseError, call_llm
from app.models import Chunk, LintIssue, NonEmpty, PageMergeProposal, Relation, Scope, SourceRef, WikiPage
from app.query.citation import get_sources
from app.graph.relations import (
    ASYMMETRIC_TYPES, RELATION_TYPES, calculate_weight, canonical_relation, merge_relations, relation_catalog, relation_key,
)
from app.retrieval.dense import title_neighbors
from app.retrieval.keyword import summary_keyword_search
from app.storage.wiki_store import (
    MERGED_PAGE_TYPE, batch_read_pages, identity_names, is_constituent_name, normalize_name, page_entity_names,
    read_title_vectors,
)
from app.utils.logger import log_event
from app.utils.prompt_context import context_json, evidence_context
from app.utils.performance import token_stage
from app.utils.prompt_loader import load_prompt
from app.wiki_config import get_wiki_config


def _mention_index(pages: Sequence[WikiPage], known: dict[str, str] | None = None):
    """只匹配当前范围内明确且无歧义的名称，用作关系候选线索。"""
    owners = defaultdict(set)
    for name, page_id in (known or {}).items():
        owners[name].add(page_id)
    for page in pages:
        for name in [page.title, *page.aliases]:
            if not is_constituent_name(page.title, [name]):
                for variant in identity_names(name):
                    owners[variant].add(page.page_id)
    unique = {name: next(iter(ids)) for name, ids in owners.items()
              if len(ids) == 1 and len(name) >= (3 if name.isascii() else 2)}
    if not unique:
        return lambda text: set()
    terms = []
    for name in sorted(unique, key=lambda value: (-len(value), value)):
        start = r"(?<![a-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
        end = r"(?![a-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
        terms.append(start + re.escape(name) + end)
    pattern = re.compile("|".join(terms))

    def mentions(text: str) -> set[str]:
        return {unique[match[0]] for match in pattern.finditer(normalize_name(text))}

    return mentions


async def _source_candidate_ids(scope: Scope, pages: list[WikiPage], chunks: Sequence[Chunk]) -> list[str]:
    """补召回与待发布对象在原文中共同出现的已有页面。仅作为模型审阅候选。"""
    if not chunks:
        return []
    known = await page_entity_names(scope)
    mentions = _mention_index(pages, known)
    staged = {page.page_id for page in pages}
    counts = Counter()
    categories = Counter()
    for chunk in chunks:
        ids = mentions(chunk.content)
        if ids & staged:
            counts.update(ids - staged)
            for sentence in re.split(r"[。！？；\n]+", chunk.content):
                if _CATEGORY_CLUE.search(sentence):
                    sentence_ids = mentions(sentence)
                    if sentence_ids & staged:
                        categories.update(sentence_ids - staged)
    return sorted(counts, key=lambda pid: (-categories[pid], -counts[pid], pid))


# 明确类别表述优先送给模型审阅，但不直接据此生成关系。
_CATEGORY_CLUE = re.compile(r"同属|同为|均属于|均为|都是|同类|[㐀-鿿]{1,12}类[㐀-鿿]{1,8}(?:[，。；、\s]|$)")


def _rank_relation_evidence(
    pages: list[WikiPage], candidates: list[WikiPage], chunks: list[Chunk],
) -> list[Chunk]:
    """优先覆盖不同待发布对象的候选关系，避免少数高频对象挤占证据预算。"""
    staged = {page.page_id for page in pages}
    mentions = _mention_index([*pages, *candidates])

    def pairs(ids: set[str]) -> set[tuple[str, str]]:
        return {pair for pair in combinations(sorted(ids), 2) if staged.intersection(pair)}

    pending = []
    for chunk in chunks:
        ids = mentions(chunk.content)
        all_pairs = pairs(ids)
        category_pairs = set()
        for sentence in re.split(r"[。！？；\n]+", chunk.content):
            if _CATEGORY_CLUE.search(sentence):
                category_pairs.update(pairs(mentions(sentence)))
        pending.append((chunk, ids, all_pairs, category_pairs))
    covered_pages = set()
    covered_pairs = set()
    covered_categories = set()
    ranked = []
    while pending:
        index = max(range(len(pending)), key=lambda i: (
            len(pending[i][3] - covered_categories),
            len((pending[i][1] & staged) - covered_pages) if pending[i][2] else 0,
            len(pending[i][2] - covered_pairs),
            len(pending[i][1]),
        ))
        chunk, ids, all_pairs, category_pairs = pending[index]
        if not (category_pairs - covered_categories or all_pairs - covered_pairs):
            # 已覆盖全部能找到的页面对，余下按提及数量排序即可。
            ranked.extend(item[0] for item in sorted(pending, key=lambda item: -len(item[1])))
            break
        pending.pop(index)
        ranked.append(chunk)
        if all_pairs:
            covered_pages.update(ids & staged)
        covered_pairs.update(all_pairs)
        covered_categories.update(category_pairs)
    return ranked


# 从当前页面和检索命中中筛选可能关联的目标，返回待判断关系的候选页面。
# 并行用待发布页面的标题检索相关页面。
# 排除待发布页面后对其余命中去重，再限量读取正文。
async def select_candidate_pages(
    scope: Scope, pages: list[WikiPage], compiled_candidate_ids: Sequence[str] = (),
    lookup_page_ids: Sequence[str] = (),
    nearby_matches: dict[tuple[str, str], float] | None = None,
    current_chunks: Sequence[Chunk] = (),
) -> list[WikiPage]:
    config = get_wiki_config()
    if not pages:
        return []
    staged_ids = {page.page_id for page in pages}
    # 精确名称命中时仍复查相似标题和摘要。已存的标题向量可直接复用。
    extra_groups = []
    near_groups = []
    scores = {}
    lookup_ids = set(lookup_page_ids)
    review_ids = [page.page_id for page in pages if page.version > 1 or page.page_id in lookup_ids]
    if config.enable_title_dense_match and review_ids:
        vectors = await read_title_vectors(scope, review_ids)
        for page in pages:
            vector = vectors.get(page.page_id)
            if vector is None:
                continue
            hits = await title_neighbors(scope, vector, {page.page_id}, config.title_match_top_k)
            high = [hit for hit in hits if hit.page_id != page.page_id
                    and hit.score >= config.match_extra_title_min_score]
            near_groups.append([hit.page_id for hit in high if hit.page_id not in staged_ids])
            for hit in high:
                if (hit.page_id, page.page_id) not in scores:
                    scores[page.page_id, hit.page_id] = hit.score
            log_event("ingest.relation_title_review", page_id=page.page_id, title=page.title,
                      min_score=config.match_extra_title_min_score,
                      candidates=[{"page_id": hit.page_id, "score": round(hit.score, 4)} for hit in high])
    if config.enable_summary_bm25_match:
        for page in pages:
            if page.page_id not in lookup_ids:
                continue
            try:
                hits = await summary_keyword_search(scope, page.title, config.summary_match_top_k)
            except httpx.HTTPError as exc:
                log_event("ingest.relation_lookup_error", page_id=page.page_id, error_type=type(exc).__name__)
                continue
            extra_groups.append([hit.page_id for hit in hits if hit.page_id not in staged_ids])

    # 补查与原召回按排名交替保留，避免原有候选填满名额。
    existing_ids = list(dict.fromkeys(
        pid for page in pages for edge in page.relations for pid in (edge.from_page_id, edge.to_page_id)
        if pid not in staged_ids
    ))
    source_ids = await _source_candidate_ids(scope, pages, current_chunks)
    if source_ids:
        log_event("ingest.relation_source_candidates", candidates=len(source_ids))
    groups = [source_ids, existing_ids, list(compiled_candidate_ids), *extra_groups]
    # 高标题相似度候选优先保留，不受归属召回 Top 3 或普通 BM25 排名挤占。
    near_ids = [pid for row in zip_longest(*near_groups) for pid in row if pid]
    other_ids = [pid for row in zip_longest(*groups) for pid in row if pid and pid not in staged_ids]
    related_ids = dict.fromkeys([*near_ids, *other_ids])
    selected = await batch_read_pages(scope, list(related_ids)[:config.relation_max_candidates])
    result = [selected[page_id] for page_id in related_ids
              if page_id in selected and selected[page_id].page_type != MERGED_PAGE_TYPE]
    if nearby_matches is not None:
        valid_ids = staged_ids | {page.page_id for page in result}
        nearby_matches.update({pair: score for pair, score in scores.items() if pair[1] in valid_ids})
    return result


async def collect_relation_evidence(
    scope: Scope, pages: list[WikiPage], candidates: list[WikiPage], chunks: list[Chunk],
) -> list[Chunk]:
    """回查候选和待发布页面的历史来源，保留已授权且实际存在的原文。"""
    if len(pages) + len(candidates) < 2:
        return chunks
    config = get_wiki_config()
    current = {chunk.source_ref: chunk for chunk in chunks}
    groups = [list(dict.fromkeys([*(ref for edge in page.relations for ref in edge.sources), *page.sources]))
              for page in [*candidates, *pages]]
    selected: dict[SourceRef, None] = {}
    documents: set[str] = set()
    for row in zip_longest(*groups):
        for ref in row:
            if ref is None or ref in current or ref in selected or ref.kb_id != scope.kb_id:
                continue
            if ref.doc_id not in documents and len(documents) >= config.relation_history_max_docs:
                continue
            selected[ref] = None
            documents.add(ref.doc_id)
            if len(selected) >= config.relation_history_max_chunks:
                break
        if len(selected) >= config.relation_history_max_chunks:
            break
    if not selected:
        return chunks
    try:
        found = await get_sources(scope, list(selected))
    except (httpx.HTTPError, KnowledgeError) as exc:
        log_event("ingest.relation_history_error", error_type=type(exc).__name__)
        return chunks
    history = [found[ref] for ref in selected if ref in found and found[ref].source_ref == ref]
    log_event("ingest.relation_history", documents=len(documents), requested=len(selected), verified=len(history))
    return [*chunks, *history]


class RelationProposal(Relation):
    """模型对是否值得展示的判断，仅用于筛选本轮候选关系。"""

    important: StrictBool = False


class TitleReview(BaseModel):
    page_id: NonEmpty
    related_page_id: NonEmpty
    decision: Literal["duplicate", "related", "distinct", "insufficient_evidence"]
    reason: NonEmpty
    primary_page_id: NonEmpty | None = None
    sources: list[SourceRef] = Field(default_factory=list)


def _title_reviews(result: dict, pairs: set[tuple[str, str]], refs: set[SourceRef]) -> dict[tuple[str, str], TitleReview]:
    reviews = {}
    rows = result.get("title_reviews")
    if not isinstance(rows, list):
        return reviews
    for row in rows:
        try:
            review = TitleReview.model_validate(row)
        except ValidationError:
            continue
        pair = (review.page_id, review.related_page_id)
        if pair not in pairs or set(review.sources) - refs:
            continue
        if review.decision == "duplicate" and (not review.sources or review.primary_page_id not in pair):
            continue
        reviews[pair] = review
    return reviews


# 根据页面、候选对象和原文证据判断页面间的联系，返回关系列表。
# 把页面和原文按预算交给模型生成关系。
# 校验关系起点、候选目标及模型可见的证据。
async def build_relations(
    pages: list[WikiPage], candidates: list[WikiPage], chunks: list[Chunk],
    rejected_existing: set[tuple[str, str, str]] | None = None,
    nearby_matches: dict[tuple[str, str], float] | None = None,
    duplicate_issues: list[LintIssue] | None = None,
) -> list[Relation]:
    """输入待发布与相关页面及原文，输出至少一端为待发布页面的标准方向关系。"""
    if not pages or len(pages) + len(candidates) < 2 or not chunks:
        return []
    scope = (pages[0].user_id, pages[0].kb_id)
    if any((page.user_id, page.kb_id) != scope for page in [*pages, *candidates]) or any(
        chunk.kb_id != scope[1] for chunk in chunks
    ):
        raise PermissionError("页面或关系证据超出当前知识库范围")
    system = load_prompt("relations.md") + "\n\n# 关系目录\n" + relation_catalog()
    config = get_wiki_config()
    staged = [{"page_id": page.page_id, "title": page.title} for page in pages]
    staged_ids = {page.page_id for page in pages}
    budget = min(config.relation_input_max_bytes, INPUT_TOKEN_LIMIT) - CHAT_TEMPLATE_RESERVE - len(system.encode())
    # 用标题和摘要判断关系线索，避免把归属编译中的长正文再次提交。
    def compact_page(page: WikiPage) -> dict:
        return {"page_id": page.page_id, "title": page.title, "page_type": page.page_type,
                "content": page.summary or page.content}

    # 优先照顾不同页面对的关系证据，尤其是原文中的明确共同类别。
    ordered_chunks = _rank_relation_evidence(pages, candidates, chunks)
    # 先给页面简介独立留出一半预算，剩余空间再放经过排序的原文 Chunk。
    # 这样不会因前面的几个长 Chunk 消耗预算而遗漏后面的候选页面。
    page_budget = budget // 2
    item_limit = max(256, min(2000, page_budget // max(1, len(pages) + len(candidates) + 1)))
    payload = evidence_context(
        {"writable_pages": staged}, budget=page_budget, item_limit=item_limit,
        staged_pages=[compact_page(page) for page in pages],
        related_pages=[compact_page(page) for page in candidates],
        similar_titles=[{"page_id": start, "related_page_id": end, "score": round(score, 4)}
                        for (start, end), score in (nearby_matches or {}).items()],
    )
    allowed_targets = staged_ids | {item["page_id"] for item in payload["related_pages"]}
    payload["similar_titles"] = [item for item in payload["similar_titles"]
                                 if item["page_id"] in staged_ids and item["related_page_id"] in allowed_targets]
    review_pairs = {(item["page_id"], item["related_page_id"]) for item in payload["similar_titles"]}
    for pair in (nearby_matches or {}).keys() - review_pairs:
        log_event("ingest.relation_title_review_result", page_id=pair[0], related_page_id=pair[1],
                  decision="context_budget_excluded")
    existing = merge_relations([], [
        edge for page in [*pages, *candidates] for edge in page.relations
        if {edge.from_page_id, edge.to_page_id} <= allowed_targets
        and {edge.from_page_id, edge.to_page_id} & staged_ids and edge.sources
    ])
    existing_rows = [{"review_id": str(index), **edge.model_dump(mode="json", exclude={"reason", "weight"})}
                     for index, edge in enumerate(existing, 1)]
    payload = evidence_context(payload, budget=budget, existing_relations=existing_rows,
                               chunks=[chunk.model_dump(mode="json", exclude={"chart"}) for chunk in ordered_chunks])
    shown_refs = {
        SourceRef(kb_id=item["kb_id"], doc_id=item["doc_id"], chunk_id=item["chunk_id"])
        for item in payload["chunks"]
    }
    full_refs = {SourceRef(kb_id=item["kb_id"], doc_id=item["doc_id"], chunk_id=item["chunk_id"])
                 for item in payload["chunks"] if not item.get("truncated")}
    # 只有旧关系的全部证据实际完整进入本轮上下文，才能请求模型复核并撤销它。
    payload["existing_relations"] = [row for row in payload["existing_relations"]
                                    if set(existing[int(row["review_id"]) - 1].sources) <= full_refs]
    if not shown_refs or len(allowed_targets) < 2:
        return []
    log_event("ingest.relation_context", writable_pages=len(staged_ids),
              related_pages=len(payload["related_pages"]), source_chunks=len(shown_refs))
    # 模型接口 Chat Completions：根据页面和证据生成关系。
    try:
        with token_stage("relations"):
            result = await call_llm(system, context_json(payload), max_output_tokens=config.compile_output_max_tokens,
                                    enable_thinking=config.ingest_llm_enable_thinking,
                                    reasoning_effort=config.ingest_llm_reasoning_effort, array_result_key="relations")
    except LLMResponseError as exc:
        log_event("ingest.relation_rejected", reason=str(exc))
        return []
    if not isinstance(result.get("relations"), list):
        log_event("ingest.relation_rejected", reason="模型关系输出缺少有效的 relations 数组")
        return []
    reviews = _title_reviews(result, review_pairs, full_refs)
    missing = review_pairs - reviews.keys()
    if missing:
        # 只提交未复核的页面对及此前已展示的原文，不重复生成全图的关系。
        review_ids = {page_id for pair in missing for page_id in pair}
        # 依据两端页面的名称及原文来源筛选复核证据；没有命中时保留原来全部证据。
        review_pages = [page for page in [*pages, *candidates] if page.page_id in review_ids]
        review_names = [name.casefold() for page in review_pages for name in [page.title, *page.aliases] if name.strip()]
        review_refs = {ref for page in review_pages for ref in page.sources}
        retry_chunks = [row for row in payload["chunks"] if (
            SourceRef(kb_id=row["kb_id"], doc_id=row["doc_id"], chunk_id=row["chunk_id"]) in review_refs
            or any(name in row["content"].casefold() for name in review_names)
        )] or payload["chunks"]
        retry_refs = {SourceRef(kb_id=row["kb_id"], doc_id=row["doc_id"], chunk_id=row["chunk_id"])
                      for row in retry_chunks}
        retry_payload = {
            **payload,
            "chunks": retry_chunks,
            "similar_titles": [item for item in payload["similar_titles"]
                               if (item["page_id"], item["related_page_id"]) in missing],
            "writable_pages": [item for item in payload["writable_pages"] if item["page_id"] in review_ids],
            "staged_pages": [item for item in payload["staged_pages"] if item["page_id"] in review_ids],
            "related_pages": [item for item in payload["related_pages"] if item["page_id"] in review_ids],
            "existing_relations": [row for row in payload["existing_relations"]
                                   if (row["from_page_id"], row["to_page_id"]) in missing
                                   or (row["to_page_id"], row["from_page_id"]) in missing],
        }
        retry_system = system + (
            "\n\n本轮仅复核 similar_titles 中列出的页面对。"
            "必须返回 JSON 对象及 title_reviews 数组，每个页面对恰好一条复核结论。"
            "只有为证明该页面对为 related 时才补充该页面对的 relations；不要重做其他关系。"
        )
        try:
            with token_stage("relation_review"):
                retry = await call_llm(retry_system, context_json(retry_payload),
                                       max_output_tokens=min(config.compile_output_max_tokens, max(1200, 800 * len(missing))),
                                       enable_thinking=config.ingest_llm_enable_thinking,
                                       reasoning_effort=config.ingest_llm_reasoning_effort, array_result_key="relations")
            reviews.update(_title_reviews(retry, missing, full_refs & retry_refs))
            if isinstance(retry.get("relations"), list):
                for row in retry["relations"]:
                    try:
                        proposal = RelationProposal.model_validate(row)
                    except ValidationError:
                        continue
                    pair = (proposal.from_page_id, proposal.to_page_id)
                    if (pair in missing or pair[::-1] in missing) and set(proposal.sources) <= retry_refs:
                        result["relations"].append(row)
        except (LLMResponseError, httpx.HTTPError) as exc:
            log_event("ingest.relation_title_review_error", reason=str(exc), count=len(missing))
    valid = []
    for index, row in enumerate(result["relations"], 1):
        try:
            proposal = RelationProposal.model_validate(row)
        except ValidationError:
            log_event("ingest.relation_rejected", relation_index=index, reason="关系字段格式无效")
            continue
        if not proposal.important:
            continue
        # 单条模型关系无效时只丢弃该关系，页面和其他有据可查的关系继续发布。
        relation = Relation.model_validate(proposal.model_dump(exclude={"important"}))
        try:
            if not {relation.from_page_id, relation.to_page_id} & staged_ids:
                raise ValueError("关系至少一端必须是待发布页面")
            valid.extend(validate_relations([relation], allowed_targets, shown_refs))
        except ValueError as exc:
            log_event("ingest.relation_rejected", relation_index=index,
                      from_page_id=relation.from_page_id, to_page_id=relation.to_page_id,
                      relation_type=relation.relation_type, reason=str(exc))
    valid = merge_relations([], valid)
    keys = {relation_key(edge) for edge in valid}
    conflicts = {(start, end, kind) for start, end, kind in keys
                 if kind in ASYMMETRIC_TYPES and (end, start, kind) in keys}
    if conflicts:
        log_event("ingest.relation_rejected", reason="模型对单向关系输出了矛盾方向", count=len(conflicts))
        valid = [edge for edge in valid if relation_key(edge) not in conflicts]
    known = {page.page_id: page for page in [*candidates, *pages]}
    related_pairs = {frozenset((edge.from_page_id, edge.to_page_id)) for edge in [*existing, *valid]}
    duplicate_pairs = set()
    for pair in sorted(review_pairs):
        review = reviews.get(pair)
        if review is None:
            log_event("ingest.relation_title_review_result", page_id=pair[0], related_page_id=pair[1],
                      decision="unreviewed")
            continue
        decision = review.decision
        if decision == "related" and frozenset(pair) not in related_pairs:
            decision = "relation_unverified"
        log_event("ingest.relation_title_review_result", page_id=pair[0], related_page_id=pair[1],
                  decision=decision, reason=review.reason)
        if review.decision != "duplicate" or duplicate_issues is None:
            continue
        duplicate_pairs.add(frozenset(pair))
        duplicate_issues.append(LintIssue(
            code="duplicate", message=f"相似标题复核：{known[pair[0]].title} 与 {known[pair[1]].title} 可能是同一对象",
            page_id=pair[0], related_page_id=pair[1], suggested_primary_page_id=review.primary_page_id,
            suggestion=review.reason + "；依据：" + "、".join(f"{ref.doc_id}/{ref.chunk_id}" for ref in review.sources),
            merge_proposal=PageMergeProposal(proposal_id=uuid4(),
                                             page_versions={pid: known[pid].version for pid in pair}),
        ))
    if duplicate_pairs:
        valid = [edge for edge in valid if frozenset((edge.from_page_id, edge.to_page_id)) not in duplicate_pairs]
    if rejected_existing is not None and isinstance(result.get("rejected_relations"), list):
        review_keys = {row["review_id"]: relation_key(existing[int(row["review_id"]) - 1])
                       for row in payload["existing_relations"]}
        for row in result["rejected_relations"]:
            if not isinstance(row, dict) or not isinstance(row.get("review_id"), str):
                continue
            key = review_keys.get(row["review_id"])
            reason = row.get("reason")
            if key and key not in keys and isinstance(reason, str) and reason.strip():
                rejected_existing.add(key)
                log_event("ingest.relation_rejected", relation_type=key[2], from_page_id=key[0],
                          to_page_id=key[1], reason=reason)
    return valid


# 检查关系两端和引用是否都在允许范围内。
# 拒绝自环或缺乏证据的关系，并重新计算有效关系的权重。
def validate_relations(relations: list[Relation], page_ids: set[str], refs: set[SourceRef]) -> list[Relation]:
    valid = []
    for relation in relations:
        relation = canonical_relation(relation)
        if relation.relation_type not in RELATION_TYPES:
            raise ValueError("关系类型不在目录中")
        if relation.from_page_id == relation.to_page_id:
            raise ValueError("关系包含自环")
        if {relation.from_page_id, relation.to_page_id} - page_ids:
            raise ValueError("关系包含未提供的页面 ID")
        if not relation.sources or set(relation.sources) - refs:
            raise ValueError("关系缺少合法证据，或引用未展示的原文 Chunk")
        valid.append(relation.model_copy(update={"weight": calculate_weight(relation.sources)}))
    return merge_relations([], valid)


# 将关系写入待编译页面及关联页面，分别返回更新后的两组页面。
def prepare_relation_pages(
    pages: list[WikiPage], candidates: list[WikiPage], relations: list[Relation],
    rejected_existing: set[tuple[str, str, str]] | None = None,
) -> tuple[list[WikiPage], list[WikiPage]]:
    """将本轮涉及的关系统一存放在标准起点页，同时合并两端的历史重复边。"""
    staged_ids = {page.page_id for page in pages}
    known = {page.page_id: page for page in [*candidates, *pages]}
    by_owner = {page_id: [] for page_id in known}
    new = {relation_key(edge): edge for edge in merge_relations([], relations)}
    rejected = (rejected_existing or set()) - new.keys()
    existing = []
    for page_id, page in known.items():
        for edge in page.relations:
            canonical = canonical_relation(edge)
            endpoints = {canonical.from_page_id, canonical.to_page_id}
            if page_id not in endpoints or not endpoints <= known.keys() or not endpoints & staged_ids:
                by_owner[page_id].append(edge)
                continue
            if relation_key(canonical) in rejected:
                continue
            if canonical.relation_type not in RELATION_TYPES:
                by_owner[page_id].append(edge)
                continue
            # 同一证据得到明确的相反方向时，纠正历史单向关系。
            corrected = new.get((canonical.to_page_id, canonical.from_page_id, canonical.relation_type))
            if (canonical.relation_type in ASYMMETRIC_TYPES and corrected
                    and set(canonical.sources) <= set(corrected.sources)):
                continue
            existing.append(canonical)
    for edge in merge_relations(existing, list(new.values())):
        by_owner[edge.from_page_id].append(edge)
    updated = [page.model_copy(update={"relations": by_owner[page.page_id]}) for page in pages]
    related_updates = [
        page.model_copy(update={"relations": by_owner[page.page_id], "version": page.version + 1})
        for page in candidates if page.page_id not in staged_ids and page.relations != by_owner[page.page_id]
    ]
    return updated, related_updates
