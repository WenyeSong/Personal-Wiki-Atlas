"""根据人工确认的巡检结果合并重复页面，让旧页面链接仍能指向合并后的内容。"""

import re

from app.ingest.identity import composite_section_owner
from app.models import LintMergeRequest, LintMergeResponse, Relation, Scope, WikiPage
from app.query.citation import get_sources
from app.graph.relations import merge_relations
from app.storage.state_store import read_lint_report
from app.storage.wiki_store import (
    MERGED_PAGE_TYPE, MERGE_RELATION, batch_read_pages, identity_names, list_pages, merged_page_target, normalize_name, page_write_lock,
    upsert_existing_pages,
)


class MergeConflict(ValueError):
    """页面或修复方案已变化，须重新确认。"""


# 将关系中指向旧页的起点或终点替换为主页面。
# 排除自环，并复用现有逻辑合并重复关系和证据。
def _rewrite_relations(relations: list[Relation], old_id: str, primary_id: str) -> list[Relation]:
    rewritten = []
    for relation in relations:
        start = primary_id if relation.from_page_id == old_id else relation.from_page_id
        end = primary_id if relation.to_page_id == old_id else relation.to_page_id
        if start != end:
            rewritten.append(relation.model_copy(update={"from_page_id": start, "to_page_id": end}))
    return merge_relations([], rewritten)


# 保留主页面 ID，将两页已有的正文、事实、别名和引用合在一起。
# 重新指向合并后的页面关系，并递增主页面版本。
def _merge_content(primary: WikiPage, other: WikiPage) -> WikiPage:
    content = primary.content.rstrip()
    if content != other.content.rstrip():
        content += "\n\n" + other.content.lstrip()
    facts = {(fact.statement, frozenset(fact.sources)): fact for fact in [*primary.facts, *other.facts]}
    return primary.model_copy(update={
        "content": content,
        "summary": "\n\n".join(dict.fromkeys(summary for summary in (primary.summary, other.summary) if summary)),
        "aliases": list(dict.fromkeys([*primary.aliases, other.title, *other.aliases])),
        "facts": list(facts.values()),
        "sources": list(dict.fromkeys([*primary.sources, *other.sources,
                                       *(ref for fact in facts.values() for ref in fact.sources)])),
        "relations": _rewrite_relations([*primary.relations, *other.relations], other.page_id, primary.page_id),
        "version": primary.version + 1,
    })


def _merge_subtopic_content(primary: WikiPage, other: WikiPage) -> WikiPage:
    """把旧正文置于主页面的从属章节，保留事实与引用，不将子主题当成别名。"""
    lines = other.content.strip().splitlines()
    if lines and re.match(r"^#\s+", lines[0]) and normalize_name(lines[0][2:]) == normalize_name(other.title):
        lines.pop(0)
    fence = None
    shifted = []
    for line in lines:
        marker = re.match(r"^\s*([`~]{3,})", line)
        if marker:
            char = marker[1][0]
            if fence is None:
                fence = char
            elif char == fence:
                fence = None
        elif fence is None:
            heading = re.match(r"^(#{1,6})(\s+.*)$", line)
            if heading:
                # 旧页一级标题已被章节标题取代，其余标题至少位于三级。
                line = "#" * min(6, max(3, len(heading[1]) + 1)) + heading[2]
        shifted.append(line)
    body = "\n".join(shifted).strip()
    content = primary.content.rstrip()
    def heading_key(title: str) -> str:
        return re.sub(r"\s+", "", normalize_name(title))

    existing = next((match for match in re.finditer(r"(?m)^##[ \t]+(.+)$", content)
                     if heading_key(match[1]) == heading_key(other.title)), None)
    if body and body not in content:
        if existing:
            following = re.search(r"(?m)^#{1,2}[ \t]+", content[existing.end():])
            end = existing.end() + following.start() if following else len(content)
            content = content[:end].rstrip() + "\n\n" + body + "\n\n" + content[end:].lstrip()
        else:
            content += f"\n\n## {other.title}\n\n{body}"
    merged = _merge_content(primary, other)
    return merged.model_copy(update={
        "content": content.rstrip(), "summary": primary.summary, "aliases": primary.aliases,
        "relations": primary.relations,
    })


# 根据知识库和确认请求执行已保存的合并方案，返回合并状态以及主页面和归档页面 ID。
# 根据人工提交的报告和方案 ID 加载待合并的页面。
# 通过版本和引用检查后，保存主页面、受影响的关系及旧页归档。
async def apply_page_merge(scope: Scope, request: LintMergeRequest) -> LintMergeResponse:
    report = await read_lint_report(scope, request.report_id)
    issue = next((item for item in report.issues if item.merge_proposal
                  and item.merge_proposal.proposal_id == request.proposal_id), None) if report else None
    if issue is None or issue.code not in {"duplicate", "subtopic"} or not issue.merge_proposal:
        raise LookupError("当前知识库内没有此合并方案")

    # 人工可以改选主页面，选择范围限于巡检方案记录的两页。
    pair = issue.merge_proposal.page_versions
    primary_id = request.primary_page_id or issue.suggested_primary_page_id
    if len(pair) != 2 or primary_id not in pair:
        raise MergeConflict("主页面必须是巡检方案中的两页之一")
    if issue.code == "subtopic" and primary_id != issue.suggested_primary_page_id:
        raise MergeConflict("章节归并必须以已确认的上位概念为主页面")
    old_id = next(page_id for page_id in pair if page_id != primary_id)

    # 与 Ingest 的页面写入共用进程内写锁，在锁内重新读取当前版本。同一个后端进程里，一方正在写，另一方等。
    async with page_write_lock:
        pages_by_id = await batch_read_pages(scope, list(pair))
        primary, other = pages_by_id.get(primary_id), pages_by_id.get(old_id)
        if primary is None or other is None:
            raise MergeConflict("页面已不存在，请重新巡检")
        # 已经完成同方向的合并时返回现有结果，避免重复拼接正文。
        if primary.page_type != MERGED_PAGE_TYPE and merged_page_target(other) == primary_id:
            return LintMergeResponse(status="already_merged", primary_page_id=primary_id, merged_page_id=old_id)
        if any(page.page_type == MERGED_PAGE_TYPE or page.version != pair[page.page_id]
               for page in (primary, other)):
            raise MergeConflict("页面已变更，请重新巡检后确认")
        all_pages = await list_pages(scope)
        if issue.code == "subtopic":
            owner = composite_section_owner(other.title)
            if primary.page_type != "concept" or other.page_type != "concept" or not owner or not any(
                owner in identity_names(name) for name in [primary.title, *primary.aliases]
            ):
                raise MergeConflict("章节归属已变化，请重新巡检")
            if any(old_id in (edge.from_page_id, edge.to_page_id) for page in all_pages for edge in page.relations):
                raise MergeConflict("从属页面存在正式关系，请先复核关系归属")
            merged = _merge_subtopic_content(primary, other)
        else:
            merged = _merge_content(primary, other)
        # 上游接口 A01（间接）：确认两页保留的原文引用仍可回查。
        if any(ref.kb_id != scope.kb_id for ref in merged.sources) or (
            set(await get_sources(scope, merged.sources)) != set(merged.sources)
        ):
            raise MergeConflict("存在失效或超出范围的引用，请修复引用后再合并")
        # 同步更新其他活动页面中涉及旧页的关系，使其指向主页面。
        changed = [merged]
        for page in all_pages:
            if page.page_id not in pair and any(old_id in (rel.from_page_id, rel.to_page_id) for rel in page.relations):
                changed.append(page.model_copy(update={
                    "relations": _rewrite_relations(page.relations, old_id, primary_id),
                    "version": page.version + 1,
                }))
        # 原页面保留正文和引用，旧地址可以找到主页面。
        redirect = Relation(from_page_id=old_id, to_page_id=primary_id, relation_type=MERGE_RELATION,
                            reason="按人工确认的巡检方案合并至主页面")
        changed.append(other.model_copy(update={
            "page_type": MERGED_PAGE_TYPE,
            "relations": [*other.relations, redirect],
            "version": other.version + 1,
        }))
        await upsert_existing_pages(scope, changed)
    return LintMergeResponse(status="merged", primary_page_id=primary_id, merged_page_id=old_id)
