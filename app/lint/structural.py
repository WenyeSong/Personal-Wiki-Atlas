"""检查 Wiki 页面的必填字段、重复名称、失效链接、原文引用和关系权重。"""

from uuid import uuid4

from app.models import LintIssue, PageMergeProposal, Scope, WikiPage
from app.ingest.identity import composite_section_owner, resolve_parallel_entities
from app.query.citation import get_sources
from app.graph.relations import calculate_weight
from app.storage.wiki_store import identity_names


# 检查页面的规范名称和版本是否有效。
# 发现空名称或小于一的版本时返回错误。
def check_page_schema(page: WikiPage) -> list[LintIssue]:
    if not page.normalized_name or page.version < 1:
        return [LintIssue(
            code="page_schema", message="页面名称或版本无效", page_id=page.page_id, severity="error",
            suggestion="从有效标题重新生成规范名称，并按编译流程生成大于等于 1 的有效版本后重新检查。",
        )]
    return []


# 汇总页面及事实的引用并回查原文。
# 为跨知识库或无法找到的引用生成错误。
async def check_references(scope: Scope, page: WikiPage) -> list[LintIssue]:
    refs = dict.fromkeys([*page.sources, *(ref for fact in page.facts for ref in fact.sources),
                         *(ref for relation in page.relations for ref in relation.sources)])
    # 上游接口 A01（间接）：回查当前知识库范围内的引用。
    found = await get_sources(scope, [ref for ref in refs if ref.kb_id == scope.kb_id])
    return [LintIssue(code="source", message=f"页面引用无效（{ref.doc_id}/{ref.chunk_id}）",
                      page_id=page.page_id, severity="error",
                      suggestion="在当前知识库查找仍能支持相关陈述的原文分片并替换引用。找不到证据时，将陈述标记为待核实。")
            for ref in refs if ref not in found]


# 检查页面中的链接目标，返回无法解析的链接问题。
# 检查页面关系的目标是否存在于允许的页面集合。
# 每条缺少目标的关系都会生成错误。
def check_broken_links(page: WikiPage, allowed_ids: set[str]) -> list[LintIssue]:
    # TODO：待定义 Markdown 页内链接约定后，补充正文死链扫描。
    return [
        LintIssue(
            code="broken_link", message=f"页面关联的目标缺失（{missing_id}）",
            page_id=page.page_id, severity="error",
            suggestion="核对该目标是否已改名或合并。有可验证的后继页面时更新目标，否则复核原文后处理失效关系。",
        )
        for relation in page.relations
        for missing_id in dict.fromkeys((relation.from_page_id, relation.to_page_id)) if missing_id not in allowed_ids
    ]


# 对比页面集合中的重复项，返回疑似重复的巡检问题。
# 按规范名称与页面类型的组合检查重复。
# 同一组合再次出现时记录该页面的问题。
def check_duplicates(pages: list[WikiPage]) -> list[LintIssue]:
    seen: dict[tuple[str, str], str] = {}
    issues = []
    for page in pages:
        key = (page.normalized_name, page.page_type)
        if key in seen:
            issues.append(LintIssue(
                code="duplicate", message="同类型页面名称重复", page_id=page.page_id, related_page_id=seen[key],
                suggestion="核对两页的定义和原文。确认同义后，选定主页面并合并正文、别名、引用和关系。若同名异义，为标题补充区分词。",
            ))
        else:
            seen[key] = page.page_id
    return issues


def check_parallel_entities(pages: list[WikiPage]) -> list[LintIssue]:
    issues = []
    for page in pages:
        if page.page_type != "entity":
            continue
        targets = resolve_parallel_entities(page.title, pages)
        if targets:
            titles = "、".join(target.title for target in targets)
            issues.append(LintIssue(
                code="parallel_entities", message=f"页面标题并列了已存在的独立实体（{titles}）",
                page_id=page.page_id,
                suggestion="核对原文，将属于各主体的事实及共同事实分别归入对应页面，再确认是否清理该组合页。",
            ))
    return issues


# 收集所有关系涉及的页面 ID。
# 为没有出现在任何关系里的页面生成孤立页告警。
def check_orphans(pages: list[WikiPage]) -> list[LintIssue]:
    connected = {pid for page in pages for rel in page.relations for pid in (rel.from_page_id, rel.to_page_id)}
    return [LintIssue(code="orphan", message="孤立页面", page_id=page.page_id,
                      suggestion="查找有原文证据支持的上位概念或相关实体，并补一条有来源的关系。缺乏关联证据时可保留为独立页面。")
            for page in pages if page.page_id not in connected]


# 按关系引用的不同文档数量重新计算权重。
# 存储值与计算值不一致时生成错误。
def check_edge_weights(page: WikiPage) -> list[LintIssue]:
    issues = []
    for relation in page.relations:
        expected = calculate_weight(relation.sources)
        if relation.weight != expected:
            issues.append(LintIssue(
                code="weight", message="关系权重与源文档数不符", page_id=page.page_id, severity="error",
                suggestion=f"核对指向 {relation.to_page_id} 的 {relation.relation_type} 关系证据。"
                           f"按去重后的来源文档数将权重从 {relation.weight} 重算为 {expected}。",
            ))
    return issues


# 检查一组页面中的子主题划分，返回需复核的问题列表。
def check_subtopic_pages(pages: list[WikiPage]) -> list[LintIssue]:
    """识别有唯一主概念的泛化从属主题，提供人工确认的章节归并方案。"""
    linked = {pid for page in pages for edge in page.relations for pid in (edge.from_page_id, edge.to_page_id)}
    issues = []
    for child in pages:
        owner = composite_section_owner(child.title) if child.page_type == "concept" else None
        if not owner:
            continue
        parents = [page for page in pages if page.page_id != child.page_id and page.page_type == "concept"
                   and any(owner in identity_names(name) for name in [page.title, *page.aliases])]
        if len(parents) != 1:
            continue
        parent = parents[0]
        proposal = None
        suggestion = f"将“{child.title}”的正文及原文引用归入“{parent.title}”的子章节，保留旧页面地址。"
        if child.page_id not in linked:
            proposal = PageMergeProposal(proposal_id=uuid4(), page_versions={
                child.page_id: child.version, parent.page_id: parent.version,
            })
        else:
            suggestion += "该从属页已有正式关系，请先复核关系的归属。"
        issues.append(LintIssue(
            code="subtopic", page_id=child.page_id, related_page_id=parent.page_id,
            suggested_primary_page_id=parent.page_id,
            message=f"“{child.title}”可能属于“{parent.title}”的章节主题",
            suggestion=suggestion, merge_proposal=proposal,
        ))
    return issues
