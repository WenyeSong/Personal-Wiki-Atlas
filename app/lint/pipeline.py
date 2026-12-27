"""对待发布页面执行轻量检查，或对已发布的全部页面执行巡检并保存报告。

全量巡检可按配置增加语义检查。
"""

from uuid import uuid4

from app.clients.knowledge_client import get_kb_config
from app.lint.semantic import check_semantics, find_duplicate_candidates
from app.lint.structural import (
    check_broken_links, check_duplicates, check_edge_weights, check_orphans,
    check_page_schema, check_parallel_entities, check_references, check_subtopic_pages,
)
from app.models import LintIssue, LintReport, Scope, WikiPage
from app.query.citation import get_sources
from app.storage.state_store import save_lint_report
from app.storage.wiki_store import list_pages
from app.wiki_config import get_wiki_config


# 将检查发现的问题封装为巡检报告。
# 调用方可直接使用报告中的问题列表。
def generate_report(issues: list[LintIssue]) -> LintReport:
    return LintReport(issues=issues)


# 在当前页面集合中检查名称重复。
# 逐页汇总结构、链接、权重和引用问题。
async def _inspect_pages(
    scope: Scope, pages: list[WikiPage], current: dict[str, WikiPage],
) -> list[LintIssue]:
    issues = check_duplicates(list(current.values()))
    issues.extend(check_parallel_entities(list(current.values())))
    for page in pages:
        issues.extend(check_page_schema(page))
        issues.extend(check_broken_links(page, set(current)))
        issues.extend(check_edge_weights(page))
        # 上游接口 A01（间接）：回查该页面及其事实的引用。
        issues.extend(await check_references(scope, page))
    return issues


# 合并已发布页面和待发布页面，生成发布前可见的页面集合。
# 对待发布页面运行结构检查并返回报告。
# 对指定知识库的一组页面执行轻量检查，返回汇总的问题报告。
async def light_lint(scope: Scope, pages: list[WikiPage]) -> LintReport:
    current = {page.page_id: page for page in await list_pages(scope)}
    current.update({page.page_id: page for page in pages})
    # 上游接口 A01（间接）：发布前结构检查按引用回查原文。
    return generate_report(await _inspect_pages(scope, pages, current))


# 巡检当前知识库中的全部页面，并检查孤立页面。
# 按开关追加语义检查，再保存并返回报告。
# 检查指定用户知识库的页面结构，按开关追加语义检查，返回巡检报告。
async def full_lint(user_id: str, kb_id: str, enable_semantic: bool = False) -> LintReport:
    scope = Scope(user_id=user_id, kb_id=kb_id)
    # 上游接口 A04：全量巡检开始时检查知识库范围。
    await get_kb_config(scope)
    pages = await list_pages(scope)
    # 上游接口 A01（间接）：全量结构检查按引用回查原文。
    issues = await _inspect_pages(scope, pages, {page.page_id: page for page in pages})
    issues.extend(check_orphans(pages))
    issues.extend(check_subtopic_pages(pages))

    #语义检查：
    if enable_semantic:
        top_k = get_wiki_config().source_top_k
        for page in pages:
            # 找相似页面，BM25 + 稠密向量融合检索
            candidates = await find_duplicate_candidates(scope, page)
            refs = dict.fromkeys(ref for item in [page, *candidates] for ref in item.sources if ref.kb_id == scope.kb_id)
            # 上游接口 A01（间接）：为语义检查读取页面和候选页面的引用原文。
            chunks = await get_sources(scope, list(refs)[:top_k])
            # LLM查语义，模型接口 Chat Completions（间接）
            issues.extend(await check_semantics(page, candidates, list(chunks.values())))
    report = generate_report(issues)
    # 全量巡检使用独立报告 ID，人工执行时可定位到原始方案。
    report.report_id = uuid4()
    await save_lint_report(scope, report)
    return report
