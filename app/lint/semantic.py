"""查找内容相似的 Wiki 页面，调用语言模型对照原文检查页面事实和关系的质量。"""

from uuid import uuid4

from pydantic import TypeAdapter

from app.clients.llm_client import call_llm
from app.models import Chunk, LintIssue, PageMergeProposal, Scope, WikiPage
from app.retrieval.fusion import hybrid_search
from app.storage.wiki_store import batch_read_pages
from app.utils.prompt_context import chunk_context, context_json, evidence_context, page_context
from app.utils.prompt_loader import load_prompt
from app.wiki_config import get_wiki_config


# 用页面标题执行混合检索以查找相似页面。
# 排除待检查页面自身后批量读取候选正文。
async def find_duplicate_candidates(scope: Scope, page: WikiPage) -> list[WikiPage]:
    hits = await hybrid_search(scope, page.title, get_wiki_config())
    candidates = await batch_read_pages(scope, [hit.page_id for hit in hits if hit.page_id != page.page_id])
    return list(candidates.values())


# 对照候选页面和原文片段检查目标页，返回发现的语义问题。
# LLM检查wiki语义：用当前范围内的页面和原文，组织LLM巡检输入。
async def check_semantics(page: WikiPage, candidates: list[WikiPage], chunks: list[Chunk]) -> list[LintIssue]:
    """lint.md 输入页面、候选页面及原文，只返回问题和修复建议。"""
    if any((item.user_id, item.kb_id) != (page.user_id, page.kb_id) for item in candidates) or any(
        chunk.kb_id != page.kb_id for chunk in chunks
    ):
        raise PermissionError("语义巡检证据超出当前访问范围")
    config = get_wiki_config()
    system = load_prompt("lint.md")
    payload = evidence_context(
        {"target_page_id": page.page_id}, budget=config.context_max_tokens - len(system.encode()) - 128,
        page=[page_context(page)],
        chunks=[chunk_context(chunk) for chunk in chunks],
        candidates=[page_context(item) for item in candidates],
    )
    if not payload["page"]:
        raise ValueError("待巡检页面超出模型输入预算")
    # 模型接口 Chat Completions：检查页面、候选和原文证据。
    result = await call_llm(system, context_json(payload), max_output_tokens=config.compile_output_max_tokens)
    issues = TypeAdapter(list[LintIssue]).validate_python(result["issues"])
    visible_candidate_ids = {item["page_id"] for item in payload["candidates"]} - {page.page_id}
    candidate_versions = {item.page_id: item.version for item in candidates}
    checked = []
    for issue in issues:
        if issue.page_id not in (None, page.page_id):
            raise ValueError("语义巡检结果引用了其他页面")
        if issue.related_page_id is not None and issue.related_page_id not in visible_candidate_ids:
            raise ValueError("语义巡检建议引用了未展示的候选页面")
        if issue.suggested_primary_page_id is not None and (
            issue.code != "duplicate" or issue.related_page_id is None
            or issue.suggested_primary_page_id not in {page.page_id, issue.related_page_id}
        ):
            raise ValueError("语义巡检建议的主页面不属于重复候选对")
        # 模型判断两页同义并建议主页面后，由后端生成方案 ID 和页面版本快照。
        # 这些版本供人工确认时校验，巡检本身只将方案写入报告。
        proposal = None
        if issue.code == "duplicate" and issue.related_page_id and issue.suggested_primary_page_id:
            proposal = PageMergeProposal(
                proposal_id=uuid4(), page_versions={page.page_id: page.version,
                                                     issue.related_page_id: candidate_versions[issue.related_page_id]},
            )
        checked.append(issue.model_copy(update={
            "page_id": page.page_id,
            "suggestion": issue.suggestion or "对照原文核实报告指出的问题，明确受影响的陈述和引用，再提交页面修订。",
            "merge_proposal": proposal,
        }))
    return checked
