"""识别用户要查找的文件，根据关键词匹配文档，并将结果整理成文件卡片。"""

import asyncio
import re
from urllib.parse import quote, urlencode

from app.documents.profile import get_profile
from app.models import Document, QueryDocument, Scope
from app.query.lookup import merge_rankings
from app.retrieval.source import _read_documents
from app.utils.lexical import idf_weights, lexical_terms


def lookup_topic(question: str) -> str | None:
    text = question.strip().strip("？?！!。 ").strip()
    if re.search(r"为什么|为何|如何|怎么|分析|比较|区别|总结一下|解释一下|并说明|并解释", text):
        return None
    for pattern in (
        r"(?:目前|现在)?(?:知识库里?)?(?:与|和|跟|关于)?(.+?)(?:有关|相关)的?(?:文件|文档|资料)(?:有哪[些几](?:个|份)?|是什么)?",
        r"(?:有)?(?:哪[些个]|那些)(?:文件|文档|资料)(?:与|和|跟|提到|包含|涉及|有关|关于)(.+?)(?:有关|相关)?",
        r"(?:帮我)?(?:查找|搜索|下载|找一下|找找|找)(?:关于)?(.+?)(?:的)?(?:文件|文档|资料)",
        r"(?:目前)?(?:有)?(?:哪[些个]|那些)(?:相关|有关)(?:的)?(?:文件|文档|资料)[：:\s]+(.+)",
        r"(?:与|和|关于)?(.+?)(?:的)?(?:文件|文档|资料)有哪[些几](?:个|份)?",
        r"(?:哪[些个]|那些)(?:文件|文档|资料)(?:是)?(?:关于)(.+?)的?",
        r"什么是(.+)", r"([^的？?]+?)是什么", r"关键词[：:\s]+(.+)",
    ):
        match = re.fullmatch(pattern, text)
        if match and match[1].strip():
            return match[1].strip()
    if re.fullmatch(r"[\w.+# 、-]{1,32}", text) and not re.search(
        r"什么|哪些|那些|是否|多少|哪个|哪种|谁|请|能否|吗|如何|介绍一下|有什么|有哪些|怎么样|列举|概括|对比|帮我", text
    ):
        return text
    return None


def _document_intro(document: Document) -> str:
    """没有缓存时优先使用作者写的标题、报告要点或摘要，过滤页眉、声明和联系信息。"""
    text = "\n".join(c.content for c in sorted(document.chunks, key=lambda c: (c.order, c.chunk_id)))
    title = re.search(r"\[Table_Title\](.*?)\[Table_Summary\]", text, re.S | re.I)
    if title:
        selected = re.sub(r"(?<=[\u3400-\u9fff])\s*\n\s*(?=[\u3400-\u9fff])", "", title[1])
        selected = " ".join(selected.split()).strip(" ：:")
        if selected:
            return selected[:200]
    lead = re.search(r"(?:\[Table_Summary\]|(?:^|\n)\s*(?:内容摘要|报告要点|核心观点|周观点|摘要)[：:])", text, re.I)
    excerpt = text[lead.end():] if lead else text
    lines = [line.strip() for line in excerpt.splitlines()
             if line.strip() and not re.search(
                 r"务必阅读|仔细阅读|gszqdatemark|免责声明|免责条款|法律声明|信息披露|分析师声明|邮编|地址[：:]|"
                 r"执业证书|联系电话|电子邮箱|\[Table_|^\s*\d+\s*/\s*\d+\s*$", line, re.I)]
    sentences = re.split(r"(?<=[。！？!?])", " ".join(lines))
    intro = " ".join(sentence.strip() for sentence in sentences[:2]).strip()
    if not intro:
        return "暂无文档简介。"
    return intro[:200] + ("…" if len(intro) > 200 else "")


async def document_card(scope: Scope, document: Document) -> QueryDocument:
    profile = await get_profile(document, cached_only=True)
    summary = (profile.gist or profile.summary) if profile else (document.doc_summary or _document_intro(document))
    params = urlencode({"userId": scope.user_id, "kbId": scope.kb_id})
    doc = quote(document.doc_id, safe="")
    return QueryDocument(doc_id=document.doc_id, doc_name=document.doc_name, summary=summary or "暂无可读正文。",
                         browse_url=f"/wiki/pages?{params}&docId={doc}",
                         view_url=f"/wiki/documents/{doc}/view?{params}",
                         download_url=f"/wiki/documents/{doc}/download?{params}" if document.original_available else None)


# 在指定知识库中按主题查找文档，返回不超过 limit 条文档结果。
async def find_documents(scope: Scope, topics: list[str], limit: int) -> list[QueryDocument]:
    documents = await _read_documents(scope)

    def rank():
        queries = {t.casefold(): set(lexical_terms(t)) for t in topics}
        all_terms = set().union(*queries.values())
        candidates = {phrase: [] for phrase in queries}
        for doc in documents:
            title = doc.doc_name.casefold()
            contents = [chunk.content.casefold() for chunk in doc.chunks]
            present = all_terms.intersection(lexical_terms(title))
            for content in contents:
                present.update(all_terms.intersection(lexical_terms(content)))
            for phrase, terms in queries.items():
                matches = terms & present
                exact = phrase in title or any(phrase in content for content in contents)
                if exact or (matches and len(matches) * 2 >= len(terms)):
                    candidates[phrase].append((doc, phrase in title, exact, matches))

        groups = []
        for phrase, rows in candidates.items():
            weights = idf_weights(queries[phrase], (row[3] for row in rows))
            rows.sort(key=lambda row: (-int(row[1]), -int(row[2]), -sum(weights[t] for t in sorted(row[3])),
                                       row[0].doc_id))
            groups.append([row[0] for row in rows[:limit]])
        return merge_rankings(groups, "doc_id", limit)

    ranked = await asyncio.to_thread(rank)
    return list(await asyncio.gather(*(document_card(scope, doc) for doc in ranked)))
