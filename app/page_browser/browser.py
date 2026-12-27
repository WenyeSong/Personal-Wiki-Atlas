"""将文档、Wiki 页面、问答和图谱数据渲染成网页，并提供原文引用跳转和单页 Markdown 下载。"""

import json
import re
from html import escape
from pathlib import Path
from statistics import correlation, mean, median
from secrets import token_urlsafe
from string import Template
from urllib.parse import quote, urlencode
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi.responses import HTMLResponse, Response
from markdown_it import MarkdownIt
from markdown_it.token import Token
from markdown_it.rules_inline import StateInline

from app.documents.profile import DocumentProfile
from app.documents.upload import supported_upload_extensions
from app.ingest.timeline import build_timeline
from app.models import Chunk, Document, LintReport, QuerySource, Relation, Scope, SourceRef, TaskProgress, WikiPage
from app.graph.relations import RELATION_TYPES, SYMMETRIC_TYPES, canonical_relation
from app.utils.source_layout import render_readable_source, render_source_layout
from app.page_browser.citations import PassageSources
from app.page_browser.terms import TermIndex, names_for
from app.page_browser.types import cached_page_subtypes


TEMPLATE = Template((Path(__file__).parents[1] / "templates" / "wiki.html").read_text(encoding="utf-8"))
STATIC = Path(__file__).parents[1] / "static"
PORTAL_STYLE = (STATIC / "portal.css").read_text(encoding="utf-8")
LINT_SCRIPT = (STATIC / "lint.js").read_text(encoding="utf-8")
INDUSTRY_SCRIPT = (STATIC / "industry.js").read_text(encoding="utf-8")
INDUSTRY_STYLE = (STATIC / "industry.css").read_text(encoding="utf-8")
TOPOLOGY = (STATIC / "topology.js").read_text(encoding="utf-8")

# Wiki 正文来自原文和模型输出，只渲染 Markdown，图片也不会发起请求。
MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable("table").disable("image")
_CITATION = re.compile(r"\[([^\s:/\[\]]+)([:/])([^\s:/\[\]]+)\2([^\s:/\[\]]+)\]")


def _document_chunk_url(scope: Scope, doc_id: str, chunk_id: str) -> str:
    params = urlencode({"userId": scope.user_id, "kbId": scope.kb_id})
    return f"/wiki/documents/{quote(doc_id, safe='')}/chunks/{quote(chunk_id, safe='')}?{params}"


def _wiki_source_url(scope: Scope, page_id: str, doc_id: str, chunk_id: str | None = None) -> str:
    path = f"/wiki/pages/{quote(page_id, safe='')}/sources/{quote(doc_id, safe='')}"
    if chunk_id is not None:
        path += "/" + quote(chunk_id, safe="")
    return _scoped_url(path, scope)


def _source_marker(env, doc_id, chunk_id, name, *, inferred=False):
    number = env["source_numbers"][doc_id]
    url = _wiki_source_url(env["citation_scope"], env["page_id"], doc_id, chunk_id)
    title = escape(("自动匹配 · " if inferred else "") + name)
    return (f'<sup class="wiki-citation"><a href="{escape(url)}" target="_blank" rel="noopener" '
            f'title="{title}" aria-label="来源 {number}，{title}">[{number}]</a></sup>')


def _inline_citation(state: StateInline, silent: bool) -> bool:
    scope = state.env.get("citation_scope")
    if scope is None or state.linkLevel or state.src[state.pos] != "[":
        return False
    match = _CITATION.match(state.src, state.pos, state.posMax)
    if match is None:
        return False
    if state.src[match.end():match.end() + 1] == "(":
        return False
    kb_id, _, doc_id, chunk_id = match.groups()
    if kb_id != scope.kb_id and not kb_id.startswith("kb"):
        return False
    # 内联链接只使用已通过回查的来源。文档名由 Markdown 渲染器按普通文本转义。
    name = state.env["citation_titles"].get((kb_id, doc_id, chunk_id))
    if name and not silent and state.env.get("wiki_body"):
        marker = state.push("html_inline", "", 0)
        marker.meta["citation"] = True
        marker.content = _source_marker(state.env, doc_id, chunk_id, name)
    elif name and not silent:
        url = wiki_url(scope, doc_id=doc_id)
        link = state.push("link_open", "a", 1)
        link.attrs = {"href": url, "class": "inline-citation", "target": "_blank", "rel": "noopener"}
        state.push("text", "", 0).content = name
        state.push("link_close", "a", -1)
    elif not silent and state.env.get("wiki_body"):
        state.push("text", "", 0).content = "〔来源暂不可用〕"
    state.pos = match.end()
    return True


MARKDOWN.inline.ruler.before("link", "wiki_citation", _inline_citation)


def _numbered_tone(title: str) -> str | None:
    """显式编号优先于 Markdown 等级，未编号主题沿用图谱色序。"""
    text = title.strip()
    if re.match(r"^(?:第[一二三四五六七八九十百0-9]+章|[一二三四五六七八九十百]+[、.．])", text):
        return "blue"
    if re.match(r"^(?:第[一二三四五六七八九十百0-9]+节|[（(][一二三四五六七八九十百0-9]+[）)])", text):
        return "teal"
    number = re.match(r"^([0-9]+(?:[.．][0-9]+)*)(?=[、.．)）\s]|$|[一-龥])", text)
    if number:
        depth = len(re.split("[.．]", number[1]))
        return ("blue", "teal", "gold", "violet")[min(depth, 4) - 1]
    return None


def _heading_tone(title: str, index: int) -> str:
    palette = ("blue", "teal", "gold", "violet", "green", "rose")
    return _numbered_tone(title) or palette[index % len(palette)]


def _render_reading(text: str, env: dict) -> str:
    tokens = MARKDOWN.parse(text, env)
    headings = [(i, token) for i, token in enumerate(tokens) if token.type == "heading_open"]
    level = min((int(t.tag[1]) for _, t in headings if t.tag != "h1"), default=1)
    topics = []
    tone = None
    parent = None
    for i, token in enumerate(tokens):
        if token.type == "heading_open":
            inline = tokens[i + 1]
            title = "".join(t.content for t in inline.children or [] if t.type in ("text", "code_inline")).strip()
            if int(token.tag[1]) == level:
                parent = _heading_tone(title, len(topics))
                topics.append((token, title, parent))
            tone = _numbered_tone(title) or parent
            if tone:
                token.attrSet("data-tone", tone)
        elif tone and token.type in ("bullet_list_open", "ordered_list_open"):
            token.attrSet("data-tone", tone)
    if 2 <= len(topics) <= 12 and all(title and not _numbered_tone(title) for _, title, _ in topics):
        cards = []
        for index, (token, title, color) in enumerate(topics, 1):
            anchor = f"wiki-topic-{index}"
            token.attrSet("id", anchor)
            cards.append(f'<a class="profile-insight-card" data-tone="{color}" href="#{anchor}">{escape(title)}</a>')
        env["topics"] = ('<section class="profile-insights"><h3>核心要点</h3>'
                         '<div class="profile-insight-grid">' + "".join(cards) + '</div></section>')
    if env.get("term_index"):
        scope = env["citation_scope"]
        list(env["term_index"].scan(tokens, scope, env["page_id"], lambda pid: wiki_url(scope, page_id=pid)))
    if env.get("passage_sources"):
        _annotate_passages(tokens, env)
    return MARKDOWN.renderer.render(tokens, MARKDOWN.options, env)


def _annotate_passages(tokens: list[Token], env: dict) -> None:
    for i, block in enumerate(tokens):
        if block.type != "inline" or tokens[i - 1].type != "paragraph_open":
            continue
        children = block.children or []
        if any(t.meta.get("citation") or "〔来源暂不可用〕" in t.content
               for t in children):
            continue
        passage = "".join(t.content if t.type == "text" else "\n" if t.type.endswith("break") else ""
                          for t in children)
        for ref in env["passage_sources"].match(passage):
            name = env["citation_titles"][ref.kb_id, ref.doc_id, ref.chunk_id]
            marker = _source_marker(env, ref.doc_id, ref.chunk_id, name, inferred=True)
            children.append(Token("html_inline", "", 0, content=marker))


def page_references(scope, page, rows):
    pages = {row["page_id"]: row for row in rows
             if (row["user_id"], row["kb_id"]) == (scope.user_id, scope.kb_id)}
    index = TermIndex(pages)
    result = {"links": [], "mentions": []}
    for pid, row in pages.items():
        if pid == page.page_id:
            continue
        tokens = MARKDOWN.parse(row["content"], {"citation_scope": scope, "citation_titles": {}, "wiki_body": True})
        for anchor, links, mentions, text in index.scan(tokens, scope, pid):
            for key, ids in (("links", links), ("mentions", mentions)):
                if page.page_id in ids:
                    start = max(0, ids[page.page_id] - 80)
                    excerpt = ("…" if start else "") + text[start:start + 220]
                    if len(text) > start + 220:
                        excerpt += "…"
                    result[key].append(dict(title=row["title"], url=wiki_url(scope, page_id=pid) + "#" + anchor,
                                            excerpt=excerpt))
    return result


def render_answer_html(scope: Scope, answer: str, sources: list[QuerySource]) -> str:
    titles = {(source.kb_id, source.doc_id, source.chunk_id): source.doc_name for source in sources}
    return MARKDOWN.render(answer, {"citation_scope": scope, "citation_titles": titles})


def wiki_url(scope: Scope, *, doc_id: str | None = None, page_id: str | None = None,
             download: bool = False) -> str:
    path = "/wiki/pages"
    params = {"userId": scope.user_id, "kbId": scope.kb_id}
    if page_id is not None:
        path += f"/{quote(page_id, safe='')}"
    if download:
        path += "/download"
    if doc_id is not None:
        params["docId"] = doc_id
    return f"{path}?{urlencode(params)}"


def _scoped_url(path: str, scope: Scope | None) -> str:
    return f"{path}?{urlencode({'userId': scope.user_id, 'kbId': scope.kb_id})}" if scope else path


def _navigation(scope: Scope | None, *, active: str = "/wiki/pages") -> str:
    links = []
    for path, label in (("/wiki/pages", "Wiki 浏览"), ("/wiki/workspace", "文档编译"), ("/wiki/chat", "知识库问答"),
                        ("/wiki/graph", "知识图谱"), ("/wiki/lint", "知识巡检"), ("/wiki/performance", "性能统计")):
        current = ' aria-current="page"' if path == active else ''
        icons = {"/wiki/pages": "▦", "/wiki/workspace": "▤", "/wiki/chat": "◇",
                 "/wiki/graph": "◎", "/wiki/lint": "✓", "/wiki/performance": "▥"}
        links.append(f'<a href="{escape(_scoped_url(path, scope))}"{current}><span class="nav-icon" aria-hidden="true">{icons[path]}</span>{label}</a>')
    return "".join(links)


def _html(title: str, navigation: str, content: str, *, page_class: str = "", script_url: str = "") -> HTMLResponse:
    nonce = token_urlsafe(24)
    return HTMLResponse(TEMPLATE.substitute(title=escape(title), navigation=navigation, content=content, nonce=nonce,
                                            page_class=escape(page_class),
                                            portal_style=PORTAL_STYLE + (INDUSTRY_STYLE if page_class == "library-page" else ""),
                                            industry_script=INDUSTRY_SCRIPT if page_class == "library-page" else "",
                                            lint_script=LINT_SCRIPT if page_class == "lint-page" else "",
                                            topology=f'<script nonce="{nonce}">{TOPOLOGY}</script>',
                                            page_script=f'<script nonce="{nonce}" src="{escape(script_url)}" defer></script>'
                                            if script_url else ""),
                        headers={
                            "Cache-Control": "no-store",
                            "Content-Security-Policy": (
                                "default-src 'none'; style-src 'unsafe-inline'; connect-src 'self'; font-src 'self'; img-src 'self'; frame-src 'self'; "
                                f"script-src 'nonce-{nonce}'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
                            ),
                        })


def _delete_button(url: str, label: str, name: str) -> str:
    # 删除放在按钮里，脚本确认后发 DELETE。链接预取和 GET 浏览都不会触发删除。
    return (f'<button type="button" class="danger" data-delete="{escape(url)}" '
            f'data-name="{escape(name)}">{label}</button>')


COMPILE_STATUS_LABELS = {"compiling": "正在编译", "completed": "编译完成", "failed": "编译失败",
                         "interrupted": "上次编译未完成", "stale": "待重新编译"}


def _progress_bar(kind: str, progress: TaskProgress | None = None, *, state: str = "", element_id: str = "") -> str:
    label = "解析" if kind == "parse" else "编译"
    value = "" if progress is None or progress.percent is None else f' value="{progress.percent}"'
    percent = f"{progress.percent}%" if progress and progress.percent is not None else ""
    detail = progress.label if progress else ""
    if progress and progress.total:
        detail += f" · {progress.completed or 0}/{progress.total}"
    ident = f' id="{element_id}"' if element_id else ""
    hidden = " hidden" if (element_id and progress is None) or (not element_id and state == "completed") else ""
    return (f'<div class="task-progress" data-progress-kind="{kind}" data-state="{state}"{ident}{hidden}>'
            f'<div class="task-progress-meta"><strong>{label}进度</strong>'
            f'<span data-progress-label>{escape(detail)}</span><span data-progress-percent>{percent}</span></div>'
            f'<progress max="100"{value} aria-label="{label}阶段进度"></progress></div>')


def _report_group(name: str) -> int:
    if re.search(r"游戏|手游|原神|genshin|character-dishes", name, re.I):
        return 3
    if re.search(r"证券-?\d+页\.pdf$", name, re.I):
        return 0
    if re.search(r"研报|研究报告|证券|行研|信通院|-.*\d+页\.pdf$", name, re.I):
        return 1
    return 2


def _render_documents(scope: Scope, documents: list[Document], statuses: dict[str, str],
                      progresses: dict[str, TaskProgress] | None = None, *, sort: str | None = None) -> str:
    params = urlencode({"userId": scope.user_id, "kbId": scope.kb_id})
    labels = {
        "PENDING": "处理中",
        "PARSING": "解析中",
        "CLEANING": "清洗中",
        "CHUNKING": "切块中",
        "CHUNK_STORING": "入库中",
        "SUMMARIZING": "生成摘要中",
        "SUMMARY_STORING": "保存摘要中",
        "COMPLETED": "解析完成",
        "FAILED": "解析失败",
        "PAUSED": "已暂停",
    }
    rows = []
    documents = sorted(documents, key=lambda doc: (doc.doc_name.casefold(), doc.doc_id))
    groups = {doc.doc_id: _report_group(doc.doc_name) for doc in documents}
    if sort is None:
        sort = "reports" if any(group < 2 for group in groups.values()) else "latest"
    if sort in ("latest", "reports"):
        documents.sort(key=lambda doc: doc.uploaded_at.timestamp() if doc.uploaded_at else float("-inf"), reverse=True)
    if sort == "reports":
        documents.sort(key=lambda doc: groups[doc.doc_id])
    for doc in documents:
        uploaded_at = doc.uploaded_at.timestamp() if doc.uploaded_at else ""
        status = labels.get(doc.status, doc.status)
        compile_status = statuses.get(doc.doc_id, "")
        compile_label = COMPILE_STATUS_LABELS.get(compile_status, "未编译")
        compile_task = (progresses or {}).get(doc.doc_id) or TaskProgress(
            stage=compile_status or "idle", label=compile_label,
            percent=100 if compile_status == "completed" else 0,
        )
        view = escape(_scoped_url(f"/wiki/documents/{quote(doc.doc_id, safe='')}/view", scope))
        results = escape(wiki_url(scope, doc_id=doc.doc_id))
        delete = _delete_button(f"/wiki/documents/{quote(doc.doc_id, safe='')}?{params}", "删除文档", doc.doc_name)
        rows.append(f"""
        <li class="page-row document-row" data-doc-id="{escape(doc.doc_id)}" data-report-group="{groups[doc.doc_id]}" data-uploaded-at="{uploaded_at}" data-doc-name="{escape(doc.doc_name)}" data-doc-summary="{escape(doc.doc_summary)}" data-original-available="{str(doc.original_available).lower()}"><input class="document-select" type="checkbox" aria-label="选择 {escape(doc.doc_name)}"><div class="document-row-main"><strong>{escape(doc.doc_name)}</strong><br>
        <small>{escape(doc.doc_id)} · <span class="parse-state" data-parse-status="{escape(doc.status)}">{escape(status)}</span> · <span class="compile-state" data-compile-status="{escape(compile_status)}">{compile_label}</span></small>
        <p class="document-summary-match" hidden></p>
        <div class="document-progress-grid">{_progress_bar("parse", doc.effective_parse_progress, state=doc.status.lower())}
        {_progress_bar("compile", compile_task, state=compile_status)}</div></div>
        <div class="row-actions"><a class="action secondary" href="{view}" target="_blank" rel="noopener">查看文档</a>
        <a class="action secondary" href="{results}">查看编译结果</a>{delete}</div></li>""")
    listing = f'<ul class="page-list">{"".join(rows)}</ul>' if rows else '<p class="empty">知识库里还没有文档。</p>'
    reports_selected = " selected" if sort == "reports" else ""
    latest_selected = " selected" if sort == "latest" else ""
    name_selected = " selected" if sort == "name" else ""
    return f'''<section aria-labelledby="documents-heading">
      <div class="documents-header">
        <h2 id="documents-heading">知识库文档 <span id="document-count" aria-live="polite">（{len(documents)} 篇）</span></h2>
        <label class="document-sort">排序<select id="document-sort">
          <option value="reports"{reports_selected}>研报优先</option>
          <option value="latest"{latest_selected}>按最新</option>
          <option value="name"{name_selected}>按名称</option>
        </select></label>
      </div>
      <div class="document-filter">
        <form id="document-search" class="document-search">
          <input type="search" id="document-query" placeholder="搜索文档名称或摘要" aria-label="搜索文档">
          <label class="checkbox-label"><input type="checkbox" id="search-name" checked>名称</label>
          <label class="checkbox-label"><input type="checkbox" id="search-summary" checked>摘要</label>
          <button type="submit">搜索</button>
          <button type="button" class="secondary" id="clear-search">清空</button>
        </form>
        <div class="document-batch-actions">
          <label class="checkbox-label"><input type="checkbox" id="select-visible">全选当前结果</label>
          <span id="document-selection-count" aria-live="polite">已选 0 篇</span>
          <button type="button" class="secondary" id="clear-document-selection" disabled>取消选择</button>
          <button type="button" class="secondary" id="batch-reparse" disabled>重新解析</button>
          <button type="button" id="batch-recompile" disabled>重新编译</button>
        </div>
        <p id="document-search-status" role="status"></p>
        <p id="document-batch-status" role="status" aria-live="polite"></p>
      </div>
      <p id="no-document-matches" class="empty" hidden>没有匹配的文档。</p>
      {listing}</section>'''


def _group_source_refs(page: WikiPage) -> dict[str, list[SourceRef]]:
    """按原文文档分组，保留各自引用的 Chunk，重复的引用只计算一次。"""
    groups: dict[str, list[SourceRef]] = {}
    for ref in dict.fromkeys(page.sources):
        if ref.kb_id == page.kb_id:
            groups.setdefault(ref.doc_id, []).append(ref)
    return groups


def _source_count_label(page: WikiPage) -> str:
    groups = _group_source_refs(page)
    return f"{len(groups)} 篇文档 · {sum(map(len, groups.values()))} 个 Chunk"


def render_document_text(scope: Scope, document: Document) -> HTMLResponse:
    """无 PDF 预览时，安全显示解析得到的正文；上传的 HTML 同样按文本展示。"""
    blocks = [f'<div class="source-reading">{render_source_layout(chunk.content)}</div>'
              for chunk in sorted(document.chunks, key=lambda item: (item.order, item.chunk_id))]
    if not blocks:
        status = {"FAILED": "文档解析失败，暂无可预览的正文。", "PENDING": "文档正在解析，请稍后刷新。"}
        blocks.append(f'<p>{status.get(document.status, "暂无可预览的正文。")}</p>')
    download = ""
    if document.original_available:
        url = _scoped_url(f"/wiki/documents/{quote(document.doc_id, safe='')}/download", scope)
        download = f'<a class="action secondary" href="{escape(url)}">下载原文件</a>'
    return _html(document.doc_name, _navigation(scope, active="/wiki/workspace"),
                 f"<h1>{escape(document.doc_name)}</h1>{download}<article>{''.join(blocks)}</article>")


def _scope_form(scope: Scope | None, action: str) -> str:
    user_id = escape(scope.user_id) if scope else ""
    kb_id = escape(scope.kb_id) if scope else ""
    return f"""
    <form method="get" action="{action}" class="fields">
      <label>用户 ID<input name="userId" value="{user_id}" placeholder="user001" required></label>
      <label>知识库 ID<input name="kbId" value="{kb_id}" placeholder="kb001" required></label>
      <button type="submit" class="secondary">打开知识库</button>
    </form>"""


def render_profile(scope: Scope, profile: DocumentProfile | None, names: dict[str, str]) -> str:
    if profile is None:
        return '<section class="document-profile"><h2>文档摘要</h2><p class="empty">暂无可用摘要。</p></section>'
    # 长名称优先；英文缩写须匹配完整词，避免把 AI 链到 OpenAI 中间。
    patterns = []
    for name in sorted(names, key=len, reverse=True):
        left = r"(?<![a-z0-9_])" if name[0].isascii() and name[0].isalnum() else ""
        right = r"(?![a-z0-9_])" if name[-1].isascii() and name[-1].isalnum() else ""
        patterns.append(left + re.escape(name) + right)
    matcher = re.compile("|".join(patterns), re.I | re.ASCII) if patterns else None

    def linked(text: str) -> str:
        parts = []
        start = 0
        for match in matcher.finditer(text) if matcher else ():
            label = match.group()
            parts.append(escape(text[start:match.start()]))
            url = wiki_url(scope, page_id=names[label.lower()])
            parts.append(f'<a href="{escape(url)}">{escape(label)}</a>')
            start = match.end()
        return "".join(parts) + escape(text[start:])

    cards = []
    sections = []
    for index, section in enumerate(profile.sections, start=1):
        section_id = f"profile-section-{index}"
        tone = _heading_tone(section.heading, index - 1)
        cards.append(f'<a class="profile-insight-card" href="#{section_id}" data-tone="{tone}">{escape(section.heading)}</a>')
        points = "".join(f"<li>{linked(point)}</li>" for point in section.points)
        sections.append(
            f'<section class="profile-section" id="{section_id}" data-tone="{tone}">'
            f'<h4>{linked(section.heading)}</h4><ul>{points}</ul></section>'
        )
    labels = []
    if profile.doc_type:
        labels.append(f'<span class="profile-tag profile-doc-type">{linked(profile.doc_type)}</span>')
    labels.extend(f'<span class="profile-tag">{linked(topic)}</span>' for topic in profile.topics if topic)
    metadata = f'<div class="profile-tags">{"".join(labels)}</div>' if labels else ""
    gist = (f'<p class="profile-gist">{linked(profile.gist)}</p>'
            if profile.gist.strip() and profile.gist.strip() != profile.summary.strip() else "")
    insights = ""
    if sections:
        insights = (
            '<div class="profile-insights"><h3 data-profile-export>核心要点 <span>Key Insights</span></h3>'
            f'<div class="profile-insight-grid" role="group" aria-label="核心要点导航">{"".join(cards)}</div>'
            f'<div class="profile-sections" data-profile-export>{"".join(sections)}</div></div>'
        )
    return (
        '<section id="document-profile" class="document-profile">'
        '<div class="profile-overview" data-profile-export><h2>文档摘要</h2>'
        f'{metadata}{gist}<p class="profile-summary">{linked(profile.summary)}</p></div>'
        f'{insights}</section>'
    )


def render_pending_profile(scope: Scope, document: Document) -> str:
    url = _scoped_url(f"/wiki/documents/{quote(document.doc_id, safe='')}/profile", scope)
    return (f'<section id="document-profile-pending" class="document-profile" data-profile-url="{escape(url)}" '
            f'data-doc-name="{escape(document.doc_name)}"><h2>文档摘要</h2>'
            '<p class="page-meta" role="status">摘要正在后台生成，完成后自动显示。</p></section>')


def _glossary(page):
    names = names_for({"title": page.title, "aliases": page.aliases})
    groups = {}
    for name in names:
        kind = ("缩写" if re.fullmatch(r"[A-Z][A-Z0-9&.\-/]{1,15}", name) else
                "中文名" if re.search(r"[一-龥]", name) else "英文名" if name.isascii() else "别名")
        groups.setdefault(kind, []).append(name)
    return '<dl class="term-names">' + "".join(
        f'<dt>{label}</dt><dd>{escape("、".join(values))}</dd>' for label, values in groups.items()) + '</dl>'


# 根据知识库、页面列表和可选的文档信息生成目录页 HTML 响应。
def render_page_list(scope: Scope | None, pages: list[WikiPage], doc_id: str | None = None, *,
                     profile_html: str = "", doc_name: str = "", original_available: bool = False,
                     merge_review: LintReport | None = None) -> HTMLResponse:
    scope_form = _scope_form(scope, "/wiki/pages")
    navigation = _navigation(scope)
    if scope is None:
        return _html("Wiki 页面", navigation, f'<section class="portal"><h1>个人知识库</h1>{scope_form}</section>',
                     page_class="library-page")
    title = f"文档 {doc_name or doc_id} 的编译结果" if doc_id else "Wiki 页面"
    rows = []
    subtypes = cached_page_subtypes(scope, pages)
    for page in pages:
        preview = escape(wiki_url(scope, doc_id=doc_id, page_id=page.page_id))
        download = escape(wiki_url(scope, page_id=page.page_id, download=True))
        delete = _delete_button(wiki_url(scope, page_id=page.page_id), "删除", page.title)
        summary = f'<p class="wiki-intro">{escape(page.summary)}</p>' if page.summary.strip() else ""
        source_count = len(_group_source_refs(page))
        rows.append(f"""
        <li class="page-row wiki-card" data-sources="{source_count}" data-page-id="{escape(page.page_id)}"
            data-created="{page.created_at.timestamp()}" data-updated="{page.updated_at.timestamp()}">
        <div class="preview-kicker"><div><span class="wiki-type">{escape(page.page_type)}</span> <span class="wiki-subtype">{escape(subtypes[page.page_id])}</span></div>
        <span>版本 {page.version}</span></div>
        <time class="page-meta sort-time" hidden></time>
        <a class="page-title" href="{preview}">{escape(page.title)}</a>
        {_glossary(page) if not doc_id else ""}{summary}
        <div class="row-actions">
          <small title="版本 {page.version} · {_source_count_label(page)}">{source_count} 篇来源<span class="related-count" title="知识图谱中直接关联的页面数（去重）"></span></small>
          <a class="preview-download" href="{download}" title="下载 Markdown" aria-label="下载《{escape(page.title)}》">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" aria-hidden="true">
              <path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/></svg>下载</a>
          {delete}
        </div></li>""")
    search = '<input id="library-search" type="search" placeholder="搜索 Wiki…" aria-label="搜索 Wiki">'
    results = f'''<section class="wiki-library">
      <div class="library-toolbar"><h2 id="library-heading">全部 Wiki</h2>
      <span id="library-count" class="page-meta">{len(pages)} 个页面</span>
      {search if doc_id else ""}
      <select id="library-sort" aria-label="排序">
        <option value="related-desc" selected disabled>关联最多</option><option value="related-asc" disabled>关联最少</option>
        <option value="title">按标题</option><option value="pinyin">按拼音 A–Z</option>
        <option value="sources-desc">来源最多</option><option value="sources-asc">来源最少</option>
        <option value="updated-desc">最近更新</option><option value="updated-asc">最早更新</option>
        <option value="created-desc">最近创建</option><option value="created-asc">最早创建</option>
      </select></div>
      <ul class="page-list wiki-wall">{"".join(rows)}</ul>
      <p id="library-empty" class="empty" {"hidden" if rows else ""}>没有可浏览的 Wiki 页面。</p></section>'''
    review_html = ""
    if merge_review and merge_review.report_id and merge_review.issues:
        report_url = escape(_scoped_url("/wiki/lint", scope) + f"&reportId={merge_review.report_id}")
        issues = "".join(f'<li><strong>{escape(issue.message)}</strong><p>{escape(issue.suggestion or "")}</p></li>'
                         for issue in merge_review.issues)
        review_html = (f'<section><h2>相似 Wiki 合并建议</h2><ul>{issues}</ul>'
                       f'<a href="{report_url}">查看待确认合并方案</a></section>')
    if doc_id and doc_name:
        base = f"/wiki/documents/{quote(doc_id, safe='')}"
        view = escape(_scoped_url(base + "/view", scope))
        actions = [f'<a class="action secondary" href="{view}" target="_blank" rel="noopener">查看原文</a>']
        if original_available:
            url = escape(_scoped_url(base + "/download", scope))
            actions.append(f'<a class="action secondary" href="{url}">下载原文件</a>')
        if 'id="document-profile"' in profile_html:
            actions.append(f'<button type="button" class="secondary" data-summary-download="{escape(doc_name)}">'
                           '下载摘要 TXT</button>')
        preview = ""
        if original_available and doc_name.lower().endswith(".pdf"):
            preview = (f'<details><summary>展开 PDF 原文</summary><iframe loading="lazy" title="PDF 原文" '
                       f'style="width:100%;height:70vh;border:0" src="{view}"></iframe></details>')
        results = ('<div class="row-actions" data-profile-actions data-profile-download-label="下载摘要 TXT">' + "".join(actions) + "</div>" + preview + profile_html + review_html
                   + "<h2>相关 Wiki 页面</h2>" + results)
    else:
        results = review_html + results
    if not doc_id:
        hero = f"""
        <section class="portal"><h1>个人知识库</h1>
          <details class="scope-settings"><summary>知识库 {escape(scope.kb_id)}</summary>{scope_form}</details>
          <div class="finder">
            <svg aria-hidden="true" viewBox="0 0 24 24"><circle cx="10" cy="10" r="7"/><path d="m15 15 6 6"/></svg>
            {search}
          </div>
        </section>"""
        views = """
        <div class="library-views" role="group" aria-label="Wiki 视图">
          <button type="button" data-library-view="all" aria-pressed="true">全部 Wiki</button>
          <button type="button" data-library-view="industry" aria-pressed="false">产业链专题</button>
          <button type="button" data-library-view="glossary" aria-pressed="false">知识术语表</button>
        </div>
        <section id="chain" hidden aria-label="产业链探索">
          <div class="chain-controls">
            <label>核心词条 <select id="chain-root"></select></label>
            <label>探索深度 <select id="chain-depth"><option value="1">1 跳</option><option value="2" selected>2 跳</option>
            <option value="3">3 跳</option><option value="4">4 跳</option></select></label>
            <span id="chain-count" role="status"></span>
          </div>
          <div id="chain-suggestions"></div>
          <div id="chain-tabs" role="group" aria-label="产业链视图">
            <button data-mode="map">全景图</button><button data-mode="companies">企业矩阵</button>
            <button data-mode="tech">技术分布</button><button data-mode="paths">供需路径</button>
            <button data-mode="clues">待确认线索</button>
          </div>
          <div id="chain-content">
            <div id="chain-result"></div>
            <div id="chain-evidence" aria-label="词条与关系证据" role="region"></div>
          </div>
        </section>"""
        return _html(title, navigation, hero + views + results, page_class="library-page")
    return _html(title, navigation, f"<h1>{escape(title)}</h1><details class='scope-settings'><summary>知识库 {escape(scope.kb_id)}</summary>{scope_form}</details>{results}", page_class="document-results")


# 将文档列表、解析进度和编译状态组装成工作区页面。
# 将文档及其解析和编译状态整理成工作区 HTML 响应。
def render_workspace(scope: Scope | None, documents: list[Document], statuses: dict[str, str] | None = None,
                     progresses: dict[str, TaskProgress] | None = None, *, sort: str | None = None) -> HTMLResponse:
    title = "文档编译"
    navigation = _navigation(scope, active="/wiki/workspace")
    scope_form = _scope_form(scope, "/wiki/workspace")
    if scope is None:
        return _html(title, navigation, f"<h1>{title}</h1>{scope_form}")
    user_id = escape(scope.user_id)
    kb_id = escape(scope.kb_id)
    ingest_form = f"""
    <form id="ingest-form" class="fields">
      <input type="hidden" name="userId" value="{user_id}">
      <input type="hidden" name="kbId" value="{kb_id}">
      <h2>编译文档</h2>
      <label class="compile-id">文档 ID<input name="docId" placeholder="上传后自动填入，或输入已有文档 ID" required></label>
      <label class="checkbox-label"><input type="checkbox" name="force" value="true">原文相同也重新编译</label>
      <button type="submit">编译文档</button>
      <p id="ingest-status" role="status" aria-live="polite"></p>
      {_progress_bar("compile", element_id="compile-progress")}
    </form>"""
    upload_url = escape(f"/wiki/documents?{urlencode({'userId': scope.user_id, 'kbId': scope.kb_id})}")
    upload_form = f"""
    <form id="upload-form" action="{upload_url}" method="post" enctype="multipart/form-data" class="fields">
      <h2>上传原文</h2>
      <label class="choose-file"><span>选择文件</span><span id="file-name">尚未选择文件</span><input type="file" name="file" accept="{','.join(supported_upload_extensions())}" required></label>
      <button type="submit" class="secondary">上传并切块</button>
      <p id="upload-status" role="status" aria-live="polite"></p>
      {_progress_bar("parse", element_id="parse-progress")}
    </form>"""
    return _html(title, navigation, f"""
      <div class="work-heading"><h1>{title}</h1>
      <details><summary>知识库 {kb_id}</summary>{scope_form}</details></div>
      <div class="workflow">{upload_form}{ingest_form}</div>{_render_documents(scope, documents, statuses or {}, progresses, sort=sort)}
    """, page_class="workspace-page")


def render_chat(scope: Scope | None) -> HTMLResponse:
    title = "知识库问答"
    navigation = _navigation(scope, active="/wiki/chat")
    scope_form = _scope_form(scope, "/wiki/chat")
    if scope is None:
        return _html(title, navigation, f"<h1>{title}</h1>{scope_form}", page_class="chat-page")
    user_id = escape(scope.user_id)
    kb_id = escape(scope.kb_id)
    # 独立聊天页从导航继承当前用户和知识库，切换范围仍走统一的校验入口。
    return _html(title, navigation, f"""
      <div class="work-heading"><h1>{title}</h1>
      <details class="chat-scope"><summary>知识库 {kb_id}</summary>{scope_form}</details></div>
      <div class="chat-panel">
        <div id="chat-history" class="chat-history" role="log" aria-label="对话记录" tabindex="0">
          <div class="ask-start">
            <h2>想了解什么？</h2>
            <p>检索知识库中的词条和原文，点击引用可查看出处。</p>
          </div>
          <button type="button" id="chat-older" class="secondary" hidden>查看更早的问答</button>
          <p id="chat-notice" role="status" hidden></p>
          <ol id="conversation" class="conversation"></ol>
        </div>
        <form id="query-form" class="chat-composer">
          <input type="hidden" name="userId" value="{user_id}">
          <input type="hidden" name="kbId" value="{kb_id}">
          <textarea name="query" rows="2" aria-label="问题" placeholder="向知识库提问…" required></textarea>
          <button type="submit">发送</button>
        </form>
        <div class="ask-examples" aria-label="示例问题">
          <button type="button">哪些研报提到人工智能产业链？</button>
          <button type="button">对比几份研报中的行业风险</button>
          <button type="button">解释基金的最大回撤</button>
        </div>
      </div>
    """, page_class="chat-page")


def render_graph(scope: Scope | None, *, focused: bool = False) -> HTMLResponse:
    title = "知识图谱"
    navigation = _navigation(scope, active="/wiki/graph")
    scope_form = _scope_form(scope, "/wiki/graph")
    if scope is None:
        return _html(title, navigation, f"<h1>{title}</h1>{scope_form}", page_class="graph-page")
    params = escape(urlencode({"userId": scope.user_id, "kbId": scope.kb_id}))
    # 图谱脚本单独打包，重新构建后让浏览器请求新的资源地址。
    version = (STATIC / "graph.bundle.js").stat().st_mtime_ns
    return _html(title, navigation, f"""
      <div class="graph-heading">
        <div><h1>{title}</h1><p id="graph-statistics" class="page-meta" aria-live="polite">正在读取知识图谱…</p></div>
        <details class="graph-scope"><summary>知识库 {escape(scope.kb_id)}</summary>{scope_form}</details>
      </div>
      <section id="graph-workspace" class="graph-workspace" data-url="/wiki/graph/data?{params}" data-scope="{params}">
        <aside class="graph-sidebar" aria-label="主题和筛选">
          <label for="graph-search">搜索知识对象</label>
          <input id="graph-search" type="search" placeholder="输入名称或别名" autocomplete="off">
          <div id="graph-search-results" class="graph-search-results" hidden></div>
          <div class="graph-section-title"><h2>知识主题</h2><button id="graph-all-topics" type="button">全部</button></div>
          <small id="graph-quality"></small>
          <div id="graph-topics" class="graph-topics"></div>
          <label for="graph-relation">关系类型</label>
          <select id="graph-relation"><option value="">全部关系</option></select>
          <label class="graph-check"><input id="graph-isolated" type="checkbox" checked> 显示未关联对象</label>
        </aside>
        <div class="graph-stage">
          <div class="graph-toolbar">
            <button id="graph-overview" type="button" aria-pressed="true">全局视图</button>
            <button id="graph-focus" type="button" disabled aria-pressed="false">聚焦对象</button>
            <select id="graph-mode" aria-label="关系范围"><option value="basic"{" selected" if not focused else ""}>初步关系</option><option value="detailed"{" selected" if focused else ""}>详细关系</option></select>
            <button id="graph-reset" type="button" aria-label="重置视角">适应视图</button>
            <button id="graph-refresh" type="button">刷新</button>
          </div>
          <div id="graph-canvas" class="graph-canvas" aria-label="知识对象关系网络"></div>
          <p id="graph-status" class="graph-status" role="status">正在加载…</p>
          <div class="graph-hint">滚轮缩放 · 拖动平移 · 悬停连线显示关系 · 点击查看详情 <span id="graph-mention-legend" class="graph-mention-legend" hidden>· 金色细线为引用线索</span></div>
        </div>
        <aside id="graph-inspector" class="graph-inspector" aria-label="知识对象详情">
          <h2>知识详情</h2>
          <p>选择图中的知识对象或关系，查看摘要和原文依据。</p>
        </aside>
      </section>
    """, page_class="graph-page", script_url=f"/wiki/graph/assets/graph.js?v={version}")


def _file_size_label(size: int) -> str:
    if size >= 2**20:
        return f"{size / 2**20:,.2f} MiB"
    if size >= 2**10:
        return f"{size / 2**10:,.1f} KiB"
    return f"{size:,} B"


def _parse_queue_seconds(row: dict) -> float:
    stages = row.get("stages", {})
    return sum(stages.get(key, {}).get("seconds", 0)
               for key in ("document.mineru_queue", "document.pdfium_queue"))


def _performance_seconds(row: dict) -> float | None:
    elapsed = row.get("elapsed_seconds")
    if not isinstance(elapsed, (int, float)) or elapsed < 0:
        return None
    if _parse_has_unmeasured_queue(row):
        return None
    return max(0.0, elapsed - _parse_queue_seconds(row)) if row["operation"] == "parse" else elapsed


def _parse_has_unmeasured_queue(row: dict) -> bool:
    stages = row.get("stages", {})
    return (row["operation"] == "parse" and not row.get("parse_queue_measured")
            and "document.pdfium_queue" not in stages
            and ("document.fast_pdf" in stages or
                 (row.get("parser") == "builtin" and Path(row.get("doc_name") or "").suffix.lower() == ".pdf")))


def _lower_stat(samples: list[float]) -> tuple[str, float]:
    """对同一组非空样本先比较再格式化，相等时显示中位数。"""
    avg, mid = mean(samples), median(samples)
    return ("平均数", avg) if avg < mid else ("中位数", mid)


def _duration_stat(samples: list[float]) -> str:
    if not samples:
        return "—"
    kind, value = _lower_stat(samples)
    return f"{value:,.1f} s（{kind}）"


def _task_tokens(row: dict) -> tuple[int | None, bool]:
    keys = ("prompt_tokens", "completion_tokens")
    usage = row.get("tokens", {})
    if not all(isinstance(usage.get(key), int) for key in keys):
        return None, False
    calls = row.get("stages", {}).get("llm.chat", {}).get("calls", 0)
    complete = all(row.get("token_samples", {}).get(key, 0) == calls for key in keys)
    return sum(usage[key] for key in keys), complete


def _performance_scatter(records: list[dict], axis: str, title: str, field: str, *, tokens: bool = False) -> str:
    points = []
    for row in records:
        value = row.get(field)
        if (row["operation"] not in {"parse", "compile"} or row["status"] != "completed"
                or not isinstance(value, int) or value <= 0):
            continue
        if tokens:
            total, complete = _task_tokens(row)
            if row["operation"] != "compile" or not complete:
                continue
            metric = {"tokens": total, **row["tokens"]}
        else:
            elapsed = _performance_seconds(row)
            if elapsed is None:
                continue
            metric = {"seconds": elapsed}
        points.append({
            "x": value, **metric, "operation": row["operation"],
            "name": row.get("doc_name") or row.get("doc_id") or "文档",
            "page_source": row.get("document_page_count_source"),
        })
    caption = ""
    if tokens:
        axis = "tokens-" + axis
        if len(points) >= 3 and all(len({p[key] for p in points}) > 1 for key in ("x", "tokens")):
            r = correlation([p["x"] for p in points], [p["tokens"] for p in points])
            caption = f'<small>皮尔逊相关系数 r = {r:.2f}</small>'
    data = escape(json.dumps(points, ensure_ascii=False), quote=True)
    empty = '<p class="scatter-empty">暂无可用于绘图的完成任务，上传并处理文档后即可查看。</p>' if not points else ""
    return f"""
      <section class="scatter-card" data-performance-scatter="{axis}" data-points="{data}">
        <div class="scatter-heading"><h3>{title}</h3><small>{len(points)} 个样本</small></div>
        <div class="scatter-plot">
          <canvas aria-label="{title}散点图" role="img"{' hidden' if not points else ''}></canvas>
          {empty}<div class="scatter-tooltip" hidden></div>
        </div>{caption}
      </section>
    """


def _comparison_cohort(records: list[dict]) -> tuple[dict, dict]:
    """每库选最新一次实际编译的配置，同一文档只取最新实测结果。"""
    eligible = [r for r in records if r.get("operation") == "compile"
                and r.get("status") in {"completed", "failed"} and r.get("compile_config")
                and r.get("doc_name") and r.get("input_fingerprint")]
    if not eligible:
        return {}, {}
    config = eligible[0]["compile_config"]
    documents = {}
    for row in eligible:
        if row["compile_config"] == config:
            documents.setdefault((row["doc_name"], row["input_fingerprint"]), row)
    return config, documents


def _compile_comparison(scope: Scope, records: list[dict], compare_kb_id: str | None,
                        comparison: list[dict] | None) -> str:
    form = f"""<form class="fields" method="get" action="/wiki/performance">
        <input type="hidden" name="userId" value="{escape(scope.user_id)}">
        <input type="hidden" name="kbId" value="{escape(scope.kb_id)}">
        <label>对比知识库 ID<input name="compareKbId" required value="{escape(compare_kb_id or "")}" placeholder="输入另一组知识库 ID"></label>
        <button class="secondary" type="submit">比较编译</button>
      </form>"""
    heading = '<section class="compile-comparison"><h2>模型编译对比</h2>' + form
    if comparison is None:
        return heading + '<p class="page-meta">选择使用另一模型编译相同文档的知识库，按原文切块指纹配对。</p></section>'
    configs, cohorts = zip(_comparison_cohort(records), _comparison_cohort(comparison))
    keys = sorted(cohorts[0].keys() & cohorts[1].keys())
    pairs = [(cohorts[0][key], cohorts[1][key]) for key in keys]
    successful = [pair for pair in pairs if all(row["status"] == "completed" for row in pair)]

    def model_label(config):
        if not config:
            return "暂无带配置记录"
        return f'{escape(config["model"])}<br><small>抽取 {escape(config["extract_model"])} · 并发 {config["compile_concurrency"]}</small>'

    def metric(rows, name):
        values = [row.get(name) for row in rows]
        return f"{sum(values):,}" if values and all(isinstance(v, int) for v in values) else "—"

    def token_total(rows, key):
        values = [r.get("tokens", {}).get(key) for r in rows]
        if not rows or any(not isinstance(v, int) for v in values):
            return "—"
        if any(r.get("token_samples", {}).get(key, 0) != r.get("stages", {}).get("llm.chat", {}).get("calls", 0) for r in rows):
            return "部分缺失"
        return f"{sum(values):,}"

    def thinking_label(config):
        if not config:
            return "—"
        thinking = config.get("thinking")
        mode = {True: "开启", False: "关闭"}.get(thinking, "服务默认")
        effort = config.get("reasoning_effort") or ("—" if thinking is False else "服务默认")
        return f"{mode} / {escape(effort)}"

    def cell_row(label, values):
        return f"<tr><th scope='row'>{label}</th><td>{values[0]}</td><td>{values[1]}</td></tr>"

    groups = list(zip(*pairs)) if pairs else [[], []]
    complete_groups = list(zip(*successful)) if successful else [[], []]
    metrics = [
        cell_row("编译模型 / 抽取模型", [model_label(c) for c in configs]),
        cell_row("思考模式 / 推理强度", [thinking_label(c) for c in configs]),
        cell_row("记录文档数", [str(len(c)) for c in cohorts]),
        cell_row("配对文档成功数", [f'{sum(r["status"] == "completed" for r in g)} / {len(g)}' for g in groups]),
        cell_row("编译耗时", [_duration_stat([r["elapsed_seconds"] for r in g]) for g in complete_groups]),
        cell_row("输入 Token 合计", [token_total(g, "prompt_tokens") for g in complete_groups]),
        cell_row("输出 Token 合计", [token_total(g, "completion_tokens") for g in complete_groups]),
        cell_row("本次发布页面数", [metric(g, "published_count") for g in groups]),
        cell_row("跳过知识对象数", [metric(g, "skipped") for g in groups]),
        cell_row("异常知识对象数", [metric(g, "compile_errors") for g in groups]),
    ]
    mismatched = [label for key, label in (("extract_model", "抽取模型"), ("embedding_model", "向量模型"),
                  ("settings_hash", "编译参数"), ("prompt_hash", "提示词")) if all(configs)
                  and configs[0].get(key) != configs[1].get(key)]
    note = f"共有 {len(pairs)} 篇相同输入文档，{len(successful)} 篇双方均完成。耗时和 Token 仅比较双方完成的文档。"
    if mismatched:
        note += " 两组同时存在以下配置差异：" + "、".join(mismatched) + "。"
    details = []
    for left, right in pairs:
        def result(row):
            status = "完成" if row["status"] == "completed" else "失败"
            return f'{status} · {row["elapsed_seconds"]:,.1f} s · {row.get("published_count", "—")} 页'
        details.append(cell_row(escape(left["doc_name"]), [result(left), result(right)]))
    headers = f'<thead><tr><th scope="col">指标</th><th scope="col">{escape(scope.kb_id)}</th><th scope="col">{escape(compare_kb_id or "")}</th></tr></thead>'
    detail_table = (f'<details><summary>查看逐篇配对结果（{len(pairs)} 篇）</summary><div class="comparison-table"><table>{headers}<tbody>{"".join(details)}</tbody></table></div></details>' if pairs else "")
    return (heading + f'<p class="page-meta">{escape(note)}</p><div class="comparison-table"><table>{headers}<tbody>{"".join(metrics)}</tbody></table></div>'
            + detail_table + '<p class="page-meta">每库采用最近实测配置，每篇取最新任务。历史无配置记录不参与。页面数量与异常率用于观察编译产出，质量需结合原文人工评审。</p></section>')


def _paired_chart(paired: tuple[dict, dict]) -> str:
    # 两库均使用快照里的原始记录。只汇总双方编译完成且输入相同的文档。
    left, right = sorted(paired, key=lambda snap: snap["peer"].endswith("qwen"))
    groups = [{(r["doc_name"], r["operation"]): r for r in snap["rows"]} for snap in (left, right)]
    names = left["names"]
    frozen = left["frozen"] and right["frozen"]
    charts = []
    for operation, label in (("compile", "编译耗时"), ("parse", "解析总耗时")):
        rows = []
        samples = [[], []]
        for name in names:
            pair = [group.get((name, operation)) for group in groups]
            values = [r.get("elapsed_seconds") if r and r["status"] == "completed" else None for r in pair]
            mismatch = operation == "compile" and all(pair) and (
                not pair[0].get("input_fingerprint") or pair[0]["input_fingerprint"] != pair[1].get("input_fingerprint"))
            if not mismatch and None not in values:
                for group, value in zip(samples, values):
                    group.append(value)
            rows.append((name, pair, values, mismatch))
        scale = max([1, *(v for _, _, values, _ in rows for v in values if v is not None)])
        bars = []
        for name, pair, values, mismatch in rows:
            tracks = []
            for model, row, value in zip(("Qwen", "GLM"), pair, values):
                text = f"{value:,.1f} s" if value is not None else (
                    "失败" if row and row["status"] == "failed" else "未采集" if row else "待完成")
                width = 100 * (value or 0) / scale
                tracks.append(f'<div class="pair-track"><span>{model}</span><span><i style="width:{width:.3f}%"></i></span><span>{text}</span></div>')
            warning = " · 切块不一致" if mismatch else ""
            bars.append(f'<li><span>{escape(name)}{warning}</span><div>{"".join(tracks)}</div></li>')
        count = len(samples[0])
        summary = (f"Qwen {_duration_stat(samples[0])} · GLM {_duration_stat(samples[1])}" if count else "等待配对")
        charts.append(f'<section><h3>{label}</h3><p>配对样本（{count}/{len(names)}） · {summary}</p><ol>{"".join(bars)}</ol></section>')
    state = "已锁定" if frozen else "采集中"
    return f"""<section class="paired-chart" id="paired10">
        <h2>固定样本对比 · {len(names)} 篇研报 · {state}</h2>
        <p class="page-meta">Qwen4-Max 搭配 Qwen3.8-Flash 抽取，GLM 5.3 使用低强度推理。两组共用解析服务，解析总耗时含排队，可能命中缓存。
        汇总只计双方完成的样本，编译还要求切块一致。每篇取本轮最后一次尝试。</p>
        <div class="scatter-grid">{"".join(charts)}</div></section>"""


def _token_summary(rows: list[dict], label: str) -> str:
    reported, complete = [], []
    for row in rows:
        if (row.get("operation") == "query" and "stages" in row
                and not row["stages"].get("llm.chat", {}).get("calls")
                and all(value is None for value in row.get("tokens", {}).values())):
            reported.append(0)
            complete.append(0)
            continue
        total, full = _task_tokens(row)
        if total is None:
            continue
        reported.append(total)
        if full:
            complete.append(total)
    if not reported:
        return f"<small>{label}总 Token 暂无数据</small>"
    summary = ""
    if complete:
        kind, value = _lower_stat(complete)
        summary = (f'<h2 title="输入与输出 Token 之和，仅统计用量完整的成功任务">'
                   f'{label}总 Token {kind}</h2><strong>{value:,.2f}</strong><small>{len(complete)} 次</small>')
    if len(complete) < len(rows):
        summary += f'<small>{len(rows) - len(complete)} 次用量不完整</small>'
        if len(reported) > len(complete):
            kind, value = _lower_stat(reported)
            summary += f'<small>已上报{kind} {value:,.2f} Token · {len(reported)} 次</small>'
    return summary


def _performance_views(scope: Scope, embedding: bool = False) -> str:
    pages = (("/wiki/performance", "性能总览"), ("/wiki/performance/embedding", "Embedding 统计"))
    return '<div class="usage-links">' + "".join(
        f'<a href="{escape(_scoped_url(path, scope))}" aria-current="{str(bool(index) == embedding).lower()}">{title}</a>'
        for index, (path, title) in enumerate(pages)
    ) + "</div>"


def render_embedding_usage(scope: Scope | None, records: list[dict], questions: dict[str, str],
                           operation: str = "all") -> HTMLResponse:
    path = "/wiki/performance/embedding"
    navigation = _navigation(scope, active="/wiki/performance")
    form = _scope_form(scope, path)
    title = "Embedding 统计"
    if not scope:
        return _html(title, navigation, f"<h1>{title}</h1>{form}", page_class="performance-page")

    def complete(usage):
        return usage and not (usage["unknown_responses"] or usage["local"]["missing"] or usage["upstream"]["missing"])

    def count(usage, key):
        return usage["local"][key] + usage["upstream"][key]

    cards = []
    for key, label in (("query", "问答"), ("compile", "编译")):
        completed = [r for r in records if r["operation"] == key and r["status"] == "completed"]
        usages = [r["embedding"] for r in completed if complete(r.get("embedding"))]
        values = [count(u, "tokens") for u in usages]
        average = f"{sum(values) / len(values):,.1f}" if values else "—"
        calls = [r.get("stages", {}).get("embedding.encode", {}).get("calls", 0) for r in completed]
        mean_calls = f"{sum(calls) / len(calls):,.1f}" if calls else "—"
        cards.append(f'<section class="metric-card"><h2>{label}平均 Token</h2><strong>{average}</strong>'
                     f'<small>完整上报 {len(values)} / {len(completed)} 次</small></section>'
                     f'<section class="metric-card"><h2>{label}平均本地调用</h2><strong>{mean_calls}</strong>'
                     f'<small>已完成 {len(calls)} 次</small></section>')

    filters = "".join(
        f'<a href="{escape(_scoped_url(path, scope))}&amp;operation={key}" aria-current="{str(key == operation).lower()}">{label}</a>'
        for key, label in (("all", "全部"), ("query", "问答"), ("compile", "编译"))
    )
    labels = {"compile": "编译", "query": "问答", "parse": "解析", "topic_merge": "聚类命名"}
    statuses = {"completed": "完成", "failed": "失败", "partial": "部分完成", "unchanged": "复用", "not_ready": "等待解析"}
    rows = []
    for row in records:
        key = row["operation"]
        stages = row.get("stages", {})
        enc = stages.get("embedding.encode", {})
        usage = row.get("embedding")
        if operation != "all" and key != operation:
            continue
        if key not in ("query", "compile") and not enc and not (usage and count(usage, "calls")):
            continue
        when = datetime.fromisoformat(row["started_at"]).astimezone(ZoneInfo("Asia/Shanghai"))
        name = questions.get(row.get("turn_id")) or row.get("doc_name") or row.get("doc_id")
        if not name:
            mode = {"documents": "文档检索", "wiki": "Wiki 检索", "lookup": "综合检索"}.get(row.get("mode"), labels.get(key, key))
            name = mode + " · " + (row.get("request_id") or row.get("id") or "")[:8]
        status = statuses.get(row["status"], row["status"])
        token_label = "未采集"
        detail = "历史记录"
        texts = requests = "—"
        if usage:
            total = count(usage, "tokens")
            texts = f'{count(usage, "texts"):,}'
            requests = f'{count(usage, "requests"):,}'
            if complete(usage):
                token_label = f"{total:,}"
                detail = f'本地 {usage["local"]["tokens"]:,} · 上游 {usage["upstream"]["tokens"]:,}'
            else:
                token_label = f'≥ {total:,}' if total else "未完整上报"
                detail = "上游未上报" if usage["unknown_responses"] else "批次用量缺失"
        duration = f'{enc["seconds"]:.2f} s' if enc else "—"
        rows.append(f'<tr><td>{escape(labels.get(key, key))} · {escape(status)}<small>{when:%m-%d %H:%M:%S}</small></td>'
                    f'<td>{escape(name)}</td><td><strong>{token_label}</strong><small>{detail}</small></td>'
                    f'<td>{texts}</td><td>{requests}</td><td>{enc.get("calls", 0)}<small>{duration}</small></td></tr>')
    table = ('<div class="embedding-table"><table><thead><tr><th>任务 / 时间</th><th>问题或文档</th>'
             '<th>Embedding Token</th><th>文本条数</th><th>API 请求</th><th>本地调用 / 耗时</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>') if rows else '<p class="empty">暂无对应的任务记录。</p>'
    return _html(title, navigation, f"""
      <div class="work-heading"><h1>性能统计</h1>
      <details><summary>知识库 {escape(scope.kb_id)}</summary>{form}</details></div>
      {_performance_views(scope, True)}
      <div class="metric-grid">{"".join(cards)}</div>
      <div class="scatter-section-header"><h2>单次用量</h2><div class="usage-links">{filters}</div></div>
      <p class="page-meta">取最近 100 条任务。仅用完整上报的成功任务计算平均 Token，未调用时计 0。旧记录仅有本地调用次数和耗时。</p>
      <details class="metric-notes"><summary>统计口径</summary><p class="page-meta">本地调用指 Wiki 后端执行向量化的次数，耗时按并发区间合并。文本条数、API 请求和 Token 包含检索服务已上报的用量。一次调用可拆成多批，请求数包含重试。上游未上报时这些计数仅代表已知部分。独立的原文索引构建、LLM 输入和输出不计入本表。</p></details>
      {table}""", page_class="performance-page")


def render_performance(scope: Scope | None, records: list[dict], *, compare_kb_id: str | None = None,
                       comparison: list[dict] | None = None, paired: tuple[dict, dict] | None = None,
                       reused_parse_times: list[float | None] | None = None) -> HTMLResponse:
    """显示本地测得的任务数据，并明确进程资源和阶段统计的口径。"""
    title = "性能统计"
    navigation = _navigation(scope, active="/wiki/performance")
    scope_form = _scope_form(scope, "/wiki/performance")
    if scope is None:
        return _html(title, navigation, f"<h1>{title}</h1>{scope_form}", page_class="performance-page")

    operations = {"parse": "解析", "compile": "编译", "query": "问答", "topic_merge": "聚类命名"}
    statuses = {"completed": "完成", "failed": "失败", "unchanged": "复用已有结果", "not_ready": "等待解析", "partial": "部分完成"}
    stage_labels = {
        "document.fast_pdf": "PDF 预扫描",
        "document.mineru_parse": "MinerU 解析", "document.builtin_parse": "本地解析与切块",
        "document.chart_ocr": "图表 OCR",
        "document.chunking": "切块", "document.chart_read": "图表读取",
        "ingest.dedup": "文档查重", "ingest.extract": "知识抽取", "ingest.match": "Wiki 匹配",
        "ingest.resolve": "归属与页面编译", "ingest.relations": "关系生成",
        "ingest.lint": "发布前巡检", "ingest.publish": "Milvus 写入",
        "query.retrieval": "检索", "query.answer": "回答生成", "query.citations": "引用校验",
        "wiki.search": "Milvus 检索通道", "llm.chat": "LLM 请求", "embedding.encode": "Embedding 请求",
    }

    def number(value, suffix=""):
        return "—" if value is None else f"{value:,.2f}{suffix}"

    resource_labels = {"wiki": "Wiki 后端", "mock_service": "Mock Service", "mineru": "MinerU",
                       "milvus": "Milvus", "docker:milvus-standalone": "Milvus",
                       "docker:milvus-minio": "MinIO", "docker:milvus-etcd": "etcd"}
    resource_statuses = {"partial": "部分采集", "unavailable": "未采集"}

    def resource_values(stats):
        status = resource_statuses.get(stats.get("status"), "")
        return (f'CPU <span class="metric-value">{number(stats.get("cpu_percent"), "%")}</span> · '
                f'<span class="metric-value">{number(stats.get("cpu_seconds"), " CPU s")}</span><br>'
                f'<small>内存峰值 <span class="metric-value">{number(stats.get("memory_peak_mib"), " MiB")}</span><br>'
                f'新增内存峰值 <span class="metric-value">{number(stats.get("memory_increase_peak_mib"), " MiB")}</span>'
                f'{" · " + status if status else ""}</small>')

    def resource_details(row):
        stats = row.get("related_resources")
        if stats is None:
            return '<small>历史记录未采集</small>'
        details = "".join(f'<li><strong>{escape(resource_labels.get(service, service.removeprefix("docker:")))}</strong><br>'
                          f'{resource_values(values)}</li>' for service, values in stats["services"].items())
        return (f'{resource_values(stats)}<details><summary>服务明细</summary>'
                f'<ul class="metric-stages">{details}</ul></details>')

    cards = []
    for operation, label in operations.items():
        matching = [row for row in records if row["operation"] == operation and row["status"] == "completed"]
        # 复用的原库计时仅作参考，不混入本库任务历史、散点图或本库汇总。
        reused = operation == "parse" and not matching and bool(reused_parse_times)
        times = reused_parse_times if reused else [_performance_seconds(row) for row in matching]
        samples = [seconds for seconds in times if seconds is not None]
        kind, value = _lower_stat(samples) if samples else ("", None)
        missing = len(times) - len(samples)
        extra = f'<small>{missing} 条历史记录缺少有效耗时</small>' if missing else ""
        label += "有效耗时" if operation in ("parse", "compile") else "耗时"
        label += kind
        if reused:
            extra = f'<small>复用原库 {len(times)} 篇解析结果</small>'
            if missing:
                extra += f'<small>{missing} 篇计时不完整，已排除</small>'
        if operation == "compile":
            extra += _token_summary(matching, "每篇编译")
        elif operation == "query":
            extra += _token_summary(matching, "每问")
        recent_label = "最近有效样本" if times and times[0] is None else "最近一次"
        detail = f'{recent_label} {number(samples[0], " s")} · {len(samples)} 次' if samples else "暂无有效计时"
        cards.append(f'<section class="metric-card"><h2>{label}</h2><strong>{number(value, " s")}</strong>'
                     f'<small>{detail}</small>{extra}</section>')

    history = []
    for row in records:
        operation = operations.get(row["operation"], row["operation"])
        timestamp = datetime.fromisoformat(row["started_at"]).astimezone(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
        status = statuses.get(row["status"], row["status"])
        stages = row["stages"]
        details = []
        for key, label in stage_labels.items():
            if key not in stages:
                continue
            seconds = stages[key]["seconds"]
            if key == "document.fast_pdf":
                seconds = (None if _parse_has_unmeasured_queue(row) else
                           max(0.0, seconds - stages.get("document.pdfium_queue", {}).get("seconds", 0)))
            details.append(f'<li>{label} <strong>{number(seconds, " s")}</strong>'
                           f' <small>({stages[key]["calls"]} 次)</small></li>')
        token_in, token_out = row["tokens"]["prompt_tokens"], row["tokens"]["completion_tokens"]
        calls = stages.get("llm.chat", {}).get("calls", 0)
        if calls:
            reported_in = f"{token_in:,}" if token_in is not None else "—"
            reported_out = f"{token_out:,}" if token_out is not None else "—"
            tokens = f'<span class="metric-value">{reported_in} / {reported_out}</span>'
        else:
            tokens = "未调用"
        memory = f'<span class="metric-value">{number(row["rss_peak_mib"], " MiB")}</span>'
        if row["rss_peak_mib"] is None:
            memory = f'<span class="metric-value">{number(row["lifetime_peak_mib"], " MiB")}</span><br><small>进程累计峰值</small>'
        document = escape(row.get("doc_name") or row.get("doc_id") or
                          ("聚类命名" if row["operation"] == "topic_merge" else
                           "文档检索" if row.get("mode") == "documents" else "问答"))
        if row.get("doc_id"):
            url = _scoped_url(f'/wiki/documents/{quote(row["doc_id"], safe="")}/view', scope)
            document = f'<a href="{escape(url)}">{document}</a>'
        dimensions = []
        if row["operation"] == "compile" and row.get("compile_config"):
            config = row["compile_config"]
            dimensions.append(f'{config["model"]} · 抽取 {config["extract_model"]}')
        if row["operation"] == "topic_merge" and "classified_wiki_count" in row:
            dimensions.append(f'{row["classified_wiki_count"]:,}/{row["wiki_count"]:,} 个 Wiki · {row["classified_topic_count"]:,}/{row["topic_count"]:,} 个社群/孤立页')
            if row.get("model"):
                dimensions.append(row["model"])
        if isinstance(row.get("document_page_count"), int):
            source = row.get("document_page_count_source")
            suffix = "（文档属性）" if source == "docx_metadata" else ""
            dimensions.append(f'{row["document_page_count"]:,} 页{suffix}')
        if isinstance(row.get("file_size_bytes"), int):
            dimensions.append(_file_size_label(row["file_size_bytes"]))
        dimension_html = f'<br><small>{escape(" · ".join(dimensions))}</small>' if dimensions else ""
        date, time = timestamp.split(" ")
        history.append(f'<tr><td><strong>{escape(operation)}</strong><br><small><time>{date}<br>{time}</time></small></td>'
                       f'<td>{document}<br><small>{escape(status)}</small>{dimension_html}</td>'
                       f'<td><span class="metric-value">{number(_performance_seconds(row), " s")}</span><details><summary>阶段明细</summary>'
                       f'<ul class="metric-stages">{"".join(details) or "<li>暂无阶段明细</li>"}</ul></details></td>'
                       f'<td><span class="metric-value">{number(row["cpu_percent"], "%")}</span><br>'
                       f'<small class="metric-value">{number(row["cpu_seconds"], " CPU s")}</small></td>'
                       f'<td>{memory}<br><small>{escape(row["service"])}</small></td>'
                       f'<td>{resource_details(row)}</td>'
                       f'<td>{tokens}</td></tr>')
    table = ('<div class="metrics-table"><table><thead><tr><th>任务 / 时间</th><th>对象 / 状态</th>'
             '<th>有效耗时</th><th>进程 CPU</th><th>进程峰值 RSS</th><th>任务相关服务资源</th><th>输入 / 输出 Token</th></tr></thead>'
             f'<tbody>{"".join(history)}</tbody></table></div>') if history else '<p class="empty">暂无记录，运行一次解析、编译、问答或聚类命名后刷新。</p>'
    fixed_comparison = paired and compare_kb_id == paired[0]["peer"]
    comparison_rows = paired[0]["rows"] if fixed_comparison else records
    if fixed_comparison:
        comparison = paired[1]["rows"]
    return _html(title, navigation, f"""
      <div class="work-heading"><h1>{title}</h1>
      <details><summary>知识库 {escape(scope.kb_id)}</summary>{scope_form}</details></div>
      {_performance_views(scope)}
      <div class="metric-grid">{''.join(cards)}</div>
      {_paired_chart(paired) if paired else ""}
      {_compile_comparison(scope, comparison_rows, compare_kb_id, comparison)}
      <section class="performance-charts" id="compile-tokens">
        <div class="scatter-section-header"><h2>文档规模与编译总 Token</h2></div>
        <div class="scatter-grid">
          {_performance_scatter(records, "pages", "页数与总 Token", "document_page_count", tokens=True)}
          {_performance_scatter(records, "size", "文件大小与总 Token", "file_size_bytes", tokens=True)}
        </div>
        <p class="page-meta scatter-note">每个点代表一次成功编译，合计输入和输出 Token。仅统计用量完整的记录。缺少页数的文档只计入文件大小图。</p>
      </section>
      <section class="performance-charts">
        <div class="scatter-section-header"><h2>文档规模与耗时</h2>
          <div class="scatter-legend"><span><i class="scatter-dot parse"></i>解析</span><span><i class="scatter-dot compile"></i>编译</span></div>
        </div>
        <div class="scatter-grid">
          {_performance_scatter(records, "pages", "耗时 vs. 页数", "document_page_count")}
          {_performance_scatter(records, "size", "耗时 vs. 文件大小", "file_size_bytes")}
        </div>
        <p class="page-meta scatter-note">仅统计拥有完整有效耗时的已完成任务。无固定页数的文档只计入文件大小图。</p>
      </section>
      <section><h2>最近 100 次任务</h2>
      <details class="metric-notes"><summary>查看统计口径</summary><p class="page-meta">耗时和 Token 的单次用量汇总按组分别展示平均数与中位数中的较小值，相等时展示中位数。每篇编译和每问分别按成功任务汇总输入与输出 Token，重复编译分别计数，未调用模型的问答计 0，用量不完整的任务不计入主指标。解析有效耗时为后端实测处理时间，扣除 MinerU 和 PDFium 名额等待。其他任务采用实测经过时间。历史解析记录缺少完整计时时不纳入耗时统计。并行阶段按时间区间合并，服务调用与阶段可能重叠。CPU 为平均核占用率（100% 表示一核，CPU s 为累计核秒）。相关服务包含 Wiki、Mock 及其子进程，解析时采集已配置的 MinerU，编译和问答时采集已配置的 Milvus 容器及依赖。进程内存按 RSS 采集，容器内存扣除可回收文件缓存。内存总峰值为同一轮采样的服务内存之和的最大值，新增内存峰值以任务开始前的采样为基线。服务空闲占用与并发任务的共享消耗也会计入。部分采集表示存在无法完整测量的服务或进程，汇总仅含可测部分。远程模型内部资源需由其服务端采集。Token 为模型响应报告的用量。聚类命名只统计模型为已有社群或孤立页命名的耗时，不含聚类计算。全部命中缓存时不记录任务。</p></details>
      {table}</section>
    """, page_class="performance-page")


def _source_document_link(scope: Scope, page_id: str, doc_id: str, number: int, refs: list[SourceRef],
                          titles: dict[SourceRef, str], previews: dict[SourceRef, str]) -> str:
    url = _wiki_source_url(scope, page_id, doc_id)
    name = next((titles[ref] for ref in refs if ref in titles), None)
    label = escape(name or "来源文档暂不可用")
    preview_ref = next((ref for ref in refs if previews.get(ref)), None)
    preview = ""
    if preview_ref:
        snippet = previews[preview_ref]
        preview = (f'<p class="source-preview">{escape(snippet[:180])}{"…" if len(snippet) > 180 else ""}</p>'
                   f'<a class="source-preview-link" href="{escape(url)}#cited-chunks">查看原文片段 ↗</a>')
    return f'<li><span class="source-number">[{number}]</span> <a href="{escape(url)}">{label}</a> <small>{len(refs)} 个 Chunk</small>{preview}</li>'


def _render_connections(scope: Scope, page: WikiPage, connections: list[tuple[Relation, str]]) -> str:
    if not connections:
        return ""
    rows = []
    for edge, title in connections:
        edge = canonical_relation(edge)
        # 两端页面展示同一条边的原方向。
        outgoing = edge.from_page_id == page.page_id
        other_id = edge.to_page_id if outgoing else edge.from_page_id
        other = f'<a href="{escape(wiki_url(scope, page_id=other_id))}">{escape(title)}</a>'
        current = f"<strong>{escape(page.title)}</strong>"
        start, end = (current, other) if outgoing else (other, current)
        # 已知英文类型映射为中文。未收录的英文类型保留提示，中文类型直接展示。
        relation_type = edge.relation_type
        translated = RELATION_TYPES[relation_type][0] if relation_type in RELATION_TYPES else None
        if translated is None:
            translated = relation_type if re.search(r"[\u4e00-\u9fff]", relation_type) else "相关关系"
        label = f'<span title="{escape(relation_type)}">{escape(translated)}</span>'
        evidence = " ".join(
            f'<a href="{escape(_document_chunk_url(scope, ref.doc_id, ref.chunk_id))}">原文 {escape(ref.chunk_id)}</a>'
            for ref in edge.sources if ref.kb_id == scope.kb_id
        )
        arrow = "↔" if relation_type in SYMMETRIC_TYPES else "→"
        rows.append(f'<li><p>{start} {arrow} {label} {arrow} {end}</p><p>{escape(edge.reason)} {evidence}</p></li>')
    return f'<section class="sources" aria-label="Wiki 页面关系"><h2>页面关系</h2><ul>{"".join(rows)}</ul></section>'


def _render_chart(scope: Scope, document: Document, chunk: Chunk) -> str:
    chart = chunk.chart
    if chart is None:
        return ""
    path, params = _document_chunk_url(scope, chunk.doc_id, chunk.chunk_id).split("?", 1)
    preview = escape(f"{path}/preview.png?{params}")
    figure_label = f"图表 {chart.figure_number}" if chart.figure_number is not None else "图表"
    title = escape(f"{figure_label} · {chart.title}")
    location = escape(f"{document.doc_name} · 第 {chart.page_number} 页")
    image = (f'<a href="{preview}" target="_blank" rel="noopener"><img src="{preview}" alt="{title}" loading="lazy"></a>'
             if chart.has_preview else "")
    if chart.points:
        rows = []
        for point in chart.points:
            axis = {"left": "左轴", "right": "右轴", "none": "—"}[point.axis]
            value = "—" if point.value is None else str(point.value)
            cells = "".join(f"<td>{escape(cell)}</td>" for cell in (point.period, point.indicator, value, point.unit, axis))
            rows.append(f"<tr>{cells}</tr>")
        data = (f'<div class="chart-data"><table aria-label="{title} 数据"><thead><tr>'
                "<th>时期</th><th>指标</th><th>数值</th><th>单位</th><th>坐标轴</th>"
                f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    elif chart.table_rows:
        rows = ["<tr>" + "".join(f"<td>{escape(cell)}</td>" for cell in row) + "</tr>" for row in chart.table_rows]
        data = (f'<div class="chart-data"><table aria-label="{title} 数据"><caption>MinerU 自动读数，需对照原图</caption>'
                f'<tbody>{"".join(rows)}</tbody></table></div>')
    else:
        data = "<p>暂无结构化读数。</p>"
    return f'''<figure class="wiki-chart">
      <figcaption><strong>{title}</strong><br><small>{location}</small></figcaption>
      {image}
      {data}
    </figure>'''


def _timeline_tabs(scope: Scope, page: WikiPage, titles: dict[SourceRef, str]) -> tuple[str, str]:
    facts = build_timeline(page.facts)
    if not facts:
        return "", ""
    rows = []
    kinds = set()
    statuses = {"planned": "计划", "forecast": "预测", "occurred": "已发生"}
    for fact in facts:
        event = fact.event
        kinds.add(event.kind)
        links = " ".join(
            f'<a target="_blank" rel="noopener" href="{escape(_document_chunk_url(scope, ref.doc_id, ref.chunk_id))}">'
            f'{escape(titles[ref])} ↗</a>'
            for ref in fact.sources if ref.kb_id == scope.kb_id and ref in titles
        )
        description = "" if event.title == fact.statement else f"<p>{escape(fact.statement)}</p>"
        rows.append(f"""
          <li data-year="{event.date[:4]}" data-kind="{escape(event.kind)}" data-important="{int(event.important)}">
            <span class="event-date">{event.date}</span>
            <div><small>{escape(event.kind)} · {statuses[event.status]}{" · 重大" if event.important else ""}</small>
              <h3>{escape(event.title)}</h3>{description}
              <div class="event-links">{links or "来源暂不可用"}</div>
            </div>
          </li>""")
    options = "".join(f"<option>{escape(kind)}</option>" for kind in sorted(kinds))
    tabs = f"""
        <div class="event-tabs" role="tablist" aria-label="词条内容">
          <button role="tab" id="overview-tab" aria-selected="true" aria-controls="overview">知识概览</button>
          <button role="tab" id="timeline-tab" aria-selected="false" tabindex="-1" aria-controls="timeline">时间线 · {len(rows)}</button>
        </div>
        <section id="timeline" role="tabpanel" aria-labelledby="timeline-tab" hidden>
          <div class="event-tools">
            <select aria-label="时间范围"><option value="">全部时间</option><option value="1">今年</option>
              <option value="3">近三年（含今年）</option><option value="5">近五年（含今年）</option></select>
            <select aria-label="事件类型"><option value="">全部类型</option>{options}</select>
            <label><input type="checkbox"> 仅重大事件</label>
            <button type="button">最新优先 ↓</button>
          </div>
          <ol>{"".join(rows)}</ol><p role="status" hidden>没有符合条件的事件，请调整筛选条件。</p>
        </section>
        <div id="overview" role="tabpanel" aria-labelledby="overview-tab">"""
    return tabs, "</div>"


# 将页面正文、关联页面和来源预览组装成详情页 HTML 响应。
# 渲染 Wiki 正文和来源链接，保留当前知识库的访问范围。
def render_page(scope: Scope, page: WikiPage, doc_id: str | None = None, *,
                source_titles: dict[SourceRef, str] | None = None,
                connections: list[tuple[Relation, str]] | None = None,
                charts: list[tuple[Document, Chunk]] | None = None,
                terms: dict | None = None, source_previews: dict[SourceRef, str] | None = None) -> HTMLResponse:
    back = escape(wiki_url(scope, doc_id=doc_id))
    download = escape(wiki_url(scope, page_id=page.page_id, download=True))
    graph_url = escape(_scoped_url("/wiki/graph", scope) + "&pageId=" + quote(page.page_id, safe=""))
    groups = _group_source_refs(page)
    numbers = {doc_id: n for n, doc_id in enumerate(groups, 1)}
    titles = {ref: source_titles[ref] for refs in groups.values() for ref in refs
              if source_titles and ref in source_titles}
    previews = source_previews or {}
    sources = "".join(_source_document_link(scope, page.page_id, doc_id, numbers[doc_id], refs, titles, previews)
                      for doc_id, refs in groups.items())
    navigation = _navigation(scope)
    delete = _delete_button(wiki_url(scope, page_id=page.page_id), "删除 Wiki", page.title)
    # 正文与侧栏共用文档编号，角标仍直接跳到具体片段。
    reading = {"wiki_body": True, "citation_scope": scope, "page_id": page.page_id,
               "source_numbers": numbers, "passage_sources": PassageSources(page, titles, previews),
               "citation_titles": {(ref.kb_id, ref.doc_id, ref.chunk_id): title for ref, title in titles.items()}}
    if terms:
        reading.update(term_index=TermIndex(terms))
    body = _render_reading(page.content, reading)
    tabs, end_tabs = _timeline_tabs(scope, page, titles)
    figures = "".join(_render_chart(scope, document, chunk) for document, chunk in charts or [])
    chart_section = f'<section aria-label="图表证据"><h2>图表证据</h2>{figures}</section>' if figures else ""
    subtype = cached_page_subtypes(scope, [page])[page.page_id]
    return _html(page.title, navigation, f"""
      <div class="detail-layout" data-detail-id="{escape(page.page_id)}">
        <div class="detail-main">
          <div class="breadcrumb"><a href="{back}">Wiki</a> / <span id="detail-topic">{escape(page.page_type)}</span> / {escape(page.title)}</div>
          <h1>{escape(page.title)}</h1>
          <p class="page-meta"><span class="wiki-type">{escape(page.page_type)}</span> <span class="wiki-subtype">{escape(subtype)}</span> 版本 {page.version} · {_source_count_label(page)} · {len(connections or [])} 条关系</p>
          <div class="detail-actions"><a class="action secondary" href="{escape(wiki_url(scope))}&amp;view=industry&amp;root={quote(page.page_id, safe='')}">查看产业链</a><a class="action secondary" href="{download}">下载 Markdown</a><div data-delete-redirect="{back}">{delete}</div></div>
          {tabs}
          {reading.get("topics", "")}
          <article aria-label="{escape(page.title)}">{body}</article>
          {chart_section}
          {_render_connections(scope, page, connections or [])}
          {end_tabs}
          <section class="references" data-references="{escape(_scoped_url('/wiki/pages/' + quote(page.page_id, safe='') + '/references', scope))}">
            <h2>相关词条引用</h2><p class="page-meta" role="status">正在查找引用…</p>
          </section>
        </div>
        <aside class="detail-inspector">
          <section><h2>关联图谱</h2><div id="local-graph" class="local-graph"><p class="empty">正在读取关联…</p></div>
          <a href="{graph_url}">查看完整图谱 ↗</a></section>
          <section class="sources"><h2>原文引用</h2><ul>{sources or '<li class="empty">暂无来源</li>'}</ul></section>
        </aside>
      </div>
    """, page_class="detail-page")


def _document_actions(scope: Scope, document: Document, profile_html: str) -> str:
    base = f"/wiki/documents/{quote(document.doc_id, safe='')}"
    view = escape(_scoped_url(base + "/view", scope))
    actions = [f'<a class="action secondary" href="{view}" target="_blank" rel="noopener">查看原文</a>']
    if document.original_available:
        download = escape(_scoped_url(base + "/download", scope))
        actions.append(f'<a class="action secondary" href="{download}">下载原文件</a>')
    if 'id="document-profile"' in profile_html:
        actions.append(f'<button type="button" class="secondary" data-summary-download="{escape(document.doc_name)}">下载摘要</button>')
    return f'<div class="source-actions" data-profile-actions data-profile-download-label="下载摘要">{"".join(actions)}</div>'


def render_source(scope: Scope, document: Document, chunk: Chunk, *, page: WikiPage | None = None,
                  profile_html: str = "") -> HTMLResponse:
    back = escape(wiki_url(scope, page_id=page.page_id) if page else _scoped_url("/wiki/chat", scope))
    label = "返回 Wiki" if page else "返回知识库问答"
    location = " · ".join([document.doc_id, f"Chunk {chunk.chunk_id}", *chunk.heading_path])
    return _html(document.doc_name, _navigation(scope, active="/wiki/workspace"), f"""
      <a href="{back}">{label}</a>
      <h1>{escape(document.doc_name)}</h1>
      {_document_actions(scope, document, profile_html)}
      {profile_html}
      <h2>引用的原文片段</h2><p class="page-meta">{escape(location)}</p>
      {_render_chart(scope, document, chunk)}
      <article class="source-article" aria-label="原文片段">{render_readable_source(chunk.content, highlight=page.title if page else "")}</article>
    """)


def render_document_sources(scope: Scope, page: WikiPage, document: Document, *,
                            profile_html: str = "") -> HTMLResponse:
    """显示一篇来源文档的简介和当前 Wiki 实际引用的片段。"""
    refs = _group_source_refs(page)[document.doc_id]
    referenced = set(refs)
    chunks = sorted((chunk for chunk in document.citation_chunks if chunk.source_ref in referenced),
                    key=lambda chunk: (chunk.order, chunk.chunk_id))
    cards = []
    for chunk in chunks:
        heading = " · ".join(chunk.heading_path)
        cards.append(f'<section class="cited-chunk"><h3>Chunk {escape(chunk.chunk_id)}</h3>'
                     f'<p class="page-meta">{escape(heading)}</p>{_render_chart(scope, document, chunk)}'
                     f'{render_readable_source(chunk.content, highlight=page.title)}</section>')
    found = {chunk.source_ref for chunk in chunks}
    missing = [ref.chunk_id for ref in refs if ref not in found]
    unavailable = f'<p class="empty">暂不可用的片段：{escape("、".join(missing))}</p>' if missing else ""
    return _html(document.doc_name, _navigation(scope), f"""
      <a href="{escape(wiki_url(scope, page_id=page.page_id))}">返回 Wiki</a>
      <h1>{escape(document.doc_name)}</h1>
      <p class="page-meta">来源 Wiki：{escape(page.title)} · {len(refs)} 个引用 Chunk</p>
      {_document_actions(scope, document, profile_html)}
      {profile_html}
      <section class="sources" id="cited-chunks"><h2>当前 Wiki 引用的原文片段</h2>{unavailable}{''.join(cards)}</section>
    """)


def download_page(page: WikiPage) -> Response:
    # 保留中文标题，同时提供兼容旧客户端的 ASCII 文件名。
    title = page.title.replace("/", "-").replace("\\", "-")
    title = " ".join(title.split())[:100]
    filename = quote(f"{title or 'Wiki'}.md", safe="")
    return Response(page.content, media_type="text/markdown", headers={
        "Content-Disposition": f"attachment; filename=wiki.md; filename*=UTF-8''{filename}",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    })
