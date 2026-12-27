"""知识巡检与已保存的合并方案。页面只读，写入复用现有确认接口。"""
from datetime import datetime
from html import escape
from uuid import UUID
from zoneinfo import ZoneInfo

from app.models import LintIssue, LintReport, Scope, WikiPage
from app.storage.wiki_store import merged_page_target
from .browser import _html, _navigation, _scope_form, _scoped_url, wiki_url


def _page_link(scope, pages, pid):
    if not pid:
        return ""
    page = pages.get(pid)
    if not page:
        return f'{escape(pid)}（页面已不存在）'
    url = escape(wiki_url(scope, page_id=pid))
    return f'<a href="{url}" target="_blank" rel="noopener">{escape(page.title)}</a>'


def _proposal(scope: Scope, issue: LintIssue, pages: dict[str, WikiPage]) -> str:
    proposal = issue.merge_proposal
    versions = proposal.page_versions
    primary = issue.suggested_primary_page_id
    subtopic = issue.code == "subtopic"
    if len(versions) != 2 or (subtopic and primary not in versions):
        return '<p>方案信息不全，请重新巡检。</p>'
    cards, options = [], []
    stale = False
    for pid, version in versions.items():
        page = pages.get(pid)
        if not page:
            return '<p>页面已不存在，请重新巡检。</p>'
        target = merged_page_target(page)
        if target in versions:
            return f'<p>已合并至 {_page_link(scope, pages, target)}，旧链接仍可使用。</p>'
        stale |= bool(target) or page.version != version
        brief = page.summary or page.content
        summary = escape(brief[:160]) + ('…' if len(brief) > 160 else '')
        role = ('主页面' if pid == primary else '子主题') if subtopic else ('建议保留' if pid == primary else '候选页面')
        label = f'{page.title} · {pid[:8]}'
        cards.append(f'<div><small>{role} · {escape(pid[:8])} · v{page.version} · '
                     f'{len(set(ref.doc_id for ref in page.sources))} 份来源</small>'
                     f'<h3>{_page_link(scope, pages, pid)}</h3><p>{summary}</p></div>')
        if not subtopic or pid == primary:
            selected = ' selected' if pid == primary else ''
            options.append(f'<option value="{escape(pid)}"{selected}>{escape(label)}</option>')
    result = f'<div class="lint-pair">{"".join(cards)}</div>'
    if stale:
        return result + '<p>页面版本已变化，请重新巡检后再确认。</p>'
    action = '将子主题归入主页面的章节' if subtopic else '合并两页的正文、别名、引用和关系'
    return result + f'''<form data-proposal="{proposal.proposal_id}">
        <p>{action}。另一页将归档，旧链接会跳转至主页面。</p>
        <div class="lint-tools"><label>保留主页面
        <select name="primary" {"disabled" if subtopic else ""}>{"".join(options)}</select></label>
        <button type="submit">确认合并</button></div>
        <div role="status"></div></form>'''


def _issues(scope, report, pages):
    reviews, notices, orphans = [], [], []
    for issue in report.issues:
        if issue.code == 'orphan':
            orphans.append(f'<li>{_page_link(scope, pages, issue.page_id)}</li>')
            continue
        title = escape(issue.message)
        suggestion = escape(issue.suggestion or '')
        if issue.merge_proposal and issue.code in {'duplicate', 'subtopic'}:
            reviews.append(f'<section class="lint-review"><h3>{title}</h3><p>{suggestion}</p>'
                           f'{_proposal(scope, issue, pages)}</section>')
        else:
            links = ' · '.join(_page_link(scope, pages, pid) for pid in
                               (issue.page_id, issue.related_page_id) if pid)
            severity = '错误' if issue.severity == 'error' else '警告'
            notices.append(f'<li><strong>{severity} · {title}</strong> {links}<p>{suggestion}</p></li>')
    errors = sum(i.severity == 'error' for i in report.issues)
    result = f'<p class="lint-count">{errors} 条错误　{len(report.issues)-errors} 条警告　{len(reviews)} 条合并方案</p>'
    if not report.issues:
        return result + '<p>本次巡检未发现问题。</p>'
    if reviews:
        result += '<h2>合并方案</h2>' + ''.join(reviews)
    if notices:
        result += f'<h2>其他问题 · {len(notices)}</h2><ul>{"".join(notices)}</ul>'
    if orphans:
        result += f'''<details class="lint-orphans"><summary>孤立页面 · {len(orphans)}</summary>
            <p>这些页面没有关联。可按原文证据补充关系，也可独立保留，无需逐页确认。</p>
            <ul>{"".join(orphans)}</ul></details>'''
    return result


def render_lint(scope: Scope | None, history: list[tuple[datetime, UUID, bool]],
                report: LintReport | None, pages: dict[str, WikiPage]):
    nav = _navigation(scope, active="/wiki/lint")
    heading = '<h1>知识巡检</h1>'
    if not scope:
        return _html('知识巡检', nav, heading + _scope_form(None, '/wiki/lint'))
    rid = report.report_id if report else None
    body = f'''<div id="lint" data-user="{escape(scope.user_id)}" data-kb="{escape(scope.kb_id)}"
                data-report="{rid or ''}">
        <div class="lint-tools">{heading}<span>{escape(scope.kb_id)}</span>
        <button id="lint-run" type="button">运行全量巡检</button></div>
        <label class="checkbox-label"><input type="checkbox" id="lint-semantic">
        附加语义检查（调用大模型，耗时较长）</label>
        <div id="lint-status" role="status"></div>'''
    if report:
        options = []
        for stamp, key, ingest in history:
            when = stamp.astimezone(ZoneInfo("Asia/Shanghai")).strftime('%Y-%m-%d %H:%M:%S')
            label = '编译建议' if ingest else '全量巡检'
            selected = ' selected' if key == rid else ''
            options.append(f'<option value="{key}"{selected}>{when} · {label}</option>')
        raw = escape(_scoped_url(f"/wiki/lint/reports/{rid}", scope))
        body += f'''<div class="lint-tools lint-history"><label>历史报告
            <select id="lint-history">{"".join(options)}</select></label>
            <a href="{raw}" target="_blank" rel="noopener">查看原始 JSON</a></div>'''
        body += _issues(scope, report, pages)
    else:
        body += '<p class="lint-history">当前知识库还没有报告。运行全量巡检可检查页面关联、重复名称和原文引用。</p>'
    return _html('知识巡检', nav, body + '</div>', page_class='lint-page')
