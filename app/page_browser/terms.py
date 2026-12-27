"""识别正文中指向其他 Wiki 页面的术语，为这些术语生成自动链接和反向引用。

两个方向使用相同的名称消歧规则和段落编号。
"""
import re
from collections import defaultdict
from urllib.parse import parse_qs, unquote, urlsplit

from markdown_it.token import Token

from app.storage.wiki_store import is_constituent_name


# 汇总标题、别名和括号内的英文名，去除重复项和不适合独立链接的名称。
def names_for(page):
    names = [page["title"], *page.get("aliases", [])]
    for name in names.copy():
        pair = re.fullmatch(r"(.+?)[（(]([A-Za-z][A-Za-z0-9 &./-]{1,79})[)）]", name)
        if pair:
            names.extend(pair.groups())
    return list(dict.fromkeys(n.strip() for n in names if n.strip() and not is_constituent_name(page["title"], [n])))


class TermIndex:
    def __init__(self, pages):
        owners = defaultdict(set)
        self.pages = pages
        for pid, page in pages.items():
            for name in names_for(page):
                if len(name) >= 2:
                    owners[name.casefold()].add(pid)
        self.ids = {name: next(iter(ids)) for name, ids in owners.items() if len(ids) == 1}
        def word(name):
            start = r"(?<![a-z0-9_])" if name[0].isascii() and name[0].isalnum() else ""
            end = r"(?![a-z0-9_])" if name[-1].isascii() and name[-1].isalnum() else ""
            return start + re.escape(name) + end
        alternatives = "|".join(map(word, sorted(owners, key=len, reverse=True))) or r"(?!)"
        self.pattern = re.compile(r"\[\[([^\[\]\n]+)\]\]|" + alternatives, re.I | re.ASCII)

    def target(self, href, scope):
        try:
            url = urlsplit(href)
        except ValueError:
            return None
        if url.scheme or url.netloc or not url.path.startswith("/wiki/pages/"):
            return None
        query = parse_qs(url.query, keep_blank_values=True)
        if query.get("userId", [scope.user_id]) != [scope.user_id] or query.get("kbId", [scope.kb_id]) != [scope.kb_id]:
            return None
        return unquote(url.path[len("/wiki/pages/"):])

    # 扫描输入的 Markdown 标记，逐段产出锚点、链接、提及的词条和文本。
    def scan(self, tokens, scope, source, url_for=None):
        """返回每段的原始链接、纯文本提及和上下文。仅渲染当前页时插入链接。"""
        for number, block in enumerate(tokens):
            if block.type != "inline":
                continue
            links, mentions, output = {}, {}, []
            offset = 0
            inside = False
            anchor = f"wiki-block-{number}"
            if url_for:
                marker = Token("html_inline", "", 0)
                marker.content = f'<span id="{anchor}" class="term-anchor"></span>'
                output.append(marker)
            for token in block.children or []:
                position = offset
                offset += len(token.content)
                if token.type == "link_open":
                    inside = True
                    target = self.target(token.attrGet("href") or "", scope)
                    if target in self.pages:
                        links.setdefault(target, position)
                        if url_for:
                            fragment = urlsplit(token.attrGet("href")).fragment
                            token.attrSet("href", url_for(target) + ("#" + fragment if fragment else ""))
                            self.decorate(token, target)
                elif token.type == "link_close":
                    inside = False
                if inside or token.type != "text":
                    output.append(token)
                    continue
                start = 0
                for match in self.pattern.finditer(token.content):
                    label = (match[1] or match[0]).strip()
                    pid = self.ids.get(label.casefold())
                    if not pid or pid == source:
                        continue
                    bucket = links if match[1] else mentions
                    bucket.setdefault(pid, position + match.start())
                    if url_for:
                        output.append(Token("text", "", 0, content=token.content[start:match.start()]))
                        link = Token("link_open", "a", 1, attrs={"href": url_for(pid)})
                        self.decorate(link, pid)
                        output.extend([link, Token("text", "", 0, content=label), Token("link_close", "a", -1)])
                        start = match.end()
                if start:
                    token.content = token.content[start:]
                output.append(token)
            if url_for:
                block.children = output
            if links or mentions:
                yield anchor, links, mentions, "".join(t.content for t in block.children)

    def decorate(self, token, pid):
        page = self.pages[pid]
        token.attrSet("class", "wiki-term")
        token.attrSet("data-term", page["title"])
        summary = page.get("summary") or "暂无摘要，点击阅读完整词条。"
        token.attrSet("data-definition", summary[:180] + ("…" if len(summary) > 180 else ""))
