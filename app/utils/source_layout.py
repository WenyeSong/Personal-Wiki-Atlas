"""整理原文切块的段落和排版，供用户阅读，同时保留原始文本用于引用与校验。"""

import re
from html import escape


# 金融研报常用 Wingdings/Symbol 私用区项目符号。只处理行首明确的列表标记。
_BULLET = re.compile(r"^(?:[•●▪◦◆■]|[\uf06e\uf0b7\uf0a7\uf0d8\uf0fc](?=\s)|[-*](?=\s))\s*")
_LABEL = re.compile(r"^([\u3400-\u9fffA-Za-z][\u3400-\u9fffA-Za-z0-9 &./（）()_-]{0,22}[：:])(?!//)\s*(.+)$")
_PARAGRAPH_END = re.compile(r"[。！？；.!?;：:]\s*[”’」』）)]?$")
_NUMBERED = re.compile(r"^(?:\d+[.、]\s*|[一二三四五六七八九十]+、|[（(]\d+[）)])")
_CJK = re.compile(r"[\u3400-\u9fff]")


def _join_wrapped_line(previous: str, line: str) -> str:
    # 中文 PDF 的软换行可以直接接续；英文及数字间保留空格，防止数值拼接。
    separator = "" if _CJK.fullmatch(previous[-1]) and _CJK.fullmatch(line[0]) else " "
    return previous + separator + line


def _source_text(value: str, highlight: str) -> str:
    if not highlight or highlight not in value:
        return escape(value)
    mark = f'<mark class="wiki-highlight">{escape(highlight)}</mark>'
    return mark.join(escape(part) for part in value.split(highlight))


# 将原文按版式转换为 HTML，可按传入的高亮条件标记相关内容。
def render_source_layout(text: str, *, highlight: str = "") -> str:
    """按段落、显式项目符号、短标签与制表符表格生成经过转义的阅读 HTML。"""
    blocks: list[tuple[str, str, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            if blocks and blocks[-1][0] != "break":
                blocks.append(("break", "", ""))
            continue
        bullet = _BULLET.match(line)
        if bullet and line[bullet.end():]:
            blocks.append(("bullet", "", line[bullet.end():]))
            continue
        if "\t" in raw_line:
            blocks.append(("table", "", raw_line.strip(" \r\n")))
            continue
        labeled = _LABEL.match(line)
        if labeled:
            blocks.append(("keyed", labeled[1], labeled[2]))
            continue
        if _NUMBERED.match(line):
            blocks.append(("paragraph", "", line))
            continue
        if blocks and blocks[-1][0] in {"paragraph", "keyed", "bullet"} and not _PARAGRAPH_END.search(blocks[-1][2]):
            kind, label, previous = blocks[-1]
            blocks[-1] = kind, label, _join_wrapped_line(previous, line)
        else:
            blocks.append(("paragraph", "", line))

    def format_text(value: str) -> str:
        return _source_text(value, highlight)

    html = []
    index = 0
    while index < len(blocks):
        kind, label, value = blocks[index]
        if kind == "break":
            index += 1
            continue
        if kind == "bullet":
            items = []
            while index < len(blocks) and blocks[index][0] == "bullet":
                items.append(f"<li>{format_text(blocks[index][2])}</li>")
                index += 1
            html.append(f'<ul class="source-list">{"".join(items)}</ul>')
            continue
        if kind == "table":
            rows = []
            while index < len(blocks) and blocks[index][0] == "table":
                rows.append(blocks[index][2].split("\t"))
                index += 1
            if len(rows) > 1 and len({len(row) for row in rows}) == 1:
                cells = ["<tr>" + "".join(f"<td>{format_text(cell.strip())}</td>" for cell in row) + "</tr>" for row in rows]
                html.append(f'<div class="source-table"><table><tbody>{"".join(cells)}</tbody></table></div>')
            else:
                original = "\n".join("\t".join(row) for row in rows)
                html.append(f'<pre class="source-table-text">{format_text(original)}</pre>')
            continue
        if kind == "keyed":
            html.append(f'<p class="source-keyed"><strong>{format_text(label)}</strong>{format_text(value)}</p>')
        else:
            html.append(f'<p>{format_text(value)}</p>')
        index += 1
    return "".join(html)


def render_readable_source(text: str, *, highlight: str = "") -> str:
    """阅读版与完整解析原文同时可用，不修改原始 Chunk。"""
    return (f'<div class="source-reading">{render_source_layout(text, highlight=highlight)}</div>'
            '<details class="source-raw"><summary>查看解析原文</summary>'
            f'<pre class="source-text">{_source_text(text, highlight)}</pre></details>')
