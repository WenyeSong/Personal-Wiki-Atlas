"""从上传文件中提取正文和章节，将内容切分为可供检索和引用的原文片段。

该实现供本地模拟服务使用，支持异步提交解析。
"""

import base64
import binascii
import re
from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePath
from zipfile import ZipFile

from bs4 import BeautifulSoup, Comment, NavigableString, Tag
from docx import Document as WordDocument
from docx.text.paragraph import Paragraph
from markdown_it import MarkdownIt
from pypdf import PdfReader

from app.config import get_settings
from app.models import Chunk, Scope
from mock_service.ocr import OCRError, recognize_text


CHUNK_TARGET_CHARS = 1024
CHUNK_OVERLAP_CHARS = 80
_CUT_BOUNDARIES = (re.compile(r"\n[ \t]*\n+"), re.compile(r"\n"), re.compile(r"[。！？；]|[.!?;](?=\s|$)"))
_HTML_HEADINGS = {f"h{level}": level for level in range(1, 7)}
_HTML_BLOCK_TAGS = {"p", "div", "section", "li", "br", "blockquote", "pre", "tr", "td", "th"}
_MARKDOWN = MarkdownIt("commonmark")


class DocumentParseError(ValueError):
    """可以向上传者展示的解析错误。"""


@dataclass(frozen=True)
class Section:
    text: str
    heading_path: tuple[str, ...] = ()
    table_header: str = ""


def _pdf_sections(content: bytes, prose: dict[int, str] | None = None) -> Iterator[Section]:
    reader = PdfReader(BytesIO(content))
    if reader.is_encrypted:
        raise DocumentParseError("暂不支持加密 PDF")
    has_text = False
    for number, page in enumerate(reader.pages, 1):
        if prose is not None and number in prose:
            has_text = True  # 已识别图表的页面允许只有图表证据。
            if remaining := prose[number]:
                yield Section(remaining, (f"第 {number} 页",))
            continue
        text = (page.extract_text() or "").strip()
        if not text and get_settings().mock_ocr_backend == "macos_vision":
            try:
                text = recognize_text(content, suffix=".pdf", page_number=number)
            except OCRError as exc:
                raise DocumentParseError(str(exc)) from exc
        if text:
            has_text = True
            yield Section(text, (f"第 {number} 页",))
    if not has_text:
        raise DocumentParseError("PDF 没有可提取的文字，扫描件需要 OCR")


def _word_sections(content: bytes) -> Iterator[Section]:
    with ZipFile(BytesIO(content)) as archive:
        if sum(item.file_size for item in archive.infolist()) > 50 * 1024 * 1024:
            raise DocumentParseError("DOCX 解压后的体积超过 50 MiB")
    document = WordDocument(BytesIO(content))
    headings: list[tuple[int, str]] = []
    paragraphs = []
    for block in document.iter_inner_content():
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style = block.style.name if block.style else ""
            heading = re.fullmatch(r"(?:Heading|标题)\s*([1-9])", style)
            if heading:
                if paragraphs:
                    yield Section("\n\n".join(paragraphs), tuple(title for _, title in headings))
                level = int(heading[1])
                headings = [(depth, title) for depth, title in headings if depth < level]
                headings.append((level, text))
                paragraphs = [text]
            else:
                paragraphs.append(text)
        else:
            paragraphs.extend("\t".join(cell.text for cell in row.cells) for row in block.rows)
    if paragraphs:
        yield Section("\n\n".join(paragraphs), tuple(title for _, title in headings))


def _html_sections(content: bytes) -> Iterator[Section]:
    soup = BeautifulSoup(content, "html.parser")
    for noise in soup.select("script, style, nav, footer, noscript, svg"):
        noise.decompose()
    main = (soup.select_one("#js_content") or soup.select_one(".article_content")
            or soup.select_one("article") or soup.select_one("main") or soup.body or soup)
    if not main.get_text(strip=True) and main.find("img"):
        images = main.find_all("img", src=True)
        for number, image in enumerate(images, 1):
            # 本地只识别随 HTML 上传的图片，避免从文档中的 URL 发起网络请求。
            match = re.fullmatch(r"data:image/(png|jpeg|webp);base64,(.+)", image["src"], re.IGNORECASE | re.DOTALL)
            if not match:
                raise DocumentParseError("HTML 正文使用外链图片，需要将图片内嵌后再解析")
            try:
                encoded = "".join(match[2].split())
                text = recognize_text(base64.b64decode(encoded, validate=True), suffix=f".{match[1].lower()}")
            except OCRError as exc:
                raise DocumentParseError(str(exc)) from exc
            except binascii.Error as exc:
                raise DocumentParseError("HTML 内嵌图片数据无效") from exc
            if text:
                yield Section(text, (f"图片 {number} · OCR",))
        return
    headings: list[tuple[int, str]] = []
    lines = []
    inline = []
    for node in main.descendants:
        if isinstance(node, Tag) and node.name in _HTML_BLOCK_TAGS | _HTML_HEADINGS.keys():
            if paragraph := " ".join("".join(inline).split()):
                lines.append(paragraph)
            inline.clear()
            if node.name in _HTML_HEADINGS:
                if lines:
                    yield Section("\n\n".join(lines), tuple(title for _, title in headings))
                level = _HTML_HEADINGS[node.name]
                title = node.get_text(" ", strip=True)
                headings = [(depth, name) for depth, name in headings if depth < level]
                headings.append((level, title))
                lines = [title] if title else []
        elif isinstance(node, NavigableString) and not isinstance(node, Comment):
            if node.find_parent(list(_HTML_HEADINGS)) is None:
                inline.append(str(node))
    if paragraph := " ".join("".join(inline).split()):
        lines.append(paragraph)
    if lines:
        yield Section("\n\n".join(lines), tuple(title for _, title in headings))


def _markdown_sections(text: str) -> Iterator[Section]:
    lines = text.splitlines(keepends=True)
    tokens = _MARKDOWN.parse(text)
    headings: list[tuple[int, str]] = []
    start = 0
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.map is None:
            continue
        position = token.map[0]
        if position > start:
            yield Section("".join(lines[start:position]), tuple(title for _, title in headings))
        level = int(token.tag[1:])
        headings = [(depth, title) for depth, title in headings if depth < level]
        headings.append((level, tokens[index + 1].content))
        start = position
    yield Section("".join(lines[start:]), tuple(title for _, title in headings))


# 根据文件名选择解析方式，从文件字节中逐段产出正文。
def parse_sections(filename: str, content: bytes) -> Iterator[Section]:
    """按文件格式返回正文段落及定位信息，解析阶段不访问外部 URL。"""
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        yield from _pdf_sections(content)
    elif suffix == ".docx":
        yield from _word_sections(content)
    elif suffix in {".html", ".htm"}:
        yield from _html_sections(content)
    elif suffix in {".txt", ".md"}:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentParseError("TXT 和 Markdown 请使用 UTF-8 编码") from exc
        if suffix == ".md":
            yield from _markdown_sections(text)
        else:
            yield Section(text)
    else:
        raise DocumentParseError("不支持此文件格式")


def split_section(text: str, previous_tail: str = "") -> Iterator[str]:
    """优先沿段落切到长度上限内，带上上一块尾部的重叠文本。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return
    if previous_tail:
        text = f"{previous_tail}\n\n{text}"
    start = 0
    while start < len(text):
        end = min(start + CHUNK_TARGET_CHARS, len(text))
        if end < len(text):
            for pattern in _CUT_BOUNDARIES:
                boundaries = list(pattern.finditer(text, start + CHUNK_TARGET_CHARS // 2, end))
                if boundaries:
                    end = boundaries[-1].end()
                    break
        yield text[start:end]
        if end == len(text):
            break
        start = end - CHUNK_OVERLAP_CHARS


def parse_document(scope: Scope, doc_id: str, filename: str, content: bytes,
                   *, pdf_prose: dict[int, str] | None = None) -> list[Chunk]:
    """生成与现有 A01、R02、Wiki Ingest 兼容的、有序的 Chunk。"""
    sections = _pdf_sections(content, pdf_prose) if pdf_prose else parse_sections(filename, content)
    chunks = chunks_from_sections(scope, doc_id, sections)
    if not chunks and not pdf_prose:
        raise DocumentParseError("文件中没有可用正文")
    return chunks


def _table_parts(section: Section) -> Iterator[str]:
    """按整行拆表。单行超长时保留原行，避免切断单元格。"""
    header = section.table_header
    part = header
    for row in section.text.splitlines():
        if part != header and len(part) + 1 + len(row) > CHUNK_TARGET_CHARS:
            yield part
            part = header
        part += "\n" + row
    yield part


# 将解析出的段落按切分规则转换成可检索的原文片段。
def chunks_from_sections(scope: Scope, doc_id: str, sections: Iterator[Section]) -> list[Chunk]:
    """正文之间保留尾部重叠，独立表格只重复标题与表头。"""
    chunks = []
    tail = ""
    for section in sections:
        path = list(section.heading_path)
        if section.table_header:
            parts = list(_table_parts(section))
            path.append(f"数据表 {len(chunks) + 1} · 共 {len(parts)} 块")
        else:
            parts = split_section(section.text, tail)
        for text in parts:
            order = len(chunks) + 1
            chunks.append(Chunk(doc_id=doc_id, kb_id=scope.kb_id, chunk_id=str(order), order=order,
                                heading_path=path, content=text))
            tail = "" if section.table_header else text[-CHUNK_OVERLAP_CHARS:]
    return chunks
