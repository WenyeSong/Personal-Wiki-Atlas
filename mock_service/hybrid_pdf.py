"""快速读取 PDF 文字层，只将真正含图表或缺失文字层的页面交给 MinerU。"""

import re
from io import BytesIO

import pypdfium2 as pdfium
from pypdfium2 import raw

from mock_service.document_parser import Section
from mock_service.pdf_charts import _pdfium_slot


# 仅匹配图/图表标题；纯文字“表 N / Table N”已由 PDFium 文字层直接提取，无需送入本机 VLM。
_FIGURE_CAPTION = re.compile(r"^\s*(?:图表|图|fig(?:ure)?\.?)\s*\d+", re.I)
_CONTENTS_LEADER = re.compile(r"[.．·…]{4,}\s*\d+\s*$")
_TOC_HEADING = re.compile(r"^\s*(?:目录|图表目录|contents|list\s+of\s+(?:figures|tables))\s*$", re.I)


def is_garbled_text(text: str) -> bool:
    return not text or text.count("\ufffd") > len(text) * 0.05


def _needs_mineru(page: pdfium.PdfPage, text: str) -> bool:
    if is_garbled_text(text):
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    is_toc_page = any(_TOC_HEADING.match(line) for line in lines[:8])
    has_figure_caption = any(
        _FIGURE_CAPTION.match(line) and not _CONTENTS_LEADER.search(line)
        for line in lines
    )

    width, height = page.get_size()
    has_content_image = False
    body_2d_paths = 0
    any_visual_element = False

    for obj in page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE, raw.FPDF_PAGEOBJ_PATH]):
        left, bottom, right, top = obj.get_bounds()
        if obj.type == raw.FPDF_PAGEOBJ_IMAGE:
            image_width, image_height = right - left, top - bottom
            # 忽略页眉横幅 Logo
            if len(text) >= 120 and bottom >= height * 0.84 and image_width >= image_height * 4.5:
                continue
            # 忽略有可选文字的 PPT 整页背景底图（铺满整页 >=92% 宽高）
            if len(text) >= 60 and image_width >= width * 0.92 and image_height >= height * 0.92:
                continue
            if image_width * image_height >= width * height * 0.03:
                any_visual_element = True
            if image_width * image_height >= width * height * 0.08:
                has_content_image = True
        else:
            # 排除页眉(>90%高)和页脚(<8%高)装饰线条
            if top <= height * 0.90 and bottom >= height * 0.08 and (right - left > 2 and top - bottom > 2):
                body_2d_paths += 1
                any_visual_element = True

    if has_content_image:
        return True

    if has_figure_caption:
        # 过滤无点号的纯文字“图表目录”页（整页长文本且没有任何图片或矢量绘图元素）
        if is_toc_page and not any_visual_element:
            return False
        if len(text) >= 600 and not any_visual_element:
            return False
        return True

    # 无图号且无插图时，仅当正文区存在密集矢量图元（如矢量绘制的柱线图，排除普通文本框/表格边框）才送 MinerU
    return body_2d_paths >= 120


# 分析输入的 PDF 字节，返回已解析的分段、待处理页码和交给 MinerU 的 PDF 字节。
def prepare_pdf(content: bytes) -> tuple[dict[int, list[Section]], list[int], bytes]:
    sections, selected = {}, []
    # PDFium calls must share the lock used by the existing PDF chart parser.
    with _pdfium_slot(), pdfium.PdfDocument(content) as document:
        for index in range(len(document)):
            page = document[index]
            try:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_bounded().strip()
                finally:
                    text_page.close()
                number = index + 1
                sections[number] = [Section(text, (f"第 {number} 页",))] if text else []
                if _needs_mineru(page, text):
                    selected.append(number)
            finally:
                page.close()
        if not selected:
            return sections, selected, b""
        if len(selected) == len(document):
            return sections, selected, content
        with pdfium.PdfDocument.new() as subset, BytesIO() as output:
            subset.import_pages(document, pages=[number - 1 for number in selected])
            subset.save(output)
            return sections, selected, output.getvalue()


# 根据各页解析结果和所选页码合并跨页表格，返回整理后的段落。
def join_table_continuations(pages: dict[int, list[Section]], selected: list[int]) -> list[Section]:
    """将快速路径页首的无表头数字续行接回上一页的 MinerU 表格。"""
    result = []
    parsed = set(selected)
    for number, sections in pages.items():
        if (number not in parsed and number - 1 in parsed and sections and result
                and result[-1].table_header and result[-1].heading_path[0] == f"第 {number - 1} 页"):
            table = result[-1]
            rows = table.text.splitlines()
            shape = _numeric_columns(rows[-1]) if rows else ()
            lines = sections[0].text.splitlines()
            # 至少两行同行宽、同百分号位置。允许短页眉，拒绝新表题和新表头。
            start = 0
            while (shape and start < min(3, len(lines)) and not _numeric_columns(lines[start])
                   and len(lines[start]) < 45 and not re.search(r"表|图|年份|公司|%|\d{4}E", lines[start])):
                start += 1
            end = start
            while shape and end < len(lines) and _numeric_columns(lines[end]) == shape:
                end += 1
            if end - start >= 2:
                path = (f"第 {number - 1}–{number} 页", *table.heading_path[1:])
                result[-1] = Section("\n".join([table.text, *lines[start:end]]), path, table.table_header)
                rest = "\n".join(lines[:start] + lines[end:])
                sections = [Section(rest, sections[0].heading_path), *sections[1:]]
        result.extend(sections)
    return result


def _numeric_columns(line: str) -> tuple[bool, ...]:
    fields = line.split()
    if len(fields) < 5 or not all(re.fullmatch(r"[-+−]?[\d,]+(?:\.\d+)?%?", x) for x in fields[1:]):
        return ()
    return tuple(x.endswith("%") for x in fields[1:])
