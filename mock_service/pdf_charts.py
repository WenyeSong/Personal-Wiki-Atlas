"""从 PDF 文字层定位图号，把单图裁片和文字交给视觉模型。"""

import asyncio
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from threading import Lock
from typing import Literal

import httpx
import pypdfium2 as pdfium
from pydantic import TypeAdapter, ValidationError

from app.clients.llm_client import LLMResponseError, call_llm
from app.config import get_settings
from app.models import ChartEvidence, ChartPoint
from app.utils.logger import timed_event
from app.utils.prompt_loader import load_prompt


_FIGURE = re.compile(r"(?P<label>图表[ \t]*(?P<number>[1-9][0-9]{0,4}))(?![0-9])")
_CONTENTS_LEADER = re.compile(r"[.．·…]{4,}\s*\d+\s*$")
_PDFIUM_LOCK = Lock()
_POINTS = TypeAdapter(list[ChartPoint])


@contextmanager
def _pdfium_slot():
    with timed_event("document.pdfium_queue"):
        _PDFIUM_LOCK.acquire()
    try:
        yield
    finally:
        _PDFIUM_LOCK.release()


@dataclass(frozen=True)
class ChartCrop:
    page_number: int
    figure_number: int | None
    title: str
    text: str
    png: bytes | None
    table_rows: tuple[tuple[str, ...], ...] = ()
    text_source: Literal["pdf", "mineru"] = "pdf"


def _label_boxes(text_page: pdfium.PdfTextPage, label: str) -> list[tuple[float, float, float]]:
    search = text_page.search(label)
    boxes = []
    try:
        while hit := search.get_next():
            index, count = hit
            first = text_page.get_charbox(index)
            last = text_page.get_charbox(index + count - 1)
            boxes.append((first[0], min(first[1], last[1]), max(first[3], last[3])))
    finally:
        search.close()
    return boxes


def _page_charts(page: pdfium.PdfPage, page_number: int) -> tuple[list[ChartCrop], str]:
    left, bottom, right, top = page.get_bbox()
    if page.get_rotation() or top <= bottom or right <= left:
        return [], ""
    text_page = page.get_textpage()
    text = text_page.get_text_bounded()
    headings = {}
    for line in text.splitlines():
        line = line.strip()
        if not _FIGURE.match(line) or _CONTENTS_LEADER.search(line):
            continue
        labels = list(_FIGURE.finditer(line))
        for i, label in enumerate(labels):
            title = line[label.end():labels[i + 1].start() if i + 1 < len(labels) else len(line)].strip()[:240]
            if not title:
                continue
            for x, baseline, upper in _label_boxes(text_page, label["label"]):
                # 核对文字层的实际字框，确保用的是标题行上的图号。
                positioned = text_page.get_text_bounded(x - 3, baseline - 2, right, upper + 2).strip()
                if "".join(positioned.split()).startswith("".join((label["label"] + title).split())):
                    headings[int(label["number"])] = (x, upper, title)

    if not headings:
        return [], ""
    rows = []
    for number, (x, upper, title) in sorted(headings.items(), key=lambda item: -item[1][1]):
        # 横向并排的标题属于同一行，各自使用对应的列边界与来源行。
        if not rows or rows[-1][0][2] - upper > 18:
            rows.append([])
        rows[-1].append((number, x, upper, title))
    footers = [(x, lower) for label in ("资料来源", "数据来源") for x, lower, _ in _label_boxes(text_page, label)]
    crops, prose = [], []
    previous_bottom = top
    for index, row in enumerate(rows):
        columns = sorted(row, key=lambda item: item[1])
        next_top = rows[index + 1][0][2] + 4 if index + 1 < len(rows) else bottom
        row_top = min(top, row[0][2] + 4)
        row_bottom = row_top
        for column, (number, x, upper, title) in enumerate(columns):
            crop_left = left if column == 0 else x - 4
            crop_right = columns[column + 1][1] - 4 if column + 1 < len(columns) else right
            if crop_right - crop_left < 40:
                continue
            footer = max((y for fx, y in footers if crop_left <= fx < crop_right and next_top + 5 < y < upper - 25),
                         default=None)
            crop_bottom = max(next_top, footer - 3) if footer is not None else next_top
            if row_top - crop_bottom < 28:
                continue
            cropped_text = text_page.get_text_bounded(crop_left, crop_bottom, crop_right, row_top).strip()
            scale = min(3, 1800 / max(crop_right - crop_left, row_top - crop_bottom))
            bitmap = page.render(scale=scale, crop=(crop_left - left, crop_bottom - bottom, right - crop_right, top - row_top))
            try:
                with BytesIO() as image:
                    bitmap.to_pil().save(image, format="PNG")
                    crops.append(ChartCrop(page_number, number, title, cropped_text, image.getvalue()))
            finally:
                bitmap.close()
            row_bottom = min(row_bottom, crop_bottom)
        if row_bottom < row_top:
            if previous_bottom > row_top:
                prose.append(text_page.get_text_bounded(left, row_top, right, previous_bottom).strip())
            previous_bottom = row_bottom
    if crops and previous_bottom > bottom:
        prose.append(text_page.get_text_bounded(left, bottom, right, previous_bottom).strip())
    return crops, "\n\n".join(part for part in prose if part)


def crop_pdf_charts(content: bytes) -> tuple[list[ChartCrop], dict[int, str]]:
    crops, prose = [], {}
    # PDFium 调用由同一进程的上传任务共享，使用锁避免并发调用原生库。
    with _pdfium_slot(), pdfium.PdfDocument(content) as document:
        for page_number, page in enumerate(document, 1):
            try:
                found, remaining = _page_charts(page, page_number)
                if found:
                    crops.extend(found)
                    prose[page_number] = remaining
            finally:
                page.close()
    return crops, prose


# 从一组图表截图中提取信息，返回可供检索和引用的图表证据列表。
async def read_chart_evidence(crops: list[ChartCrop]) -> list[ChartEvidence]:
    settings = get_settings()
    prompt = load_prompt("pdf_chart.md")
    semaphore = asyncio.Semaphore(2)

    async def read(crop: ChartCrop) -> ChartEvidence:
        identity = {"page_number": crop.page_number, "figure_number": crop.figure_number, "title": crop.title,
                    "table_rows": crop.table_rows, "has_preview": crop.png is not None}
        if crop.png and settings.vision_model and settings.vision_base_url:
            async with semaphore:
                try:
                    with timed_event("document.chart_read", page=crop.page_number, figure=crop.figure_number) as event:
                        text_field = "mineru_draft_text" if crop.text_source == "mineru" else "pdf_text"
                        result = await call_llm(prompt, json.dumps({
                            "figure_number": crop.figure_number, "page_number": crop.page_number, "title": crop.title,
                            text_field: crop.text[:12000],
                        }, ensure_ascii=False), image_png=crop.png, max_output_tokens=4000)
                        points = _POINTS.validate_python(result.get("points"))
                        evidence = ChartEvidence(**identity, points=points)
                        event.update(points=len(points))
                        return evidence
                except (httpx.HTTPError, LLMResponseError, ValidationError):
                    # 单图识别失败时仍保存原图和文字层，其他图表继续解析。
                    pass
        return ChartEvidence(**identity)

    return await asyncio.gather(*(read(crop) for crop in crops))
