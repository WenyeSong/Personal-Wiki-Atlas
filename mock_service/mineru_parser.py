"""把自托管 MinerU 3.x 的分块及图表转换为 Wiki 原文证据。"""

import base64
import binascii
import json
import hashlib
import re
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile

import httpx
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt
from PIL import Image

from app.config import get_settings
from app.utils.logger import timed_event
from mock_service.document_parser import DocumentParseError, Section
from mock_service.pdf_charts import ChartCrop


_FIGURE_TITLE = re.compile(r"^\s*(?:图表|图|fig(?:ure)?\.?)\s*([1-9]\d{0,4})(?!\d|\.\d)\s*[：:.、]?\s*(.*)", re.I)
_TABLE_MARKDOWN = MarkdownIt("commonmark").enable("table")
_MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def _text(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return "\n".join(line.strip() for line in value if isinstance(line, str) and line.strip())
    return ""


def _table_rows(content: str, *, chart: bool = True) -> tuple[tuple[str, ...], ...]:
    # 取单元格文本，Wiki 渲染时统一转义。识别结果里的 HTML 不直接插入页面。
    soup = BeautifulSoup(content, "html.parser")
    if not soup.find("table"):
        soup = BeautifulSoup(_TABLE_MARKDOWN.render(content), "html.parser")
    return tuple(
        tuple(cell.get_text(" ", strip=True)[:240 if chart else None] for cell in cells)
        for row in soup.select("table tr", limit=120 if chart else None)
        if (cells := row.find_all(["th", "td"], recursive=False, limit=24 if chart else None))
    )


def _chart_png(path: object, images: dict) -> bytes | None:
    if not isinstance(path, str) or not path:
        return None
    # MinerU 返回 basename -> data URI。只读本次响应内的图片，不访问资源 URL 或文件系统。
    data = images.get(PurePosixPath(path).name)
    if data is None:
        return None
    # Office 可能返回 SVG，保留表格数据，预览接口只提供后端重新编码的栅格图。
    if isinstance(data, str) and data.startswith("data:image/svg+xml;"):
        return None
    if not isinstance(data, str) or not re.match(r"^data:image/(?:png|jpeg|webp|gif|bmp|x-ms-bmp|tiff|jp2);base64,", data):
        raise DocumentParseError("MinerU 返回了不支持的图表图片")
    try:
        with Image.open(BytesIO(base64.b64decode(data.split(",", 1)[1], validate=True))) as image:
            if image.width * image.height > 20_000_000:
                raise DocumentParseError("MinerU 图表图片尺寸过大")
            image.thumbnail((1800, 1800))
            with BytesIO() as output:
                image.convert("RGBA").save(output, format="PNG")
                return output.getvalue()
    except (OSError, binascii.Error, Image.DecompressionBombError) as exc:
        raise DocumentParseError("MinerU 返回的图表图片无法读取") from exc


def _convert_result(response: object, page_numbers: list[int] | None = None) -> tuple[list[Section], list[ChartCrop]]:
    version = response.get("version") if isinstance(response, dict) else None
    release = re.fullmatch(r"3\.(\d+)\.\d+(?:[.+-].*)?", version or "") if isinstance(version, str) else None
    if not release or int(release[1]) < 3:
        raise DocumentParseError("需要支持 /file_parse 图表分析的 MinerU 3.3 或更高的 3.x 版本")
    results = response.get("results")
    if not isinstance(results, dict) or len(results) != 1:
        raise DocumentParseError("MinerU 未返回当前文件的解析结果")
    result, = results.values()
    try:
        # MinerU 3.x 的 content_list 字段通常是一段 JSON 字符串。
        blocks = result["content_list"]
        if isinstance(blocks, str):
            blocks = json.loads(blocks)
        images = result.get("images", {})
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise DocumentParseError("MinerU 未返回有效的分块结果") from exc
    if not isinstance(blocks, list) or not isinstance(images, dict):
        raise DocumentParseError("MinerU 返回的分块或图片格式无效")

    sections, charts, headings = [], [], []
    section_path: tuple[str, ...] = ()
    paragraphs: list[str] = []
    previous_page = None
    for block in blocks:
        if not isinstance(block, dict) or type(block.get("page_idx")) is not int or block["page_idx"] < 0:
            raise DocumentParseError("MinerU 分块缺少有效页码")
        index = block["page_idx"]
        if page_numbers is not None and index >= len(page_numbers):
            raise DocumentParseError("MinerU 返回了裁剪 PDF 范围之外的页码")
        page = page_numbers[index] if page_numbers is not None else index + 1
        if previous_page is not None and page > previous_page + 1 and page_numbers is not None:
            headings = []
        previous_page = page
        kind = block.get("type")
        caption = _text(block.get(f"{kind}_caption"))
        footnote = _text(block.get(f"{kind}_footnote"))
        title_match = _FIGURE_TITLE.match(caption)
        if kind == "chart" or (kind == "image" and (title_match or block.get("sub_type") == "chart")):
            body = _text(block.get("content"))
            rows = _table_rows(body)
            body = "\n".join("\t".join(row) for row in rows) if rows else body
            title = title_match[2].strip() if title_match else caption
            chart_text = "\n".join(part for part in (caption, body, footnote) if part)
            charts.append(ChartCrop(page, int(title_match[1]) if title_match else None,
                                    title[:240] or "未标标题的图表", chart_text,
                                    _chart_png(block.get("img_path"), images), rows, text_source="mineru"))
            continue

        if kind in {"text", "equation"}:
            text = _text(block.get("text"))
        elif kind in {"list", "index"}:
            text = _text(block.get("list_items"))
        elif kind == "table":
            body = _text(block.get("table_body"))
            rows = _table_rows(body, chart=False)
            if rows:
                if paragraphs:
                    sections.append(Section("\n\n".join(paragraphs), section_path))
                    paragraphs = []
                # 财务报表常用 rowspan 或 thead 表示多行年份表头。
                soup = BeautifulSoup(body, "html.parser")
                first = soup.find("tr")
                spans = [str(cell.get("rowspan", "")) for cell in first.find_all(["td", "th"])] if first else []
                depth = max([1, len(soup.select("thead tr")),
                             *(int(n) for n in spans if re.fullmatch(r"[0-9]{1,2}", n))])
                lines = ["\t".join(row) for row in rows]
                header = "\n".join(filter(None, (caption, *lines[:depth]))) or "表格"
                path = (f"第 {page} 页", *(title for _, title in headings))
                sections.append(Section("\n".join([*lines[depth:], *([footnote] if footnote else [])]),
                                        path, table_header=header))
                continue
            text = "\n".join(filter(None, (caption, body, footnote)))
        elif kind in {"image", "code"}:
            text = "\n".join(part for part in (caption, _text(block.get("content") or block.get("code_body")),
                                               footnote) if part)
        else:
            continue
        if not text:
            continue
        level = block.get("text_level")
        if kind == "text" and type(level) is int and level > 0:
            headings = [(depth, title) for depth, title in headings if depth < level]
            headings.append((level, text[:240]))
        path = (f"第 {page} 页", *(title for _, title in headings))
        if path != section_path and paragraphs:
            sections.append(Section("\n\n".join(paragraphs), section_path))
            paragraphs = []
        section_path = path
        paragraphs.append(text)
    if paragraphs:
        sections.append(Section("\n\n".join(paragraphs), section_path))
    return sections, charts


# 将文件内容和原页码映射交给 MinerU 解析，返回正文段落及截取的图表。
def parse_with_mineru(filename: str, content: bytes, *,
                      page_numbers: list[int] | None = None,
                      cache_dir: Path | None = None, source_digest: str | None = None,
                      parse_method: str = "auto", refresh_cache: bool = False) -> tuple[list[Section], list[ChartCrop]]:
    settings = get_settings()
    form = {
        "backend": settings.mineru_backend, "effort": settings.mineru_effort, "parse_method": parse_method,
        "image_analysis": str(settings.mineru_effort == "high").lower(), "table_enable": "true", "formula_enable": str(settings.mineru_formula_enable).lower(),
        "return_content_list": "true", "return_images": "true", "return_md": "false",
    }
    cache_path = None
    if cache_dir is not None:
        # 原件哈希避免 PDF 子集的序列化差异导致缓存失效。页码和解析参数均参与缓存键。
        key = hashlib.sha256(json.dumps([
            settings.mineru_cache_revision, settings.mineru_base_url, form,
            PurePosixPath(filename).suffix.lower(), page_numbers,
            source_digest or hashlib.sha256(content).hexdigest(),
        ], sort_keys=True).encode()).hexdigest()
        cache_path = cache_dir / f"{key}.json"
        with timed_event("document.mineru_cache") as event:
            try:
                if not refresh_cache and cache_path.stat().st_size <= _MAX_RESPONSE_BYTES:
                    result = _convert_result(json.loads(cache_path.read_bytes()), page_numbers)
                    event["hit"] = True
                    return result
            except (OSError, ValueError, DocumentParseError):
                pass
            event["hit"] = False
    # 本函数运行在 Mock 的后台任务里。长解析独立使用读取超时，不占用 Wiki 请求的连接。
    timeout = httpx.Timeout(settings.timeout_seconds, read=settings.mineru_parse_timeout_seconds)
    with timed_event("document.mineru_parse", read_timeout_seconds=settings.mineru_parse_timeout_seconds,
                     effort=settings.mineru_effort) as event:
        try:
            with httpx.Client(timeout=timeout, trust_env=False) as client, client.stream(
                "POST", f"{settings.mineru_base_url.rstrip('/')}/file_parse",
                data=form, files={"files": (filename, content)},
            ) as response:
                event["status_code"] = response.status_code
                response.raise_for_status()
                data = bytearray()
                for block in response.iter_bytes():
                    if len(data) + len(block) > _MAX_RESPONSE_BYTES:
                        raise DocumentParseError("MinerU 返回结果超过 64 MiB")
                    data.extend(block)
        except httpx.TimeoutException as exc:
            raise DocumentParseError(
                f"MinerU 解析超时（{settings.mineru_parse_timeout_seconds:g} 秒），请检查服务日志或 MINERU_PARSE_TIMEOUT_SECONDS"
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise DocumentParseError(f"MinerU 解析服务返回 HTTP {exc.response.status_code}，请查看服务日志") from exc
        except httpx.RequestError as exc:
            raise DocumentParseError("无法连接 MinerU，请检查服务是否已启动及 MINERU_BASE_URL") from exc
        try:
            decoded = json.loads(data)
        except ValueError as exc:
            raise DocumentParseError("MinerU 解析服务未返回有效 JSON") from exc
        sections, charts = _convert_result(decoded, page_numbers)
        if cache_path is not None and (sections or charts):
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=cache_path.parent, delete=False) as temp:
                    temporary_path = Path(temp.name)
                    try:
                        temp.write(data)
                        temp.flush()
                        temporary_path.replace(cache_path)
                    finally:
                        temporary_path.unlink(missing_ok=True)
            except OSError:
                event["cache_write_failed"] = True
        event.update(sections=len(sections), charts=len(charts))
        return sections, charts
