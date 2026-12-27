"""从上传的原始文件读取体积和文档页数，不受切块或 PDF 裁剪影响。"""

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from pypdf import PdfReader


# 根据文件名和内容统计页数，返回页数及格式标识，无法确定时两项均为 None。
def document_page_count(filename: str, content: bytes) -> tuple[int | None, str | None]:
    suffix = Path(filename).suffix.lower()
    try:
        if suffix == ".pdf":
            reader = PdfReader(BytesIO(content))
            count = len(reader.pages)
            return (count, "pdf") if count else (None, None)
        if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
            return 1, "image"
        if suffix in {".docx", ".pptx"}:
            with ZipFile(BytesIO(content)) as archive:
                path = "docProps/app.xml" if suffix == ".docx" else "ppt/presentation.xml"
                if archive.getinfo(path).file_size > 1024 * 1024:
                    return None, None
                root = ElementTree.fromstring(archive.read(path))
                if suffix == ".pptx":
                    slides = root.find("{http://schemas.openxmlformats.org/presentationml/2006/main}sldIdLst")
                    count = len(slides.findall("{http://schemas.openxmlformats.org/presentationml/2006/main}sldId")) if slides is not None else 0
                    return (count, "pptx") if count else (None, None)
                recorded = root.find("{http://schemas.openxmlformats.org/officeDocument/2006/extended-properties}Pages")
                count = int(recorded.text or "0") if recorded is not None else 0
                return (count, "docx_metadata") if count > 0 else (None, None)
    except Exception:
        # 页数是独立统计信息，无法读取元数据时仍由原有解析器判断文档是否有效。
        return None, None
    return None, None
