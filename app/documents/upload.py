"""为 Wiki 和本地模拟服务校验上传文件的名称、格式和内容，并读取文件字节。"""

from fastapi import HTTPException, UploadFile

from app.config import get_settings


SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".html", ".htm", ".txt", ".md")
MINERU_EXTENSIONS = (".pdf", ".docx", ".pptx", ".xlsx", ".png", ".jpg", ".jpeg", ".webp")


# 根据解析后端确定允许上传的文件扩展名。
def supported_upload_extensions() -> tuple[str, ...]:
    if get_settings().mock_parse_backend in {"mineru", "hybrid"}:
        return tuple(dict.fromkeys((*SUPPORTED_EXTENSIONS, *MINERU_EXTENSIONS)))
    return SUPPORTED_EXTENSIONS


# 移除文件名中的目录部分，校验名称、扩展名和内容后返回原始字节。
# 校验并读取上传文件，返回文件名和原始字节。
async def read_upload(file: UploadFile) -> tuple[str, bytes]:
    filename = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not filename or len(filename) > 255 or not filename.isprintable():
        raise HTTPException(400, "文件名无效")
    extensions = supported_upload_extensions()
    if not filename.lower().endswith(extensions):
        raise HTTPException(415, f"支持的文件类型为 {'、'.join(extensions)}")
    content = await file.read()
    if not content:
        raise HTTPException(400, "文件为空")
    return filename, content
