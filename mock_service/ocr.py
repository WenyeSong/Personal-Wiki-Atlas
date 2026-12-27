"""识别图片中的文字，供本地文档解析时提取图片内容。

macOS 使用 Vision。
"""

import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from app.config import get_settings


class OCRError(RuntimeError):
    """OCR 无法执行时可直接展示的错误。"""


_build_lock = Lock()
_build: TemporaryDirectory | None = None


def _vision_binary() -> Path:
    global _build
    with _build_lock:
        if _build is None:
            build = TemporaryDirectory(prefix="wiki-vision-")
            try:
                subprocess.run([
                    "/usr/bin/swiftc", "-target", f"{platform.machine()}-apple-macosx13.0",
                    "-module-cache-path", f"{build.name}/modules",
                    str(Path(__file__).with_name("vision_ocr.swift")), "-o", f"{build.name}/ocr",
                ], check=True, capture_output=True, timeout=90)
            except (OSError, subprocess.SubprocessError) as exc:
                build.cleanup()
                raise OCRError("无法初始化 macOS Vision OCR，请检查系统命令行工具") from exc
            _build = build
        return Path(_build.name) / "ocr"


# 按文件后缀和页码对输入字节执行 OCR，返回识别出的文本。
def recognize_text(content: bytes, *, suffix: str, page_number: int | None = None) -> str:
    if get_settings().mock_ocr_backend != "macos_vision" or platform.system() != "Darwin":
        raise OCRError("此文档需要 OCR，当前环境未启用 macOS Vision OCR")
    binary = _vision_binary()
    with TemporaryDirectory(prefix="wiki-ocr-input-") as directory:
        source = Path(directory) / f"source{suffix}"
        source.write_bytes(content)
        arguments = [str(binary), str(source)]
        if page_number is not None:
            arguments.append(str(page_number))
        try:
            completed = subprocess.run(arguments, check=True, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError) as exc:
            raise OCRError("OCR 未能完成文字识别") from exc
    return completed.stdout.strip()
