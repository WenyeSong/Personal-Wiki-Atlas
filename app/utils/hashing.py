"""计算 UTF-8 文本的 SHA-256，用于检测文档和页面变化。"""

import json
from hashlib import sha256

from app.models import Chunk


# 用 UTF-8 编码输入文本并计算 SHA-256。
# 返回十六进制摘要。
def hash_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


# 按片段顺序和 ID 对原文片段排序。
# 将正文列表序列化后计算哈希。
# 返回整份文档的十六进制内容摘要，供后续编译判断原文是否变化。
def hash_chunks(chunks: list[Chunk]) -> str:
    ordered = sorted(chunks, key=lambda chunk: (chunk.order, chunk.chunk_id))
    return hash_text(json.dumps([chunk.content for chunk in ordered], ensure_ascii=False))
