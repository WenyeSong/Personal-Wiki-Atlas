"""为本地模拟知识库中缺少向量的原文切块补建索引。

运行命令为 python -m scripts.backfill_mock_sources。
"""

import logging

from app.clients.milvus_client import close_client
from mock_service.source_index import enabled, sync

# 根据本地 Mock 配置补齐原文向量，打印应有条数与本次新增条数。
if __name__ == "__main__":
    if not enabled():
        raise SystemExit("仅用于已配置 Milvus 和 API Embedding 的本地 Mock")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("mock_service.source_index").setLevel(logging.INFO)
    try:
        total, added = sync()
        print(f"应有 {total} 条，本次补齐 {added} 条")
    finally:
        close_client()
