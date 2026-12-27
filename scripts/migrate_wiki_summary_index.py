"""离线复制 Wiki 集合，为已有页面补建摘要 BM25 索引。"""

import argparse

from app.clients.milvus_client import close_client, get_client
from app.config import get_settings
from app.storage.schema import BM25_FIELDS, DENSE_FIELDS, init_wiki_collection
from app.storage.wiki_store import PAGE_FIELDS


# 将已有页面迁移到目标集合，返回复制的记录数。
def migrate(target: str) -> int:
    """保留页面 ID、引用、关系、版本及已有 Dense 向量。"""
    settings = get_settings()
    source = settings.wiki_collection
    if target in {source, settings.source_collection}:
        raise ValueError("迁移目标必须是独立的新 Wiki Collection")
    client = get_client()
    if client.has_collection(target):
        raise ValueError("目标集合已存在，请指定一个新名称")

    # 只读取可直接写入的字段。BM25 输出由新集合根据文本重新生成。
    source_fields = {field["name"] for field in client.describe_collection(source)["fields"]}
    fields = sorted({
        *PAGE_FIELDS, *DENSE_FIELDS, "normalized_name", "embedding_model", "content_hash", "search_text",
        *(field for field in BM25_FIELDS if field != "summary_text"),
    })
    if missing := set(fields) - source_fields:
        raise ValueError(f"旧集合缺少迁移所需字段 {', '.join(sorted(missing))}")
    init_wiki_collection(target)
    expected = client.query(source, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]
    iterator = client.query_iterator(
        source, filter="", output_fields=fields, batch_size=128, consistency_level="Strong",
        timeout=settings.timeout_seconds,
    )
    copied = 0
    try:
        while batch := iterator.next():
            for row in batch:
                row["summary_text"] = row["summary"]
            client.insert(target, batch, timeout=settings.timeout_seconds)
            copied += len(batch)
    finally:
        iterator.close()
    actual = client.query(target, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"]
    if actual != copied or copied != expected:
        raise RuntimeError(f"迁移条数校验失败，源集合 {expected} 条，已复制 {copied} 条，目标集合 {actual} 条")
    return copied


def main() -> None:
    parser = argparse.ArgumentParser(description="暂停 Wiki 写入后，将当前集合迁移到新的集合")
    parser.add_argument("target", help="新的 Wiki Collection 名称")
    args = parser.parse_args()
    try:
        copied = migrate(args.target)
        print(f"已复制并核对 {copied} 个页面。切换时将 WIKI_COLLECTION 设置为 {args.target} 并重启服务。")
    finally:
        close_client()


if __name__ == "__main__":
    main()
