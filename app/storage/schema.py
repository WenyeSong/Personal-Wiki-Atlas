"""定义 Wiki 页面在 Milvus 中的字段和索引，启动初始化时创建或检查集合结构。

检索字段包括稠密向量和由 BM25 函数生成的稀疏向量。
"""

import json

from pymilvus import DataType, Function, FunctionType, MilvusClient

from app.clients.milvus_client import get_client
from app.config import get_settings


DENSE_FIELDS = ("dense_vector", "title_vector")
BM25_FIELDS = {"search_text": "bm25_vector", "content": "content_bm25_vector", "summary_text": "summary_bm25_vector"}
BM25_ANALYZER = {"tokenizer": "jieba", "filter": ["lowercase", "cnalphanumonly"]}


# 定义 Wiki 页面字段和标题、综合文本的稠密向量字段。
# 分别为综合文本、正文和摘要定义分词及 BM25 生成函数。
def build_wiki_schema(client: MilvusClient):
    settings = get_settings()
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("page_id", DataType.VARCHAR, max_length=128, is_primary=True)
    for field in ("user_id", "kb_id", "page_type", "embedding_model", "created_at", "updated_at", "content_hash"):
        schema.add_field(field, DataType.VARCHAR, max_length=512)
    for field in ("title", "normalized_name"):
        schema.add_field(field, DataType.VARCHAR, max_length=2048)
    schema.add_field("summary", DataType.VARCHAR, max_length=16384)
    schema.add_field("version", DataType.INT64)
    for field in ("aliases", "facts", "sources", "relations"):
        schema.add_field(field, DataType.JSON)
    for field in DENSE_FIELDS:
        schema.add_field(field, DataType.FLOAT_VECTOR, dim=settings.embedding_dim)
    for field, vector in BM25_FIELDS.items():
        schema.add_field(
            field, DataType.VARCHAR, max_length=65535, enable_analyzer=True,
            analyzer_params=BM25_ANALYZER,
        )
        schema.add_field(vector, DataType.SPARSE_FLOAT_VECTOR)
        schema.add_function(Function(
            name=f"{field}_bm25",
            function_type=FunctionType.BM25,
            input_field_names=[field],
            output_field_names=[vector],
        ))
    return schema


# 为稠密向量字段配置余弦相似度索引。
# 为各 BM25 输出字段配置稀疏倒排索引。
def build_wiki_indexes(client: MilvusClient):
    indexes = client.prepare_index_params()
    for field in DENSE_FIELDS:
        indexes.add_index(field_name=field, index_type="AUTOINDEX", metric_type="COSINE")
    for field in BM25_FIELDS.values():
        indexes.add_index(field_name=field, index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    return indexes


# 根据集合名称初始化或检查 Wiki 集合和索引，返回 Milvus 版本号。
# 在缺少 Wiki 集合时按配置创建集合与索引。
# 核对向量维度、分词器和度量方式后加载集合。
def init_wiki_collection(collection_name: str | None = None) -> str:
    """在真实实例创建或核对 Schema、索引和加载状态，已有数据迁移须单独执行。"""
    settings = get_settings()
    client = get_client()
    name = collection_name or settings.wiki_collection
    if name == settings.source_collection:
        raise ValueError("Wiki Collection 必须与原文 Collection 分开")
    version = client.get_server_version()
    try:
        if not client.has_collection(name):
            client.create_collection(
                collection_name=name, schema=build_wiki_schema(client),
                index_params=build_wiki_indexes(client), consistency_level="Strong",
            )
        description = client.describe_collection(name)
        fields = {field["name"]: field for field in description["fields"]}
        for field in DENSE_FIELDS:
            actual = fields.get(field, {})
            if actual.get("type") != DataType.FLOAT_VECTOR or int(actual["params"]["dim"]) != settings.embedding_dim:
                raise ValueError(f"{field} 缺失或向量类型、维度不匹配")
        functions = {
            (tuple(item["input_field_names"]), tuple(item["output_field_names"]))
            for item in description.get("functions", []) if item["type"] == FunctionType.BM25
        }
        for field, vector in BM25_FIELDS.items():
            if field not in fields or vector not in fields:
                raise ValueError(f"缺少 {field} 或 {vector}，请迁移已有 Wiki Collection")
            analyzer = fields.get(field, {}).get("params", {}).get("analyzer_params")
            if isinstance(analyzer, str):
                analyzer = json.loads(analyzer)
            if analyzer != BM25_ANALYZER:
                raise ValueError(f"{field} 的分词器与 Wiki Schema 不一致，请使用新 Collection 或迁移数据")
            if fields.get(vector, {}).get("type") != DataType.SPARSE_FLOAT_VECTOR or ((field,), (vector,)) not in functions:
                raise ValueError(f"缺少 {field} → {vector} 的 BM25 Function")
        indexes = [client.describe_index(name, index_name) for index_name in client.list_indexes(name)]
        metrics = {item["field_name"]: item.get("metric_type") for item in indexes}
        expected = {**dict.fromkeys(DENSE_FIELDS, "COSINE"), **dict.fromkeys(BM25_FIELDS.values(), "BM25")}
        if any(metrics.get(field) != metric for field, metric in expected.items()):
            raise ValueError("Wiki 向量索引缺失或距离度量不匹配")
        client.load_collection(name)
    except Exception as exc:
        raise RuntimeError(f"Milvus {version} 无法初始化 {name}，{exc}") from exc
    return version
