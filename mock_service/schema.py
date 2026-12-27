"""定义本地模拟知识库在 Milvus 中存储原文切块所需的字段和索引。"""

from pymilvus import DataType

from app.clients.milvus_client import get_client
from app.config import get_settings


# 检查模拟原文和 Wiki 使用独立的 Milvus 集合。
# 原文集合不存在时创建片段字段及余弦向量索引。
# 根据服务配置初始化原文集合及索引，结果写入 Milvus，无返回值。
def init_source_collection() -> None:
    settings = get_settings()
    if settings.source_collection == settings.wiki_collection:
        raise ValueError("原文及 Wiki 必须使用不同的 Collection")
    client = get_client()
    if client.has_collection(settings.source_collection):
        return
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("key", DataType.VARCHAR, max_length=64, is_primary=True)
    for field in ("user_id", "kb_id", "doc_id", "chunk_id"):
        schema.add_field(field, DataType.VARCHAR, max_length=512)
    schema.add_field("content", DataType.VARCHAR, max_length=65535)
    schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=settings.embedding_dim)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
    client.create_collection(collection_name=settings.source_collection, schema=schema, index_params=indexes)
