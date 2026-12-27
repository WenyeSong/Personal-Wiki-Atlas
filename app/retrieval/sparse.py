"""预留模型生成稀疏向量的检索入口。"""

from app.models import RetrievalResult, Scope


# 接收知识库范围、查询文本和条数上限，当前直接抛出 NotImplementedError。
# 预留基于模型稀疏向量的检索入口。
# 接入前仍需配置稀疏向量字段和索引。
async def sparse_search(scope: Scope, query: str, top_k: int) -> list[RetrievalResult]:
    raise NotImplementedError("TODO：配置模型稀疏向量字段及索引")
