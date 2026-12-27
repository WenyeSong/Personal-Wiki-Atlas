"""为页面存储和向量检索创建、复用并关闭 Milvus 数据库连接。"""

from threading import Lock

from pymilvus import MilvusClient

from app.config import get_settings

_client: MilvusClient | None = None
_lock = Lock()


# 首次调用时按照配置建立 Milvus 客户端。
# 用锁保护初始化，并复用已经创建的实例。
# 从服务配置读取连接参数，返回可复用的 Milvus 客户端。
def get_client() -> MilvusClient:
    global _client
    with _lock:
        if _client is None:
            settings = get_settings()
            if not settings.milvus_uri:
                raise NotImplementedError("请在 .env 或环境变量中配置 MILVUS_URI")
            _client = MilvusClient(
                uri=settings.milvus_uri,
                token=settings.milvus_token.get_secret_value(),
                timeout=settings.timeout_seconds,
            )
        return _client


# 关闭当前进程缓存的 Milvus 客户端。
# 在锁内清除缓存，以便后续重新连接。
def close_client() -> None:
    global _client
    with _lock:
        if _client is not None:
            _client.close()
            _client = None
