"""创建或检查 Milvus 中存放 Wiki 页面的集合及检索索引。

运行命令为 python -m scripts.init_milvus。
"""

from app.clients.milvus_client import close_client
from app.storage.schema import init_wiki_collection
from mock_service.schema import init_source_collection
from app.config import get_settings


# 读取服务配置并初始化所需集合和索引，向终端打印检查结果。
# 初始化 Wiki 集合，并在本地 Mock 模式下初始化原文集合。
# 输出检查结果，并在退出前关闭 Milvus 客户端。
def main() -> None:
    try:
        version = init_wiki_collection()
        settings = get_settings()
        if settings.app_env == "local" and settings.mock_mode:
            init_source_collection()
        print(f"Milvus {version} Wiki Schema 与索引已通过初始化检查")
    finally:
        close_client()


if __name__ == "__main__":
    main()
