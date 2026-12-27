"""启动本地知识库模拟服务，注册文档管理、原文检索和检索探针接口。"""

import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.config import get_settings
from app.utils import embedding_usage
from mock_service import source_index, uploads
from mock_service.routes import aggregator, pressure, rag


# 启动本地模拟服务时按配置初始化索引并恢复未完成的上传，退出时等待恢复任务结束。
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    recovery = None
    if settings.app_env == "local" and settings.mock_mode:
        if source_index.enabled():
            await asyncio.to_thread(source_index.init_source_collection)
        # 只恢复启动前已存在的文档，避免与启动后新上传的后台任务重复处理。
        paths = list(uploads.UPLOADS.glob("*/*/document.json"))
        recovery = asyncio.create_task(asyncio.to_thread(uploads.resume_pending_uploads, paths))
    try:
        yield
    finally:
        if recovery is not None:
            await recovery


app = FastAPI(title="Personal Wiki Knowledge Mock", lifespan=lifespan)
app.include_router(aggregator.router)
app.include_router(rag.router)
app.include_router(pressure.router)


# 对检索请求统计向量调用量，返回带用量响应头的下游响应，其他请求直接透传。
@app.middleware("http")
async def report_embedding_usage(request, call_next):
    if request.url.path not in embedding_usage.RETRIEVAL_PATHS:
        return await call_next(request)
    with embedding_usage.capture_embeddings() as usage:
        response = await call_next(request)
        response.headers[embedding_usage.HEADER] = json.dumps(usage["local"], separators=(",", ":"))
        return response
