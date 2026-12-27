"""将单条或批量文本转换成向量，供页面匹配、相似度计算和语义检索使用。"""

import asyncio
import hashlib
import logging
import math
import random
import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from app.config import get_settings
from app.utils.logger import log_event, timed_event


def _upstream_error_fields(response: httpx.Response) -> dict[str, str]:
    # 记录可用于区分限流和配额问题的标识，避免将请求正文或供应商错误正文写入日志。
    try:
        body = response.json()
    except ValueError:
        body = {}
    if not isinstance(body, dict):
        body = {}
    error = body.get("error")
    details = error if isinstance(error, dict) else body
    fields = {
        "provider_error_code": details.get("code") or body.get("code"),
        "provider_error_type": details.get("type"),
        "provider_request_id": (response.headers.get("x-request-id") or response.headers.get("x-dashscope-request-id")
                                or body.get("request_id") or details.get("request_id")),
    }
    result = {key: str(value) for key, value in fields.items()
              if type(value) in (str, int) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", str(value))}
    retry_after = response.headers.get("Retry-After", "")
    if re.fullmatch(r"[A-Za-z0-9 ,:+-]{1,64}", retry_after):
        result["retry_after"] = retry_after
    return result


def _retry_delay(header: str | None, default: int) -> float:
    """读取供应商给出的等待秒数或 HTTP 日期。"""
    if not header:
        return default
    if header.isascii() and header.isdecimal():
        return float(header)
    try:
        retry_at = parsedate_to_datetime(header)
    except (TypeError, ValueError, OverflowError):
        return default
    if retry_at.tzinfo is None:
        retry_at = retry_at.replace(tzinfo=UTC)
    return max(0.0, retry_at.timestamp() - datetime.now(UTC).timestamp())


# 将一批文本送入向量模型，按输入顺序返回每条文本的向量。
# 为输入文本批量生成向量，并保持输入顺序。
# Mock 返回确定性向量，远程调用会校验索引、维度和数值。
async def batch_embed(texts: list[str]) -> list[list[float]]:
    settings = get_settings()
    if not texts:
        return []
    if settings.embedding_backend == "mock":
        vectors = []
        with timed_event("embedding.encode", backend="mock", items=len(texts), dimension=settings.embedding_dim):
            for text in texts:
                randomizer = random.Random(hashlib.sha256(text.encode()).digest())
                vector = [randomizer.uniform(-1, 1) for _ in range(settings.embedding_dim)]
                norm = math.sqrt(sum(value * value for value in vector))
                vectors.append([value / norm for value in vector])
        return vectors
    if settings.embedding_backend == "local":
        raise NotImplementedError("TODO：接入本地 Embedding 模型")
    if not settings.embedding_base_url or not settings.embedding_model:
        raise NotImplementedError("请配置 Embedding API 地址和模型")
    vectors = []
    # 每次批量生成只汇总一条 INFO。单次 HTTP 请求的明细在 DEBUG 和出错时可见。
    batch_size = settings.embedding_batch_size
    with timed_event("embedding.encode", backend="api", model=settings.embedding_model, items=len(texts),
                     batch_size=batch_size, batches=0, dimension=settings.embedding_dim) as summary:
        async with httpx.AsyncClient(timeout=settings.timeout_seconds) as client:
            # 每批按服务的单次输入上限发送，索引从零开始。
            for number, start in enumerate(range(0, len(texts), batch_size), 1):
                batch = texts[start:start + batch_size]
                with timed_event("embedding.batch", success_level=logging.DEBUG, batch=number, items=len(batch)) as event:
                    for attempt, fallback_delay in enumerate((1, 2, None), 1):
                        event["attempts"] = attempt
                        response = await client.post(
                            f"{settings.embedding_base_url.rstrip('/')}/embeddings",
                            headers={"Authorization": f"Bearer {settings.embedding_api_key.get_secret_value()}"},
                            json={"model": settings.embedding_model, "input": batch},
                        )
                        event["status_code"] = response.status_code
                        if response.status_code != 429 or fallback_delay is None:
                            break
                        delay = _retry_delay(response.headers.get("Retry-After"), fallback_delay)
                        # 限制本地等待时间。供应商要求等待更久时，保留 429 交给调用方处理。
                        if delay > 8:
                            break
                        log_event("embedding.retry", model=settings.embedding_model, batch=number,
                                  attempt=attempt, status_code=429, delay_seconds=round(delay, 2),
                                  **_upstream_error_fields(response))
                        await asyncio.sleep(delay)
                    if response.is_error:
                        event.update(_upstream_error_fields(response))
                    response.raise_for_status()
                    body = response.json()
                    event["usage"] = body.get("usage")
                    rows = sorted(body["data"], key=lambda row: row["index"])
                    embeddings = [row["embedding"] for row in rows]
                    if [row["index"] for row in rows] != list(range(len(batch))) or any(
                        len(vector) != settings.embedding_dim or not all(math.isfinite(v) for v in vector)
                        for vector in embeddings
                    ):
                        raise ValueError("Embedding 返回的索引或向量不符合配置")
                    vectors.extend(embeddings)
                    summary["batches"] = number
    return vectors


# 为单条文本生成向量。
# 复用批量接口，并取第一条结果。
async def embed(text: str) -> list[float]:
    # 向量接口 /embeddings（间接）：API 模式下复用批量向量调用。
    return (await batch_embed([text]))[0]
