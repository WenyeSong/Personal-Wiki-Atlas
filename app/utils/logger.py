"""向 Uvicorn 输出可读的 Wiki 调用日志，关联同一请求内的并发调用。"""

import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo
from app.utils.performance import record_timing

logger = logging.getLogger("uvicorn.error.personal_wiki")
request_id: ContextVar[str | None] = ContextVar("wiki_request_id", default=None)
_activity: ContextVar[str | None] = ContextVar("wiki_log_activity", default=None)
STATUS_POLL_PATH = "/wiki/ingest/status"
_DOCUMENT_STATUS_POLL_PATTERN = re.compile(r"/wiki/documents/[^/]+(?:/profile)?")


def is_status_poll_path(path: str) -> bool:
    """判断是否为前端定时轮询的只读状态接口。"""
    clean_path = path.split("?", 1)[0]
    return clean_path in {STATUS_POLL_PATH, "/wiki/workspace/progress", "/wiki/chat/history"} or _DOCUMENT_STATUS_POLL_PATTERN.fullmatch(clean_path) is not None


class StatusPollAccessFilter(logging.Filter):
    """Uvicorn 正常状态轮询不重复输出访问日志，异常及其他接口仍照常输出。"""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            _, method, path, _, status = args
            if method == "GET" and isinstance(path, str) and status == 200 and is_status_poll_path(path):
                return False
        return True

METHODS = {
    "embedding.encode": "batch_embed",
    "llm.chat": "call_llm",
    "wiki.search": "MilvusClient.search",
    "ingest.p01": "raw_search",
    "ingest.extract": "extract_knowledge",
    "ingest.match": "match_page",
    "ingest.resolve": "resolve_page_match",
    "ingest.publish": "upsert_page",
    "query.ranking": "rrf_fusion",
    "sync.documents": "sync_documents",
}

DESCRIPTIONS = {
    "wiki.request": "处理 Wiki 接口请求",
    "embedding.encode": "生成文本向量",
    "embedding.batch": "调用 Embedding 接口处理单批文本",
    "embedding.retry": "Embedding 服务限流，等待后重试当前批次",
    "llm.chat": "请求大模型",
    "wiki.search": "检索 Wiki 页面",
    "ingest.p01": "查找与当前原文块相似的片段",
    "ingest.p01_summary": "汇总本次文档查重的原文召回",
    "ingest.dedup": "检查文档是否重复",
    "ingest.extract": "从本批原文提取知识",
    "ingest.extract_alias_cleanup": "移除误写成别名的引用对象",
    "ingest.extract_citation_retry": "重试当前批次的抽取引用",
    "document.chart_read": "读取单张 PDF 图表",
    "document.mineru_parse": "调用 MinerU 解析文档",
    "document.fast_pdf": "快速提取 PDF 文字并筛选视觉解析页",
    "document.pdfium_queue": "等待 PDFium 处理名额",
    "document.mineru_queue": "等待 MinerU 解析名额",
    "ingest.match": "为知识对象查找候选 Wiki",
    "ingest.resolve": "判断归属并编译页面",
    "ingest.relation_rejected": "跳过未经校验的页面关系",
    "ingest.relation_context": "组织页面关系候选及原文证据",
    "ingest.relation_history": "回查相关 Wiki 的历史原文证据",
    "ingest.relation_history_error": "历史关系证据回查失败",
    "ingest.compile_batch": "并发编译本批知识对象",
    "ingest.compile_conflict_retry": "候选页面已被前序对象更新，重新编译",
    "ingest.review_retry": "重试本批编译证据的结构化引用",
    "ingest.section_edit_retry": "重试最终编译的章节修改",
    "ingest.compile_citation_retry": "重试最终编译的证据引用",
    "ingest.compile_format_retry": "重试最终编译的输出格式",
    "ingest.skip": "跳过本次建页或更新",
    "ingest.precompile_skip": "后端确认无建页资格和更新候选，直接跳过",
    "ingest.publish": "将 Wiki 页面写入 Milvus",
    "ingest.result": "本轮文档编译总耗时与结果",
    "ingest.started": "文档开始编译",
    "query.ranking": "融合 Wiki 排名",
    "query.sources": "召回原文片段",
    "query.context": "整理问答证据与输入预算",
    "query.citation_recovery": "补查问答引用失败",
    "sync.documents": "检查文档新增或改动",
    "sync.ingest_failed": "同步时编译文档失败",
    "sync.report": "保存文档同步报告",
    "document.parse": "解析上传文件并切块",
    "document.parse_error": "记录文件解析错误",
    "document.profile_format_retry": "重试文档摘要输出格式",
    "document.profile_unavailable": "文档摘要生成失败",
}

SEARCH_DESCRIPTIONS = {
    "content_bm25": "用 BM25 搜索 Wiki 正文",
    "title_dense": "按标题向量搜索 Wiki",
    "bm25": "用 BM25 检索 Wiki 搜索文本",
    "dense": "按综合文本向量检索 Wiki",
}


@contextmanager
def log_activity(description: str) -> Iterator[None]:
    # 标记底层模型调用的用途，并发请求和退出阶段后各自保留原有上下文。
    token = _activity.set(description)
    try:
        yield
    finally:
        _activity.reset(token)


def _format_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, dict):
        return "(" + ", ".join(f"{key}={_format_value(item)}" for key, item in value.items()) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_format_value(item) for item in value) + "]"
    if isinstance(value, str) and (not value.isprintable() or any(char.isspace() for char in value)):
        return repr(value)
    return str(value)


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """记录调用元数据，调用方只传需要排查的字段。"""
    if not logger.isEnabledFor(level):
        return
    method = METHODS.get(event)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    label = f"[{event}] {timestamp}"
    if method:
        label += f" {method}"
    description = fields.pop("description", None) or DESCRIPTIONS.get(event)
    if event == "wiki.search":
        description = SEARCH_DESCRIPTIONS.get(fields.get("channel"), description)
    if event in {"llm.chat", "embedding.encode", "embedding.batch"} and _activity.get():
        description = f"{description}（{_activity.get()}）"
    if description:
        label = f"{label} · {description}"
    fields = {"request_id": request_id.get(), **fields}
    summary = []
    details = []
    for key, value in fields.items():
        if isinstance(value, list) and value and isinstance(value[0], dict):
            details.append(f"  {key}:")
            details.extend(f"    {_format_value(item)}" for item in value)
        else:
            unit = {"elapsed_ms": "ms", "elapsed_min": "min"}.get(key)
            formatted = f"{value} {unit}" if unit else _format_value(value)
            summary.append(f"{key}={formatted}")
    logger.log(level, "%s", "\n".join([f"{label} | {' | '.join(summary)}", *details]))


# 接收事件名和日志选项，向调用方提供可补充的字段字典，退出时记录耗时。
@contextmanager
def timed_event(event: str, *, success_level: int = logging.INFO, minutes: bool = False,
                **fields: Any) -> Iterator[dict[str, Any]]:
    """记录耗时和调用结果，保留原有异常传播。"""
    start = perf_counter()
    elapsed_key, scale, digits = ("elapsed_min", 1 / 60, 2) if minutes else ("elapsed_ms", 1000, 1)
    try:
        yield fields
    except BaseException as exc:
        log_event(event, **fields, **{elapsed_key: round((perf_counter() - start) * scale, digits)},
                  outcome="error", error_type=type(exc).__name__)
        raise
    else:
        outcome = "error" if fields.get("status_code", 200) >= 400 else "ok"
        level = success_level if outcome == "ok" else logging.INFO
        log_event(event, level=level, **fields, **{elapsed_key: round((perf_counter() - start) * scale, digits)},
                  outcome=outcome)
    finally:
        record_timing(event, start, perf_counter(), fields)
