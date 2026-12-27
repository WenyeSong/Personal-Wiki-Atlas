"""按任务记录真实耗时、当前服务进程资源和模型用量。"""

import logging
import os
import resource
import sys
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from threading import Event, Thread
from time import perf_counter, process_time
from uuid import uuid4

from app.models import Document, Scope
from app.utils.hashing import hash_text
from app.utils.embedding_usage import capture_embeddings, record_embedding
from app.utils.service_resources import ServiceResourceMonitor

try:
    import psutil
except ImportError:
    psutil = None


_active = ContextVar("wiki_performance", default=None)
_token_stage = ContextVar("wiki_token_stage", default="other")


@contextmanager
def token_stage(stage: str):
    """按异步任务隔离调用阶段，不改变请求参数或重试策略。"""
    token = _token_stage.set(stage)
    try:
        yield
    finally:
        _token_stage.reset(token)


def record_document_metadata(document: Document) -> None:
    run = _active.get()
    if run is not None:
        run.update(doc_name=document.doc_name, file_size_bytes=document.file_size_bytes,
                   document_page_count=document.page_count, document_page_count_source=document.page_count_source)
        if run["operation"] == "compile":
            import json

            ordered = sorted(document.chunks, key=lambda chunk: (chunk.order, chunk.chunk_id))
            run["input_fingerprint"] = hash_text(json.dumps([
                chunk.model_dump(mode="json", include={"chunk_id", "order", "heading_path", "chunk_type", "content", "chart"})
                for chunk in ordered
            ], ensure_ascii=False, sort_keys=True))
            run["chunk_count"] = len(ordered)

# 同一阶段可能包含多个并发调用。区间求并集得到真实经过时间，调用数量单独统计。
def _union_seconds(intervals: list[tuple[float, float]]) -> float:
    total = 0.0
    end = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def record_timing(event: str, start: float, end: float, fields: dict) -> None:
    if event in ("embedding.encode", "embedding.batch"):
        record_embedding(event, fields)
    run = _active.get()
    if run is None:
        return
    entry = run["events"][event]
    entry.append((start, end))
    if event != "llm.chat":
        return
    usage = fields.get("usage")
    values = {}
    if isinstance(usage, dict):
        for key in ("prompt_tokens", "completion_tokens"):
            value = usage.get(key)
            if isinstance(value, int) and value >= 0:
                values[key] = value
                run["tokens"][key] += value
                run["token_samples"][key] += 1
    if run["operation"] == "compile":
        stage = _token_stage.get()
        if fields.get("attempt", 1) > 1:
            stage = "retry"
        elif stage == "compile":
            stage = fields.get("decision", stage)
        stats = run.setdefault("token_stages", {}).setdefault(stage, {
            "calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "incomplete": 0,
        })
        stats["calls"] += 1
        stats["incomplete"] += int(len(values) < 2)
        for key, value in values.items():
            stats[key] += value


# 按知识库、操作和可选文档 ID 记录一次运行，在上下文结束时汇总性能数据。
@contextmanager
def performance_run(scope: Scope, operation: str, *, doc_id: str | None = None):
    """资源属于整个测量进程，重叠任务会共享 CPU 和 RSS。"""
    from app.utils.logger import request_id
    from app.storage.state_store import _scope_dir, _write_json
    import json

    run = {
        "id": uuid4().hex, "request_id": request_id.get(), "operation": operation,
        "doc_id": doc_id, "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "service": "mock_service" if operation == "parse" else "wiki",
        "pid": os.getpid(), "status": "completed", "events": defaultdict(list),
        "tokens": defaultdict(int), "token_samples": defaultdict(int),
    }
    if operation == "compile":
        from app.config import get_settings
        from app.wiki_config import get_wiki_config
        from app.utils.prompt_loader import load_prompt

        settings, config = get_settings(), get_wiki_config()
        run["compile_config"] = {
            "model": settings.llm_model, "extract_model": settings.extract_llm_model or settings.llm_model,
            "embedding_model": settings.embedding_model, "thinking": config.ingest_llm_enable_thinking,
            "reasoning_effort": config.ingest_llm_reasoning_effort,
            "compile_concurrency": config.compile_concurrency, "extract_concurrency": config.extract_concurrency,
            "settings_hash": hash_text(config.model_dump_json()),
            "prompt_hash": hash_text("\n".join(load_prompt(name) for name in (
                "extract.md", "compile.md", "compile_batch.md", "relations.md",
                f"granularity/{config.extraction_granularity}.md",
            ))),
        }
    token = _active.set(run)
    stop = Event()
    samples = []
    process = psutil.Process() if psutil is not None else None
    monitor = ServiceResourceMonitor(operation, run["service"])

    def sample(*, initial=False):
        if process is not None:
            try:
                samples.append(process.memory_info().rss)
            except psutil.Error:
                pass
        monitor.sample(initial=initial)

    def collect():
        while not stop.wait(0.5):
            sample()

    sample(initial=True)
    sampler = Thread(target=collect, daemon=True)
    sampler.start()
    started = perf_counter()
    cpu_start = process_time()
    try:
        with capture_embeddings() as usage:
            run["embedding"] = usage
            yield run
    except BaseException:
        run["status"] = "failed"
        raise
    finally:
        elapsed = perf_counter() - started
        cpu = process_time() - cpu_start
        stop.set()
        sampler.join()
        sample()
        related_resources = monitor.finish()
        _active.reset(token)
        stages = {name: {"seconds": round(_union_seconds(intervals), 3), "calls": len(intervals)}
                  for name, intervals in run.pop("events").items()}
        # macOS 的 ru_maxrss 单位为字节，Linux 为 KiB。它是进程生命周期峰值。
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_bytes = peak if sys.platform == "darwin" else peak * 1024
        run.update(elapsed_seconds=round(elapsed, 3), cpu_seconds=round(cpu, 3),
                   cpu_percent=round(100 * cpu / elapsed, 2) if elapsed else 0,
                   rss_peak_mib=round(max(samples) / 2**20, 2) if samples else None,
                   lifetime_peak_mib=round(peak_bytes / 2**20, 2),
                   related_resources=related_resources,
                   stages=stages)
        run["tokens"] = {key: run["tokens"][key] if run["token_samples"][key] else None
                         for key in ("prompt_tokens", "completion_tokens")}
        try:
            _write_json(_scope_dir(scope) / "performance" / (run["id"] + ".json"), json.dumps(run, ensure_ascii=False))
        except OSError:
            logging.getLogger("uvicorn.error").exception("保存性能记录失败")


def read_performance(scope: Scope, limit: int = 100) -> list[dict]:
    """只读取当前用户与知识库的最近任务。"""
    from app.storage.state_store import _scope_dir
    import json

    paths = sorted((_scope_dir(scope) / "performance").glob("*.json"),
                   key=lambda path: path.stat().st_mtime, reverse=True)
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths[:limit]]


def read_paired_snapshot(scope: Scope) -> dict | None:
    """固定实验按库保存，不受最近任务窗口和后续重编译影响。"""
    return _read_snapshot(scope, "paired10.json")


def read_reused_parse_times(scope: Scope) -> list[float | None]:
    """按原库最近完成顺序读取复用解析耗时，缺少完整计时的文档保留空值。"""
    snapshot = _read_snapshot(scope, "reused_parse.json")
    return snapshot["seconds"] if snapshot else []


def _read_snapshot(scope: Scope, filename: str) -> dict | None:
    import json
    from app.storage.state_store import _scope_dir

    path = _scope_dir(scope) / "experiments" / filename
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
