"""用本地 JSON 文件保存和读取文档编译状态、跳过的对象、查重结果、同步报告和巡检报告。"""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from app.models import DocumentChange, IngestState, LintReport, RetrievalLog, Scope, SourceRef
from app.utils.hashing import hash_text
from app.utils.logger import request_id


STATE_DIR = Path(__file__).resolve().parents[2] / "data" / "logs" / "ingest"


# 按用户和知识库范围定位本地状态目录。
# 使用范围对象的哈希作为目录名。
def _scope_dir(scope: Scope) -> Path:
    return STATE_DIR / hash_text(scope.model_dump_json())


# 按范围和文档 ID 定位一条导入状态。
# 在线程中读取文件，避免阻塞异步流程。
# 根据知识库和文档 ID 读取编译状态，没有历史记录时返回 None。
async def get_ingest_state(scope: Scope, doc_id: str) -> IngestState | None:
    path = _scope_dir(scope) / f"{hash_text(doc_id)}.json"

    # 读取并解析指定文档的导入状态文件。
    # 文件不存在时返回空值。
    def read() -> IngestState | None:
        try:
            return IngestState.model_validate_json(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    return await asyncio.to_thread(read)


# 读取当前范围的全部导入状态文件。
# 将文件内容解析为状态对象后返回。
async def list_ingest_states(scope: Scope) -> list[IngestState]:
    return await asyncio.to_thread(
        lambda: [IngestState.model_validate_json(path.read_text(encoding="utf-8"))
                 for path in _scope_dir(scope).glob("*.json")]
    )


# 根据状态中的用户、知识库和文档 ID 选择文件。
# 在线程中写入序列化后的导入状态。
async def save_ingest_state(state: IngestState) -> None:
    scope = Scope(user_id=state.user_id, kb_id=state.kb_id)
    path = _scope_dir(scope) / f"{hash_text(state.doc_id)}.json"

    await asyncio.to_thread(_write_json, path, state.model_dump_json())


# 在目标目录内创建临时文件并写入 JSON 文本。
# 写入完成后用临时文件原子替换目标路径。
def _write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(payload)
    Path(temp.name).replace(path)


# 根据访问范围和事件类型确定存储目录。
# 为每次事件分配独立文件并写入数据。
async def _record_event(scope: Scope, kind: str, payload: dict) -> Path:
    path = _scope_dir(scope) / kind / f"{uuid4().hex}.json"
    await asyncio.to_thread(_write_json, path, json.dumps(payload, ensure_ascii=False))
    return path


# 保存一次检索的命中和原文引用信息。
# 日志用查询哈希代替原始查询文本。
async def record_retrieval(log: RetrievalLog) -> None:
    scope = Scope(user_id=log.user_id, kb_id=log.kb_id)
    payload = log.model_dump(mode="json", exclude={"query"})
    payload["query_hash"] = hash_text(log.query)
    payload["request_id"] = request_id.get()
    await _record_event(scope, "retrieval", payload)


# 保存一次回答所用的引用及 UTC 时间。
# 写入前对来源标识去重。
async def record_citation(scope: Scope, refs: list[SourceRef]) -> None:
    await _record_event(scope, "citation", {
        "timestamp": datetime.now(UTC).isoformat(),
        "sources": [ref.model_dump(mode="json") for ref in dict.fromkeys(refs)],
    })


# 汇总指定文档的统计项，返回各项名称到计数的映射。
# 读取指定范围内某篇文档的命中和引用统计。
# 将文件读写相关的统计操作放在线程中执行。
async def get_document_statistics(scope: Scope, doc_id: str) -> dict[str, int]:
    # 逐条读取检索和引用事件，按事件内去重的来源统计。
    # 分别累计文档命中次数、片段命中总数和引用总数。
    def count() -> dict[str, int]:
        root = _scope_dir(scope)
        stats = {"chunk_hits": 0, "document_hits": 0, "citations": 0}
        for event in (root / "retrieval").glob("*.json"):
            refs = {SourceRef.model_validate(row) for row in json.loads(event.read_text(encoding="utf-8"))["sources"]}
            hits = sum(ref.doc_id == doc_id for ref in refs)
            stats["chunk_hits"] += hits
            stats["document_hits"] += bool(hits)
        for event in (root / "citation").glob("*.json"):
            refs = {SourceRef.model_validate(row) for row in json.loads(event.read_text(encoding="utf-8"))["sources"]}
            stats["citations"] += sum(ref.doc_id == doc_id for ref in refs)
        return stats

    return await asyncio.to_thread(count)


# 把判定为重复的候选文档 ID 写入 .duplicates
# 使用文档哈希为去重结果命名。
async def save_dedup_result(scope: Scope, doc_id: str, matches: list[str]) -> None:
    path = _scope_dir(scope) / f"{hash_text(doc_id)}.duplicates"
    await asyncio.to_thread(_write_json, path, json.dumps(matches))


# 按报告 ID 保存巡检结果及待确认方案。
# 同时记录 UTC 时间，便于查询各次巡检结果。
async def save_lint_report(scope: Scope, report: LintReport, *, from_ingest: bool = False) -> None:
    if report.report_id is None:
        report = report.model_copy(update={"report_id": uuid4()})
    path = _scope_dir(scope) / "lint" / f"{report.report_id.hex}.json"
    payload = {"timestamp": datetime.now(UTC).isoformat(), "from_ingest": from_ingest,
               "report": report.model_dump(mode="json")}
    await asyncio.to_thread(_write_json, path, json.dumps(payload, ensure_ascii=False))


async def lint_history(scope: Scope) -> list[tuple[datetime, UUID, bool]]:
    """仅列当前库的报告。旧文件未标明类型时，通过文档状态识别编译建议。"""
    def collect():
        directory = _scope_dir(scope)
        history = []
        legacy_ids = None
        for path in (directory / "lint").glob("*.json"):
            try:
                report_id = UUID(hex=path.stem)
                data = json.loads(path.read_text(encoding="utf-8"))
                if "from_ingest" not in data and legacy_ids is None:
                    legacy_ids = set()
                    for state in directory.glob("*.json"):
                        try:
                            legacy_ids.add(json.loads(state.read_text(encoding="utf-8")).get("merge_review_report_id"))
                        except (FileNotFoundError, ValueError, AttributeError):
                            continue
                from_ingest = data.get("from_ingest", str(report_id) in (legacy_ids or ()))
                history.append((datetime.fromisoformat(data["timestamp"]), report_id, from_ingest))
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                # 某一次快照损坏或已被清理时，其他报告仍可打开。
                continue
        return sorted(history, reverse=True)

    return await asyncio.to_thread(collect)


# 在当前知识库和用户范围内回读已保存的报告。
# 查不到对应报告时返回空值。
async def read_lint_report(scope: Scope, report_id: UUID) -> LintReport | None:
    path = _scope_dir(scope) / "lint" / f"{report_id.hex}.json"
    try:
        text = await asyncio.to_thread(path.read_text, encoding="utf-8")
    except FileNotFoundError:
        return None
    return LintReport.model_validate(json.loads(text)["report"]).model_copy(update={"report_id": report_id})


# 将变更清单、处理成功和失败的文档 ID 写入当前知识库，返回报告路径。
async def save_sync_report(
    scope: Scope, changes: list[DocumentChange], processed_doc_ids: list[str], failed_doc_ids: list[str],
    *, auto_ingest: bool,
) -> Path:
    """记录本次同步发现的文档与自动重编译结果。"""
    return await _record_event(scope, "sync", {
        "timestamp": datetime.now(UTC).isoformat(),
        **scope.model_dump(),
        "auto_ingest": auto_ingest,
        "pending_doc_ids": [change.doc_id for change in changes],
        "changes": [change.model_dump() for change in changes],
        "processed_doc_ids": processed_doc_ids,
        "failed_doc_ids": failed_doc_ids,
    })
