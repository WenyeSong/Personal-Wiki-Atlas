"""在后台执行问答任务，保存生成进度和回答，并按用户及知识库分页读取历史会话。"""
import asyncio
import json
import logging
import sqlite3
import time
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
from uuid import UUID

from app.models import Scope
from app.utils.hashing import hash_text

CHAT_DIR = Path(__file__).resolve().parents[2] / "data" / "logs" / "chat"
PAGE_SIZE = 20
_tasks: set[asyncio.Task] = set()
logger = logging.getLogger(__name__)
current_turn_id = ContextVar("chat_turn_id", default=None)
_preview_sink = ContextVar("chat_preview_sink", default=None)


async def publish_preview(pages, chunks):
    """只在当前聊天任务中发布已通过范围校验的证据摘要。"""
    sink = _preview_sink.get()
    if sink is None:
        return
    excerpts = {}
    for chunk in chunks:
        excerpts.setdefault(chunk["doc_id"], {
            "doc_id": chunk["doc_id"], "chunk_id": chunk["chunk_id"],
            "title": " / ".join(chunk.get("heading_path") or [])[:100],
            "summary": chunk["content"][:240],
        })
    preview = {
        "pages": [{"page_id": p.page_id, "title": p.title, "summary": p.summary[:240]} for p in pages],
        "documents": list(excerpts.values()),
    }
    try:
        await sink(preview)
    except sqlite3.Error:
        logger.exception("保存检索预览失败")



@contextmanager
def _database(scope):
    CHAT_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = CHAT_DIR / (hash_text(scope.model_dump_json()) + ".sqlite3")
    with closing(sqlite3.connect(path)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""CREATE TABLE IF NOT EXISTS turns (
            seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, question TEXT NOT NULL,
            created REAL NOT NULL, updated REAL NOT NULL, status TEXT NOT NULL, result TEXT
        )""")
        yield db


def _insert(scope, job_id, question):
    now = time.time()
    with _database(scope) as db:
        added = db.execute("""INSERT INTO turns(id,question,created,updated,status)
                              VALUES (?,?,?,?,'running') ON CONFLICT(id) DO NOTHING""",
                           (job_id, question, now, now)).rowcount
        if not added and db.execute("SELECT question FROM turns WHERE id=?", (job_id,)).fetchone()[0] != question:
            raise ValueError("任务编号已用于其他问题")
        return bool(added)


def _update(scope, job_id, status, result=None):
    with _database(scope) as db:
        db.execute("UPDATE turns SET status=?, updated=?, result=COALESCE(?, result) WHERE id=? AND status='running'",
                   (status, time.time(), result, job_id))


async def _run(scope, job_id, question, query):
    preview = None

    async def save_preview(data):
        nonlocal preview
        preview = data
        await asyncio.to_thread(_update, scope, job_id, "running", json.dumps({"preview": data}, ensure_ascii=False))

    turn = current_turn_id.set(job_id)
    token = _preview_sink.set(save_preview)
    try:
        work = asyncio.create_task(query(scope.user_id, scope.kb_id, question))
    finally:
        current_turn_id.reset(turn)
        _preview_sink.reset(token)
    try:
        # 多进程共享本地数据库。定期更新状态，避免异常退出后一直显示生成中。
        while not work.done():
            await asyncio.wait([work], timeout=30)
            if not work.done():
                await asyncio.to_thread(_update, scope, job_id, "running")
        response = work.result()
        # 只存展示用的字段，不复制完整 Wiki 正文和证据块。
        result = response.model_dump(mode="json", include={
            "mode": True, "answer": True, "sources": True, "documents": True,
            "pages": {"__all__": {"page_id", "title", "summary"}},
        })
        if preview:
            result["preview"] = preview
        await asyncio.to_thread(_update, scope, job_id, "completed", json.dumps(result, ensure_ascii=False))
    except asyncio.CancelledError:
        await asyncio.to_thread(_update, scope, job_id, "interrupted")
        raise
    except Exception:
        logger.exception("问答任务失败 %s", job_id)
        await asyncio.to_thread(_update, scope, job_id, "failed")
    finally:
        if not work.done():
            work.cancel()
            await asyncio.gather(work, return_exceptions=True)


# 根据知识库、任务 ID、问题和查询函数启动后台问答，结果通过历史记录读取。
async def submit(scope: Scope, job_id: UUID, question: str, query):
    key = str(job_id)
    if await asyncio.to_thread(_insert, scope, key, question):
        task = asyncio.create_task(_run(scope, key, question, query), name="chat-" + key)
        _tasks.add(task)
        task.add_done_callback(_tasks.discard)


async def shutdown():
    tasks = list(_tasks)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


def question_labels(scope: Scope, ids: list[str]) -> dict[str, str]:
    """仅在查看统计时按当前库的任务 ID 读取问题摘要，不重复保存问题。"""
    if not ids:
        return {}
    with _database(scope) as db:
        params = ",".join("?" for _ in ids)
        rows = db.execute(f"SELECT id, substr(question, 1, 100) FROM turns WHERE id IN ({params})", ids)
        return dict(rows)


# 用知识库范围和可选的游标、任务 ID 查询对话，返回本页记录和下一页游标。
def history(scope: Scope, before: int | None, job_id: UUID | None):
    with _database(scope) as db:
        if job_id:
            rows = db.execute("SELECT * FROM turns WHERE id=?", (str(job_id),)).fetchall()
        else:
            rows = db.execute("SELECT * FROM turns WHERE seq < ? ORDER BY seq DESC LIMIT ?",
                              (before or 2**63 - 1, PAGE_SIZE + 1)).fetchall()
    turns = []
    for row in reversed(rows[:PAGE_SIZE]):
        status = row["status"]
        if status == "running" and time.time() - row["updated"] > 180:
            status = "interrupted"
        result = json.loads(row["result"]) if row["result"] else {}
        preview = result.pop("preview", None)
        turns.append(dict(id=row["id"], question=row["question"], created=row["created"],
                          status=status, result=result or None, preview=preview))
    return {"turns": turns, "before": rows[PAGE_SIZE - 1]["seq"] if len(rows) > PAGE_SIZE else None}
