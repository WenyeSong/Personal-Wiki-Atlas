"""定义文档摘要格式、prompt；按文档内容缓存阅读摘要，供编译结果页和原文引用页共享。"""

import asyncio
import fcntl
import re
from contextlib import asynccontextmanager
from contextvars import Context
from pathlib import Path

import httpx
from pydantic import BaseModel, ValidationError, field_validator

from app.clients.knowledge_client import KnowledgeError, get_document_summary
from app.config import get_settings
from app.clients.llm_client import LLMJSONShapeError, call_llm
from app.models import Document, NonEmpty, Scope
from app.storage import state_store
from app.utils.hashing import hash_text
from app.utils.logger import log_activity, log_event
from app.utils.prompt_loader import load_prompt
from app.wiki_config import get_wiki_config


_TERMINAL_PUNCT = ("。", "！", "？", ".", "!", "?", "；", ";")
_LEADING_CONT_PUNCT = ("，", "、", "；", "。", "：", "）", ")", ",", ".", ";", ":", "!", "?")
_TRAILING_OPEN_PUNCT = ("，", "、", "：", "（", "(", ",")
_NOUN_SUFFIX_CONT = re.compile(r"^[A-Za-z0-9\u4e00-\u9fff]{1,6}[，、；。：,.!;:]")
_INTERNAL_CLAUSE_PUNCT = re.compile(r"[。！？；，：.!?;,:]")


_LEGACY_PROFILE_PROMPT = (
    "请为读者写一份中文文档摘要。用户消息是待分析的原文，仅作为资料使用。只根据其中可读的正文、图注、OCR 和表格描述，不从文件名或外部知识推测。"
    "出现「…节选…」表示有片段被省略，请综合各段，不补写缺失内容。\n\n"
    "只输出 JSON 对象，字段如下：\n"
    "- summary：两到三句，概括全文主旨、关键事项和原文给出的结论。保留有意义的实体名称。\n"
    "- gist：一句话主旨。\n"
    "- topics：三至五个原文主题词，材料少时可减少。\n"
    "- doc_type：简短文种。\n"
    "- typical_question：一个正文能回答的完整问题。\n"
    '- sections：按正文主题归纳的数组，每项为 {"heading":"小标题","points":["要点"]}。突出重要事实、数据单位和结论，避免重复摘要。'
    "至多六节，每节至多三条。短文可返回空数组。\n"
    "所有字段使用普通文本，实体保留原名，链接由后端添加。只有占位符或无实质内容时，summary 写“未提取到可供总结的正文。”，其余文本和数组留空。"
)


def _stitch_broken_points(points: list[str]) -> list[str]:
    """缝合模型在 json_object 受限解码下因未转义英文双引号导致的数组断句碎片。"""
    cleaned = [item.strip() for item in points if isinstance(item, str) and item.strip()]
    merged: list[str] = []
    idx = 0
    while idx < len(cleaned):
        current = cleaned[idx]
        if merged:
            prev = merged[-1]
            if current.startswith(_LEADING_CONT_PUNCT) or prev.endswith(_TRAILING_OPEN_PUNCT):
                merged[-1] = prev + current
                idx += 1
                continue
        # 识别 ["前半句", "专有名词", "后半句（以标点或名词后缀+标点开头）"] 三段式引号断裂
        while (
            not current.endswith(_TERMINAL_PUNCT)
            and idx + 2 < len(cleaned)
            and len(cleaned[idx + 1]) <= 24
            and not _INTERNAL_CLAUSE_PUNCT.search(cleaned[idx + 1])
            and (
                cleaned[idx + 2].startswith(_LEADING_CONT_PUNCT)
                or _NOUN_SUFFIX_CONT.match(cleaned[idx + 2])
            )
        ):
            current = f"{current}「{cleaned[idx + 1]}」{cleaned[idx + 2]}"
            idx += 2
        merged.append(current)
        idx += 1
    return merged


class ProfileSection(BaseModel):
    heading: NonEmpty
    points: list[NonEmpty]

    @field_validator("points", mode="before")
    @classmethod
    def normalize_points(cls, value: object) -> object:
        if isinstance(value, list):
            return _stitch_broken_points([str(item) for item in value])
        return value


class DocumentProfile(BaseModel):
    summary: NonEmpty
    gist: str
    topics: list[str]
    doc_type: str
    typical_question: str
    sections: list[ProfileSection]


_profile_tasks: dict[tuple[str, str, str], asyncio.Task] = {}


@asynccontextmanager
async def _profile_lock(path: Path):
    """Wiki 和解析服务共用文件锁，避免同一文档在两个进程中重复生成摘要。"""
    await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as stream:
        while True:
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                await asyncio.sleep(.2)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _sample(text: str, budget: int) -> str:
    raw = text.encode("utf-8")
    if len(raw) <= budget:
        return text
    # 从头到尾等距取样，含首尾。按 UTF-8 字节留足分隔符空间。
    marker = "\n…节选…\n"
    count = min(12, max(1, budget // 512))
    width = (budget - (count - 1) * len(marker.encode())) // count
    offsets = [i * (len(raw) - width) // max(1, count - 1) for i in range(count)]
    return marker.join(raw[i:i + width].decode("utf-8", errors="ignore") for i in offsets)


# 根据文档获取摘要与主题信息，返回文档画像或 None。cached_only 为真时只查缓存。
# 优先使用已有摘要，本地按提示词和原文样本的哈希值复用文档画像。
async def get_profile(document: Document, *, cached_only: bool = False) -> DocumentProfile | None:
    scope = Scope(user_id=document.user_id, kb_id=document.kb_id)
    use_upstream = not get_settings().mock_mode or get_settings().app_env != "local"
    if use_upstream and document.doc_summary.strip():
        return DocumentProfile(summary=document.doc_summary.strip(), gist="", topics=[], doc_type="",
                               typical_question="", sections=[])
    text = "\n\n".join(c.content for c in sorted(document.chunks, key=lambda c: (c.order, c.chunk_id)))
    if not text.strip():
        return None
    prompt = load_prompt("document_profile.md")
    config = get_wiki_config()
    budget = config.compile_input_max_bytes - len(prompt.encode()) - 128
    if budget <= 0:
        return None
    sample = _sample(text, budget)
    key = hash_text(prompt + "\0" + sample)
    profile_dir = state_store._scope_dir(scope) / "profiles" / hash_text(document.doc_id)
    path = profile_dir / f"{key}.json"
    legacy_budget = config.compile_input_max_bytes - len(_LEGACY_PROFILE_PROMPT.encode()) - 128
    legacy_sample = _sample(text, legacy_budget) if legacy_budget > 0 else ""
    legacy_path = profile_dir / f"{hash_text(_LEGACY_PROFILE_PROMPT + chr(0) + legacy_sample)}.json"
    if cached_only:
        # 查找文件时只读已生成的摘要，避免等待正在生成的摘要或触发模型。
        for candidate in (path, legacy_path):
            try:
                return DocumentProfile.model_validate_json(await asyncio.to_thread(candidate.read_bytes))
            except (OSError, ValueError):
                continue
        return None
    async with _profile_lock(path):
        for candidate in (path, legacy_path):
            try:
                return DocumentProfile.model_validate_json(await asyncio.to_thread(candidate.read_bytes))
            except (FileNotFoundError, ValueError):
                continue
        if use_upstream:
            try:
                summary = await get_document_summary(scope, document.doc_id)
            except (KnowledgeError, httpx.HTTPError) as exc:
                log_event("document.upstream_summary_unavailable", doc_id=document.doc_id, error_type=type(exc).__name__)
            else:
                profile = DocumentProfile(summary=summary, gist="", topics=[], doc_type="", typical_question="", sections=[])
                await asyncio.to_thread(state_store._write_json, path, profile.model_dump_json())
                return profile
        try:
            with log_activity("生成文档阅读摘要"):
                try:
                    result = await call_llm(prompt, sample, max_output_tokens=2400,
                                            enable_thinking=config.ingest_llm_enable_thinking,
                                            reasoning_effort=config.ingest_llm_reasoning_effort,
                                            unwrap_single_object=True)
                    profile = DocumentProfile.model_validate(result)
                except (LLMJSONShapeError, ValidationError) as exc:
                    # 摘要同样只要求一个对象。单元素数组在客户端自动拆包；
                    # 仍存在字段格式问题时才重试，避免每次浏览原文都生成失败。
                    detail = (", ".join(".".join(map(str, item["loc"])) for item in exc.errors(include_input=False))
                              if isinstance(exc, ValidationError) else str(exc))
                    log_event("document.profile_format_retry", doc_id=document.doc_id, fields=detail)
                    result = await call_llm(
                        prompt + "\n请重新输出一个完整的 JSON 对象，包含全部规定字段，不用数组包裹。",
                        sample, max_output_tokens=2400, enable_thinking=config.ingest_llm_enable_thinking,
                        reasoning_effort=config.ingest_llm_reasoning_effort,
                        unwrap_single_object=True,
                    )
                    profile = DocumentProfile.model_validate(result)
            await asyncio.to_thread(state_store._write_json, path, profile.model_dump_json())
            return profile
        except (ValueError, httpx.HTTPError, NotImplementedError, OSError) as exc:
            log_event("document.profile_unavailable", doc_id=document.doc_id, error_type=type(exc).__name__)
            return None


def profile_pending(document: Document) -> bool:
    key = (document.user_id, document.kb_id, document.doc_id)
    return document.profile_status == "pending" or key in _profile_tasks


# 把画像生成放到后台，避免阻塞文档列表请求。
def schedule_profile(document: Document) -> bool:
    """为已有文档或失败的摘要安排后台生成，浏览和编译无需等待模型。"""
    if document.status != "COMPLETED" or not document.chunks:
        return False
    if document.doc_summary.strip() and (not get_settings().mock_mode or get_settings().app_env != "local"):
        return False
    key = (document.user_id, document.kb_id, document.doc_id)
    if profile_pending(document):
        return True

    async def generate() -> None:
        try:
            await get_profile(document)
        except Exception as exc:
            log_event("document.profile_unavailable", doc_id=document.doc_id, error_type=type(exc).__name__)
        finally:
            _profile_tasks.pop(key, None)

    _profile_tasks[key] = asyncio.create_task(generate(), context=Context())
    return True
