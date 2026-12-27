"""为实体和概念页面识别更具体的类别，供 Wiki 页面和知识图谱展示。

优先使用分类规则和已有缓存，必要时调用模型，分类结果单独缓存。
"""

import asyncio
import json
import re
from pathlib import Path
from time import time
from typing import Protocol

import httpx
from pydantic import BaseModel, Field, ValidationError

from app.models import Scope
from app.storage.state_store import _scope_dir, _write_json
from app.utils.hashing import hash_text
from app.utils.logger import log_event


class ClassifiablePage(Protocol):
    page_id: str
    title: str
    page_type: str
    summary: str


ENTITY_TYPES = frozenset({"人物", "角色", "公司", "机构", "产品", "基金", "指数", "项目", "设施", "其他实体"})
CONCEPT_TYPES = frozenset({"指标", "方法", "理论", "技术", "行业", "现象", "趋势",
                           "应用领域", "应用场景", "内容形态", "其他概念"})
# 保留原有实体分类缓存的提示词指纹；概念分类随分类体系升级重新计算。
_BASE_PROMPT = """根据 Wiki 标题、上位类型和摘要判断知识对象的具体子类型。只使用提供的资料。
entity 只允许：人物、角色、公司、机构、产品、基金、指数、项目、设施、其他实体。
concept 只允许：指标、方法、理论、技术、行业、其他概念。
区分基金与基金管理公司、具体指数与抽象指标、具体型号与通用技术、具体项目与行业。
例如液冷服务器指数（A股）是指数；AI Infra 若定义通用算力技术与基础设施体系，可归为技术。
一个页面只给最贴切的子类型，证据不足选择相应的“其他”类型。
仅返回 JSON 对象 {"subtypes":{"p1":"公司","p2":"技术"}}，对每个输入 id 返回一个标签。"""
_PROMPT = _BASE_PROMPT.replace(
    "concept 只允许：指标、方法、理论、技术、行业、其他概念。",
    "concept 只允许：指标、方法、理论、技术、行业、现象、趋势、应用领域、应用场景、内容形态、其他概念。\n"
    "现象是可观察的经济、社会或产业变化，如 CPU 涨价潮、芯片缺货潮；趋势是跨时期持续的变化方向。\n"
    "应用领域是技术覆盖的较宽泛用途或业务范围，如 AI 应用；应用场景是具体任务或使用情境，如 AI 影视内容创作、AI 辅助诊断。\n"
    "内容形态是通用的内容表现形式或媒介类型，如 AI 漫剧、微短剧。具体具名的作品、平台或工具仍按实体分类。\n"
    "依据对象的核心含义判断：描述实现原理或技术机制的归入技术，描述可复用操作步骤的归入方法，描述使用目的的归入应用类别。",
)


def _allowed(page_type: str) -> frozenset[str]:
    if page_type == "entity":
        return ENTITY_TYPES
    if page_type == "concept":
        return CONCEPT_TYPES
    return frozenset()


# 根据单个页面的内容特征推断并返回页面子类型名称。
def infer_page_subtype(page: ClassifiablePage) -> str:
    """名称明确时直接判定，模糊对象交给批量语义分类。"""
    title = page.title.strip()
    summary = page.summary[:160]
    if page.page_type == "entity":
        if re.search(r"基金管理(?:有限责任)?公司|(?:股份|有限责任|控股|集团|有限)公司$", title):
            return "公司"
        if re.search(r"ETF|证券投资基金|指数基金|联接基金|货币基金|混合型基金|债券型基金", title, re.I):
            return "基金"
        if re.search(r"指数(?:[（(][^（）()]+[）)])?$", title):
            return "指数"
        if re.search(r"股份$|控股$|集团$|有限公司$|有限责任公司$|股份公司$", title):
            return "公司"
        if re.search(r"研究院$|研究所$|协会$|委员会$|交易所$|大学$|实验室$|基金会$|监管局$", title):
            return "机构"
        if re.search(r"项目$|计划$|工程$|倡议$", title):
            return "项目"
        if re.search(r"发射场$|数据中心$|园区$|基地$", title):
            return "设施"
        if re.search(r"^(?:[^。；]{0,22})?(?:是|为|属于)一家[^。；]{0,20}(?:公司|企业)", summary):
            return "公司"
        if re.search(r"^(?:中国|国内|美国|韩国|日本)?(?:上市|科技|软件|游戏|汽车)?(?:公司|企业)[。。，,]", summary):
            return "公司"
        if re.search(r"^(?:[^。；]{0,20})?(?:是|为)[^。；]{0,22}(?:国际组织|研究机构|非营利组织)", summary):
            return "机构"
        if re.search(r"世界模型$|语言模型$|芯片$|转向系统$|巴士$|手游$|游戏$", title):
            return "产品"
        return "其他实体"
    if page.page_type == "concept":
        if re.search(r"(?:涨价潮|降价潮|缺货潮|裁员潮|并购潮|抢购潮|涨价现象|降价现象)$", title):
            return "现象"
        if re.search(r"趋势$", title):
            return "趋势"
        if re.search(r"(?:漫剧|微短剧|短剧|动画剧|数字漫画)$", title):
            return "内容形态"
        if re.fullmatch(r"(?:AI|AIGC|人工智能|生成式AI|生成式人工智能)\s*(?:应用|应用领域)", title, re.I):
            return "应用领域"
        if re.fullmatch(r"(?:AI|AIGC|人工智能|生成式AI|生成式人工智能)\s*[^。]{0,24}(?:内容创作|内容生成|辅助诊断)", title, re.I):
            return "应用场景"
        if re.search(r"(?:指数|指标|渗透率|增长率|占比|市占率|利润率|产销数据|市场规模)$", title):
            return "指标"
        if re.search(r"(?:算法|方法|策略|流程|测算|评估方法)$", title):
            return "方法"
        if re.search(r"(?:理论|效应|原理|定律)$", title):
            return "理论"
        if re.search(r"(?:技术|计算|架构|协议|接口|纠错|芯片|通信|识别)$", title):
            return "技术"
        if re.search(r"(?:行业|产业|市场|赛道)$", title):
            return "行业"
        return "其他概念"
    return {"person": "人物", "character": "角色", "organization": "机构", "company": "公司",
            "product": "产品", "fund": "基金", "index": "指数", "project": "项目",
            "metric": "指标", "method": "方法", "technology": "技术"}.get(page.page_type, "其他")


class SubtypeEntry(BaseModel):
    label: str = ""
    retry_after: float = 0


class SubtypeCache(BaseModel):
    entries: dict[str, SubtypeEntry] = Field(default_factory=dict)


_cache_write_lock = asyncio.Lock()


def _fingerprint(page: ClassifiablePage) -> str:
    prompt = _BASE_PROMPT if page.page_type == "entity" else _PROMPT
    return hash_text(prompt + "\0" + json.dumps(
        [page.page_type, page.title, page.summary], ensure_ascii=False,
    ))


def _path(scope: Scope) -> Path:
    return _scope_dir(scope) / "graph" / "page_subtypes.json"


def _read_cache(scope: Scope) -> SubtypeCache:
    try:
        return SubtypeCache.model_validate_json(_path(scope).read_bytes())
    except (OSError, ValidationError):
        return SubtypeCache()


async def _save_subtype_entries(scope: Scope, entries: dict[str, SubtypeEntry], *, prefer_existing: bool) -> None:
    if not entries:
        return
    try:
        async with _cache_write_lock:
            latest = await asyncio.to_thread(_read_cache, scope)
            for key, entry in entries.items():
                previous = latest.entries.get(key)
                if previous and previous.label and (prefer_existing or not entry.label):
                    continue
                latest.entries[key] = entry
            await asyncio.to_thread(_write_json, _path(scope), latest.model_dump_json())
    except OSError as exc:
        log_event("graph.subtype_cache_write_failed", error_type=type(exc).__name__)


async def remember_published_subtypes(
    scope: Scope, pages: list[ClassifiablePage], labels: dict[str, str],
) -> None:
    """复用新文档抽取时给出的可靠子类型，避免发布后再次调用模型。"""
    entries = {}
    for page in pages:
        label = labels.get(page.page_id)
        if label in _allowed(page.page_type) and label not in {"其他实体", "其他概念"}:
            entries[_fingerprint(page)] = SubtypeEntry(label=label)
    await _save_subtype_entries(scope, entries, prefer_existing=False)


# 按页面内容指纹读取缓存，未命中时使用规则分类，避免触发模型调用。
def cached_page_subtypes(scope: Scope, pages: list[ClassifiablePage]) -> dict[str, str]:
    cache = _read_cache(scope)
    result = {}
    for page in pages:
        entry = cache.entries.get(_fingerprint(page))
        result[page.page_id] = entry.label if entry and entry.label in _allowed(page.page_type) else infer_page_subtype(page)
    return result


# 根据页面内容和模型开关确定分类，返回页面 ID 到子类型的映射。
async def classify_page_subtypes(scope: Scope, pages: list[ClassifiablePage], *, model: str,
                                 enabled: bool, call_model) -> dict[str, str]:
    """仅对规则无法确定的旧页或新增页面分批调用模型，并按内容指纹复用结果。"""
    cache = await asyncio.to_thread(_read_cache, scope)
    result = {}
    pending_by_key = {}
    for page in pages:
        key = _fingerprint(page)
        entry = cache.entries.get(key)
        label = infer_page_subtype(page)
        if entry and entry.label in _allowed(page.page_type):
            label = entry.label
        elif enabled and _allowed(page.page_type) and label in {"其他实体", "其他概念"} and (
            not entry or entry.retry_after <= time()
        ):
            pending_by_key.setdefault(key, page)
        result[page.page_id] = label

    pending = list(pending_by_key.items())
    semaphore = asyncio.Semaphore(2)

    async def classify_batch(batch):
        payload = {"pages": [{"id": f"p{index}", "title": page.title[:100], "type": page.page_type,
                              "summary": page.summary[:160]} for index, (_, page) in enumerate(batch, 1)]}
        try:
            async with semaphore:
                data = await asyncio.wait_for(call_model(
                    _PROMPT, json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                    model=model, max_output_tokens=3000, enable_thinking=False,
                ), timeout=35)
            labels = data.get("subtypes", {})
            if not isinstance(labels, dict):
                labels = {}
        except (TimeoutError, ValueError, httpx.HTTPError, NotImplementedError) as exc:
            log_event("graph.subtype_classification_failed", error_type=type(exc).__name__)
            labels = {}
        for index, (key, page) in enumerate(batch, 1):
            label = labels.get(f"p{index}")
            if isinstance(label, str) and label in _allowed(page.page_type):
                cache.entries[key] = SubtypeEntry(label=label)
                result[page.page_id] = label
            else:
                cache.entries[key] = SubtypeEntry(retry_after=time() + 60)

    await asyncio.gather(*(classify_batch(pending[start:start + 128])
                           for start in range(0, len(pending), 128)))
    for page in pages:
        entry = cache.entries.get(_fingerprint(page))
        if entry and entry.label in _allowed(page.page_type):
            result[page.page_id] = entry.label
    if pending:
        await _save_subtype_entries(scope, {key: cache.entries[key] for key, _ in pending}, prefer_existing=True)
    return result
