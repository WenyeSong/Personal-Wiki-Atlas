"""调用语言模型从原文切块中提取实体和概念，并核对每个对象引用的原文证据。

抽取时使用 extract.md 和知识粒度提示词。
"""

import json

from pydantic import TypeAdapter, ValidationError

from app.config import get_settings
from app.clients.llm_client import CHAT_TEMPLATE_RESERVE, INPUT_TOKEN_LIMIT, LLMResponseError, call_llm
from app.models import Chunk, KnowledgeObject, SourceRef
from app.utils.logger import log_event
from app.utils.performance import token_stage
from app.utils.prompt_loader import ingest_prompt
from app.wiki_config import WikiConfig


#传入名称，防止把文档本身提取成知识对象
def _document_prefix(document_name: str, document_type: str) -> str:
    metadata = {key: value for key, value in {
        "document_name": document_name, "document_type": document_type,
    }.items() if value}
    return _compact_json(metadata) + "\n" if metadata else ""


def _chunk_record(chunk: Chunk, ref: str) -> dict:
    # 模型只需引用批次内唯一的短编号，真实知识库和文档标识由后端映射。
    return {"ref": ref, "chunk_id": chunk.chunk_id, "order": chunk.order,
            "chunk_type": chunk.chunk_type, "heading_path": chunk.heading_path, "content": chunk.content}


def _compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


# 依据抽取配置和文档信息计算上下文预算，返回按预算分组的原文片段。
# 将排序后的完整原文片段分成符合预算的批次。
# 相邻批次按配置重叠，单条片段超预算时会报错。
def prepare_context(chunks: list[Chunk], config: WikiConfig, *, document_name: str = "", document_type: str = "") -> list[list[Chunk]]:
    # 在装入 Chunk 前扣除系统提示和共用客户端的消息模板预留。
    budget = min(config.extract_input_max_bytes, INPUT_TOKEN_LIMIT) - CHAT_TEMPLATE_RESERVE
    _, system_bytes = ingest_prompt("extract.md", config.extraction_granularity)
    budget -= system_bytes + len(_document_prefix(document_name, document_type).encode("utf-8"))
    batches: list[list[Chunk]] = []
    batch: list[Chunk] = []
    sizes = {}
    size = 2
    # 保持文档顺序；同一排序值下以标题路径和 Chunk ID 确定顺序。
    for chunk in sorted(chunks, key=lambda item: (item.doc_id, item.order, item.heading_path, item.chunk_id)):
        cost = len(_compact_json(_chunk_record(chunk, f"r{len(chunks)}")).encode("utf-8")) + 1
        if cost + 2 > budget:
            raise ValueError("一个完整 Chunk 超出抽取预算")
        if batch and size + cost > budget:
            batches.append(batch)
            batch = batch[-config.context_overlap_chunks:] if config.context_overlap_chunks else []
            size = 2 + sum(sizes[item.source_ref] for item in batch)
            while size + cost > budget:
                size -= sizes[batch.pop(0).source_ref]
        batch.append(chunk)
        sizes[chunk.source_ref] = cost
        size += cost
    if batch:
        batches.append(batch)
    return batches


# 确认知识对象引用的片段均来自当前批次。
# 每条事实的来源还必须属于其知识对象的来源集合。
# 对照输入片段检查模型抽取结果，返回通过校验的知识对象。
def validate_extraction(objects: list[KnowledgeObject], chunks: list[Chunk]) -> list[KnowledgeObject]:
    refs = {chunk.source_ref for chunk in chunks}
    validated = []
    repaired = 0
    for object_number, item in enumerate(objects, 1):
        sources = set(item.sources)
        if not sources <= refs:
            raise LLMResponseError(f"第 {object_number} 个抽取对象包含批次之外的证据")
        for fact_number, fact in enumerate(item.facts, 1):
            fact_refs = set(fact.sources)
            if not fact_refs <= refs:
                raise LLMResponseError(f"第 {object_number} 个抽取对象的第 {fact_number} 条事实引用了批次之外的证据")
        # 事实已经通过当前批次的来源校验，自动补齐对象的引用集合。
        combined = list(dict.fromkeys([*item.sources, *(ref for fact in item.facts for ref in fact.sources)]))
        if combined != item.sources:
            repaired += len(set(combined) - sources)
            item = item.model_copy(update={"sources": combined})
        validated.append(item)
    if repaired:
        log_event("ingest.extract_source_repair", added=repaired)
    return validated


def _remove_misplaced_aliases(objects: object) -> object:
    if not isinstance(objects, list):
        return objects
    removed = 0
    cleaned = []
    for item in objects:
        if isinstance(item, dict) and isinstance(aliases := item.get("aliases"), list):
            # 只清理错放到别名里的引用对象。真正的证据仍由 sources 独立校验。
            valid_aliases = [alias for alias in aliases if not (
                isinstance(alias, dict) and {"kb_id", "doc_id", "chunk_id"} <= alias.keys()
            )]
            removed += len(aliases) - len(valid_aliases)
            item = {**item, "aliases": valid_aliases}
        cleaned.append(item)
    if removed:
        log_event("ingest.extract_alias_cleanup", removed=removed)
    return cleaned


def _expand_source_refs(objects: object, references: dict[str, SourceRef]) -> object:
    """模型使用短编号；兼容历史完整引用，最终仍统一校验原文范围。"""
    if not isinstance(objects, list):
        return objects

    def expand(value):
        if not isinstance(value, dict) or not isinstance(value.get("sources"), list):
            return value
        sources = []
        for ref in value["sources"]:
            if isinstance(ref, str):
                if ref not in references:
                    raise LLMResponseError(f"抽取引用了批次之外的证据编号 {ref}")
                ref = references[ref].model_dump()
            sources.append(ref)
        return {**value, "sources": sources}

    expanded = []
    for item in objects:
        item = expand(item)
        if isinstance(item, dict) and isinstance(item.get("facts"), list):
            item = {**item, "facts": [expand(fact) for fact in item["facts"]]}
        expanded.append(item)
    return expanded


# 用抽取提示词和粒度规则处理一批原文片段。
# 将模型输出解析成知识对象并验证证据范围。
# 根据编译配置从文档片段中抽取知识，返回校验后的知识对象列表。
async def extract_knowledge(chunks: list[Chunk], config: WikiConfig, *, document_name: str = "", document_type: str = "") -> list[KnowledgeObject]:
    settings = get_settings()
    """输入一批完整 Chunk，返回带合法来源标识的知识对象。"""
    system, _ = ingest_prompt("extract.md", config.extraction_granularity)
    # 图表读数已有文本表示，完整数据表仅供 Wiki 展示，避免在抽取上下文中重复。
    reference_map = {f"r{index}": chunk.source_ref for index, chunk in enumerate(chunks, 1)}
    prompt = _document_prefix(document_name, document_type) + _compact_json([_chunk_record(chunk, ref) for chunk, ref in zip(chunks, reference_map, strict=True)])
    for attempt in (1, 2):
        # 模型接口 Chat Completions：仅重发当前批次的原文，让模型重新生成有据可查的结果。
        with token_stage("extract" if attempt == 1 else "retry"):
            response = await call_llm(
                system, prompt, max_output_tokens=config.extract_output_max_tokens,
                enable_thinking=config.ingest_llm_enable_thinking,
                reasoning_effort=config.ingest_llm_reasoning_effort,
                model=settings.extract_llm_model or None,
            )
        try:
            objects = TypeAdapter(list[KnowledgeObject]).validate_python(
                _expand_source_refs(_remove_misplaced_aliases(response.get("objects")), reference_map),
            )
            return validate_extraction(objects, chunks)
        except ValidationError as exc:
            fields = [".".join(map(str, error["loc"])) for error in exc.errors()[:3]]
            detail = "、".join(field or "objects" for field in fields)
            raise LLMResponseError(f"知识抽取返回的对象格式无效（字段 {detail}）") from None
        except LLMResponseError as exc:
            if attempt == 2:
                raise LLMResponseError(f"本批抽取重试后引用仍无效。{exc}") from None
            log_event("ingest.extract_citation_retry", attempt=2, reason=str(exc))
            system += (
                "\n\n本批的上次输出未通过引用校验。重新抽取，仅使用本次输入中的 ref 字符串。"
                "对象的 sources 必须包含其事实引用的所有来源。省略缺少本批原文证据的事实或对象。"
            )
