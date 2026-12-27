"""在 Milvus 中创建、读取、更新和删除 Wiki 页面，并按名称和别名查找已有页面。

写入时复用输入未变化的向量，需要重新计算时调用向量模型。
"""

import asyncio
import json
import re
import unicodedata
from datetime import UTC, datetime
from typing import Any

from app.clients.embedding_client import batch_embed
from app.clients.milvus_client import get_client
from app.config import get_settings
from app.models import GraphPage, Relation, Scope, WikiPage
from app.graph.relations import merge_relations
from app.utils.hashing import hash_text


PAGE_FIELDS = list(WikiPage.model_fields)
# 合并后保留旧页原内容，并通过专用关系记录跳转目标。
MERGED_PAGE_TYPE = "__wiki_merged__"
MERGE_RELATION = "__wiki_merge_redirect__"
page_write_lock = asyncio.Lock()


# 对名称执行 Unicode 兼容规范化和大小写折叠。
# 去除首尾空白，并把连续空白合并为单个空格。
def normalize_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", name).casefold().split())


def coordinated_parts(name: str) -> list[str]:
    """识别括号之外的并列连接词，避免把括号内的正式名称拆开。"""
    text = normalize_name(name)
    depth = 0
    parts = []
    start = 0
    for match in re.finditer(r"\(|\)|以及|与|和|及|、|\s+(?:and|&|/)\s+", text):
        token = match[0]
        if token == "(":
            depth += 1
        elif token == ")":
            depth = max(0, depth - 1)
        elif not depth:
            parts.append(text[start:match.start()].strip())
            start = match.end()
    parts.append(text[start:].strip())
    return parts if len(parts) > 1 and all(parts) else [text]


def identity_names(name: str) -> set[str]:
    """识别明确的名称及括号中的英文简称，例如 TEx (Token Exchange)。"""
    normalized = normalize_name(name)
    result = {normalized}
    if len(coordinated_parts(name)) > 1:
        return result - {""}
    match = re.fullmatch(r"(.+?)\s*\(([^()]+)\)", normalized)
    if match:
        outer, inner = (part.strip() for part in match.groups())
        abbreviation = r"[a-z][a-z0-9.\-]{1,15}"
        if re.fullmatch(abbreviation, outer) or re.fullmatch(abbreviation, inner):
            result.update((outer, inner))
    return result - {""}


def is_constituent_name(combined: str, names: list[str]) -> bool:
    parts = coordinated_parts(combined)
    variants = {part for name in names for part in identity_names(name)}
    return len(parts) > 1 and any(identity_names(part) & variants for part in parts)


# 构造包含用户 ID 和知识库 ID 的 Milvus 过滤条件。
# 使用 JSON 字符串编码处理标识中的引号等特殊字符。
def scope_filter(scope: Scope) -> str:
    return f"user_id == {json.dumps(scope.user_id, ensure_ascii=False)} and kb_id == {json.dumps(scope.kb_id, ensure_ascii=False)}"


# 在用户和知识库范围内查询活动页面。
# 向量检索、关键词检索和页面扫描都排除已合并的归档页。
def active_page_filter(scope: Scope) -> str:
    return f'({scope_filter(scope)}) and page_type != "{MERGED_PAGE_TYPE}"'


# 从归档页的专用关系中读取主页面 ID。
# 普通页面或缺少跳转关系的归档返回空值。
def merged_page_target(page: WikiPage) -> str | None:
    if page.page_type != MERGED_PAGE_TYPE:
        return None
    return next((relation.to_page_id for relation in page.relations if relation.relation_type == MERGE_RELATION), None)


# 同步读取本范围内指定页面 ID 对应的字段。
# 使用强一致性查询获取页面行。
def _query_pages(scope: Scope, page_ids: list[str], fields: list[str]) -> list[dict[str, Any]]:
    settings = get_settings()
    return get_client().query(
        collection_name=settings.wiki_collection,
        filter=f"({scope_filter(scope)}) and page_id in {json.dumps(page_ids, ensure_ascii=False)}",
        output_fields=fields, consistency_level="Strong", timeout=settings.timeout_seconds,
    )


# 在当前范围内按去重后的页面 ID 批量读取数据。
# 复核返回行的归属，再按页面 ID 组织模型对象。
async def batch_read_pages(scope: Scope, page_ids: list[str]) -> dict[str, WikiPage]:
    if not page_ids:
        return {}
    rows = await asyncio.to_thread(_query_pages, scope, list(dict.fromkeys(page_ids)), PAGE_FIELDS)
    return {
        row["page_id"]: WikiPage.model_validate(row)
        for row in rows if (row["user_id"], row["kb_id"]) == (scope.user_id, scope.kb_id)
    }


# 复用批量读取接口查询一个页面。
# 在当前范围查不到该页面时返回空值。
async def read_page(scope: Scope, page_id: str) -> WikiPage | None:
    return (await batch_read_pages(scope, [page_id])).get(page_id)


# 读取页面并在必要时沿合并关系找到最终主页面。
# 所有读取都沿用当前访问范围，遇到循环或缺失目标时返回空值。
# 在当前知识库中解析页面 ID，返回对应页面，找不到时返回 None。
async def resolve_page(scope: Scope, page_id: str) -> WikiPage | None:
    seen = set()
    while page_id not in seen:
        seen.add(page_id)
        page = await read_page(scope, page_id)
        if page is None or page.page_type != MERGED_PAGE_TYPE:
            return page
        target = merged_page_target(page)
        if target is None:
            return None
        page_id = target
    return None


# 以固定批次遍历当前范围内的页面记录。
# 逐行检查归属，并在遍历结束时关闭查询迭代器。
def _iterate_pages(scope: Scope, fields: list[str]):
    settings = get_settings()
    iterator = get_client().query_iterator(
        collection_name=settings.wiki_collection, filter=active_page_filter(scope),
        output_fields=fields, batch_size=256, consistency_level="Strong", timeout=settings.timeout_seconds,
    )
    try:
        while batch := iterator.next():
            for row in batch:
                if (row["user_id"], row["kb_id"]) == (scope.user_id, scope.kb_id):
                    yield row
    finally:
        iterator.close()


# 在线程中扫描指定范围的全部页面。
# 将读取到的记录解析为 Wiki 页面对象。
async def list_pages(scope: Scope) -> list[WikiPage]:
    return await asyncio.to_thread(
        lambda: [WikiPage.model_validate(row) for row in _iterate_pages(scope, PAGE_FIELDS)]
    )


class ClusteringPage(GraphPage):
    dense_vector: list[float] | None = None


async def list_clustering_pages(scope: Scope) -> list[ClusteringPage]:
    """同一次扫描读取页面和匹配当前模型的向量，跳过 mock 随机向量。"""
    settings = get_settings()

    def read():
        pages = []
        fields = [*GraphPage.model_fields, "embedding_model", "dense_vector"]
        for row in _iterate_pages(scope, fields):
            vector = row.get("dense_vector")
            if (settings.embedding_backend == "mock" or row.get("embedding_model") != settings.embedding_identity
                    or vector is None or len(vector) != settings.embedding_dim):
                row["dense_vector"] = None
            pages.append(ClusteringPage.model_validate(row))
        return pages

    return await asyncio.to_thread(read)


async def list_graph_pages(scope: Scope) -> list[GraphPage]:
    return await asyncio.to_thread(
        lambda: [GraphPage.model_validate(row) for row in _iterate_pages(scope, list(GraphPage.model_fields))]
    )


async def list_relation_nodes(scope: Scope) -> list[GraphPage]:
    """问答按需构建反向邻接表，只取名称和边，避免扫描正文、事实和向量。"""
    fields = ["user_id", "kb_id", "page_id", "page_type", "title", "aliases", "relations"]
    return await asyncio.to_thread(
        lambda: [GraphPage.model_validate(row) for row in _iterate_pages(scope, fields)]
    )


async def page_entity_names(scope: Scope) -> dict[str, str]:
    """只读当前范围的标题与别名，同名歧义保留为普通文本。"""
    def collect():
        owners = {}
        for row in _iterate_pages(scope, ["user_id", "kb_id", "page_id", "title", "aliases"]):
            for name in [row["title"], *(row.get("aliases") or [])]:
                if not is_constituent_name(row["title"], [name]):
                    for variant in identity_names(name):
                        owners.setdefault(variant, set()).add(row["page_id"])
        return {name: next(iter(ids)) for name, ids in owners.items() if len(ids) == 1}
    return await asyncio.to_thread(collect)


def iter_reference_pages(scope: Scope):
    return _iterate_pages(scope, ["user_id", "kb_id", "page_id", "title", "aliases", "content"])


# 根据当前页面和词条索引查找关联，返回关系与关联页标题的配对列表。
async def list_page_connections(scope: Scope, page: WikiPage, terms: dict | None = None) -> list[tuple[Relation, str]]:
    """返回当前页的有效出边和入边，以及对应页面的标题。"""
    if (page.user_id, page.kb_id) != (scope.user_id, scope.kb_id):
        raise PermissionError("页面超出当前关系查询范围")

    def read_connections() -> list[tuple[Relation, str]]:
        titles = {}
        edges = list(page.relations)
        # 历史边可能以反向类型存放在任一端；统一语义方向后合并证据。
        fields = ["page_id", "title", "relations", "user_id", "kb_id"]
        if terms is not None:
            fields.extend(["aliases", "summary"])
        for row in _iterate_pages(scope, fields):
            if terms is not None:
                terms[row["page_id"]] = dict(title=row["title"], summary=row.get("summary"), aliases=row.get("aliases") or [])
            other_id = row["page_id"]
            if other_id == page.page_id:
                continue
            titles[other_id] = row["title"]
            for edge in row["relations"] or []:
                if {edge.get("from_page_id"), edge.get("to_page_id")} == {other_id, page.page_id}:
                    edges.append(Relation.model_validate(edge))
        connections = []
        for edge in merge_relations([], edges):
            if page.page_id not in (edge.from_page_id, edge.to_page_id):
                continue
            other_id = edge.to_page_id if edge.from_page_id == page.page_id else edge.from_page_id
            if other_id in titles:
                connections.append((edge, titles[other_id]))
        return connections

    return await asyncio.to_thread(read_connections)


# 标准化输入名称后查找匹配的标题、规范名称或别名。
# 先收集匹配的页面 ID，再批量读取完整页面。
# 在指定知识库查找名称匹配的页面，返回去重后的页面列表。
async def find_page_by_name(scope: Scope, name: str) -> list[WikiPage]:
    """返回所有同名页面。开发阶段分批扫描本范围内的名称字段，兼容旧别名写法。"""
    normalized = normalize_name(name)
    if not normalized:
        return []

    # 遍历当前范围内的页面标识和名称相关字段。
    # 收集任一标准化名称与目标一致的页面 ID。
    def matching_ids() -> list[str]:
        fields = ["page_id", "user_id", "kb_id", "title", "normalized_name", "aliases"]
        return [
            row["page_id"] for row in _iterate_pages(scope, fields)
            if not is_constituent_name(row["title"], [name])
            and any(normalized in identity_names(value)
                    for value in [row["title"], row["normalized_name"], *row["aliases"]])
        ]

    rows = await batch_read_pages(scope, await asyncio.to_thread(matching_ids))
    return list(rows.values())


# 在当前范围内查询同名页面。
# 只在恰好有一项匹配时返回页面。
async def find_page(scope: Scope, name: str) -> WikiPage | None:
    matches = await find_page_by_name(scope, name)
    return matches[0] if len(matches) == 1 else None


# 将标题、别名、摘要和正文拼成综合检索文本。
# 各部分用换行符连接，供综合向量和 BM25 使用。
def build_search_text(page: WikiPage) -> str:
    return "\n".join([page.title, *page.aliases, page.summary, page.content])


# 取出页面摘要作为摘要 BM25 的输入。
def build_summary_text(page: WikiPage) -> str:
    return page.summary


# 检查写入范围、页面版本和向量模型标识后准备保存。
# 复用未变化的向量，重新计算变化的向量，再插入或更新页面。
async def upsert_page(scope: Scope, page: WikiPage) -> None:
    if page.page_type == MERGED_PAGE_TYPE:
        raise ValueError("此页面类型仅供合并操作使用")
    async with page_write_lock:
        settings = get_settings()
        client = await asyncio.to_thread(get_client)
        previous = (await _page_rows_for_write(scope, [page.page_id])).get(page.page_id)
        if previous and previous["page_type"] == MERGED_PAGE_TYPE:
            raise ValueError("页面已合并，请重新编译到主页面")
        data = await _page_row_for_write(scope, page, previous)
        write = client.upsert if previous else client.insert
        await asyncio.to_thread(write, collection_name=settings.wiki_collection, data=[data],
                                timeout=settings.timeout_seconds)


# 批量读取待写页面的版本和检索向量。
# 按页面 ID 返回已有记录，供校验和向量复用。
async def _page_rows_for_write(scope: Scope, page_ids: list[str]) -> dict[str, dict[str, Any]]:
    rows = await asyncio.to_thread(
        _query_pages, scope, page_ids, [*PAGE_FIELDS, "search_text", "title_vector", "dense_vector"]
    )
    return {row["page_id"]: row for row in rows}


# 检查访问范围、页面版本和向量模型是否符合写入要求。
# 准备页面数据及对应的稠密向量，供写入 Milvus。
def _prepare_page_row(
    scope: Scope, page: WikiPage, previous: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    if (page.user_id, page.kb_id) != (scope.user_id, scope.kb_id):
        raise PermissionError("页面超出写入范围")
    settings = get_settings()
    search_text = build_search_text(page)
    if not previous and page.version != 1:
        raise LookupError("当前访问范围内没有待更新页面")
    if previous and previous["embedding_model"] != settings.embedding_identity:
        raise ValueError("Embedding 模型已变更，必须迁移 Wiki 向量")
    if previous and page.version != previous["version"] + 1:
        raise ValueError("页面版本已变化，请重新编译")
    values = {"title_vector": ("title", page.title), "dense_vector": ("search_text", search_text)}
    vectors = {}
    changed = {}
    for vector_field, (text_field, value) in values.items():
        if previous and previous.get(text_field) == value and previous.get(vector_field):
            vectors[vector_field] = previous[vector_field]
        else:
            changed[vector_field] = value
    data = page.model_dump(mode="json")
    data.update(
        vectors, search_text=search_text, summary_text=build_summary_text(page), normalized_name=normalize_name(page.title),
        embedding_model=settings.embedding_identity, content_hash=hash_text(page.content),
        updated_at=datetime.now(UTC).isoformat(),
    )
    # TODO：跨进程并发发布需要正式的串行化或存储版本控制方案。
    # BM25 输出字段由 Milvus 根据输入文本生成，写入请求省略它们。

    return data, changed


async def _prepare_page_rows(
    scope: Scope, pages: list[WikiPage], previous: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    # 全部页面先校验版本及向量模型，再统一生成发生变化的向量。
    prepared = [_prepare_page_row(scope, page, previous.get(page.page_id)) for page in pages]
    pending = [(row, field, text) for row, changed in prepared for field, text in changed.items()]
    vectors = await batch_embed([text for _, _, text in pending])
    for (row, field, _), vector in zip(pending, vectors, strict=True):
        row[field] = vector
    return [row for row, _ in prepared]


async def _page_row_for_write(scope: Scope, page: WikiPage, previous: dict[str, Any] | None) -> dict[str, Any]:
    rows = await _prepare_page_rows(scope, [page], {page.page_id: previous} if previous is not None else {})
    return rows[0]


# 在调用方持有页面写锁时更新一组已有页面。
# 先准备好全部页面，再将它们一起提交给 Milvus。
async def upsert_existing_pages(scope: Scope, pages: list[WikiPage]) -> None:
    """调用方持有写锁。全部校验和向量准备成功后再发出批量写入。"""
    settings = get_settings()
    client = await asyncio.to_thread(get_client)
    previous = await _page_rows_for_write(scope, [page.page_id for page in pages])
    if any(page.page_id not in previous for page in pages):
        raise LookupError("待合并页面已不存在")
    rows = await _prepare_page_rows(scope, pages, previous)
    await asyncio.to_thread(client.upsert, collection_name=settings.wiki_collection, data=rows,
                            timeout=settings.timeout_seconds)


# 将一组页面写入指定知识库，已有页面按主键更新，完成后无返回值。
async def upsert_pages(scope: Scope, pages: list[WikiPage]) -> None:
    """一次准备和提交本轮所有新页、更新页，确保跨页关系迁移也经过版本检查。"""
    if not pages:
        return
    async with page_write_lock:
        settings = get_settings()
        client = await asyncio.to_thread(get_client)
        previous = await _page_rows_for_write(scope, [page.page_id for page in pages])
        if any(page.page_type == MERGED_PAGE_TYPE or previous.get(page.page_id, {}).get("page_type") == MERGED_PAGE_TYPE
               for page in pages):
            raise ValueError("页面已合并，请重新编译到主页面")
        external_ids = {pid for page in pages for edge in page.relations
                        for pid in (edge.from_page_id, edge.to_page_id)} - {page.page_id for page in pages}
        if external_ids:
            targets = await batch_read_pages(scope, list(external_ids))
            if external_ids != set(targets) or any(page.page_type == MERGED_PAGE_TYPE for page in targets.values()):
                raise ValueError("关系页面已删除或合并，请重新编译")
        rows = await _prepare_page_rows(scope, pages, previous)
        await asyncio.to_thread(client.upsert, collection_name=settings.wiki_collection, data=rows,
                                timeout=settings.timeout_seconds)


# 在指定用户和知识库范围内删除指定页面。
# 在线程中执行带范围过滤的 Milvus 删除请求。
async def delete_page(scope: Scope, page_id: str) -> None:
    settings = get_settings()
    client = await asyncio.to_thread(get_client)
    await asyncio.to_thread(
        client.delete, collection_name=settings.wiki_collection, timeout=settings.timeout_seconds,
        filter=f"({scope_filter(scope)}) and page_id == {json.dumps(page_id, ensure_ascii=False)}",
    )


# 读取当前范围内的全部页面并检查来源。
# 返回引用了指定文档的页面。
async def find_pages_by_doc(scope: Scope, doc_id: str, *, include_relations: bool = True) -> list[WikiPage]:
    # 旧页面的证据也可能只出现在事实或关系中，删除原文前一并检查。
    return [page for page in await list_pages(scope)
            if any(ref.kb_id == scope.kb_id and ref.doc_id == doc_id
                   for refs in (page.sources, *(fact.sources for fact in page.facts),
                                *(relation.sources for relation in page.relations if include_relations)) for ref in refs)]


# 加载指定页面并替换其关系列表。
# 递增页面版本后复用正常写入流程。
async def update_relations(scope: Scope, page_id: str, relations: list[Relation]) -> None:
    page = await read_page(scope, page_id)
    if page is None:
        raise LookupError("当前范围不存在该页面")
    await upsert_page(scope, page.model_copy(update={"relations": relations, "version": page.version + 1}))


# 读取指定页面的 title_vector，供编译时做 KO 标题与 Wiki 标题的语义相似度过滤。
async def read_title_vectors(scope: Scope, page_ids: list[str]) -> dict[str, list[float]]:
    if not page_ids:
        return {}
    rows = await asyncio.to_thread(
        _query_pages, scope, list(dict.fromkeys(page_ids)), ["page_id", "title_vector"]
    )
    return {row["page_id"]: row["title_vector"] for row in rows}
