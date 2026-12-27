"""把 Wiki 页面、页面关系和正文提及整理成可展示的知识图谱，并为页面划分主题。

聚类时结合页面关系和内容相似度，使用 Leiden 算法分组，再为各组生成主题名称。
"""

import asyncio
import json
import re
from collections import defaultdict
from contextlib import nullcontext
from datetime import UTC, datetime
from math import log1p
from time import perf_counter, time
from weakref import WeakValueDictionary

import httpx
import igraph
from pydantic import BaseModel, Field, ValidationError

from app.clients.llm_client import call_llm
from app.config import get_settings
from app.graph.clustering import MAX_BONUS, MIN_COSINE, TOP_K, neighbor_agreement, semantic_weights, silhouette, topic_groups, unit_vectors
from app.models import GraphPage, Relation, Scope
from app.graph.relations import RELATION_TYPES, SYMMETRIC_TYPES, merge_relations, relation_key
from app.storage.state_store import _scope_dir, _write_json
from app.storage.wiki_store import (
    MERGED_PAGE_TYPE, MERGE_RELATION, identity_names, is_constituent_name,
    list_clustering_pages as list_graph_pages, normalize_name, page_write_lock,
)
from app.utils.hashing import hash_text
from app.utils.logger import log_activity, log_event
from app.utils.performance import performance_run
from app.utils.prompt_loader import load_prompt
from app.wiki_config import get_wiki_config
from app.page_browser.types import classify_page_subtypes, infer_page_subtype


class GraphNode(BaseModel):
    page_id: str
    title: str
    aliases: list[str]
    summary: str
    page_type: str
    subtype: str = ""
    topic_id: str
    degree: int
    document_count: int


class GraphEdge(Relation):
    edge_id: str
    label: str
    symmetric: bool
    kind: str = "relation"


class GraphTopic(BaseModel):
    topic_id: str
    title: str
    count: int
    representatives: list[str]
    shared_term: str = ""
    community_heads: list[str] = Field(default_factory=list)


class GraphSnapshot(BaseModel):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    topics: list[GraphTopic]
    generated_at: datetime
    clustering_seconds: float
    modularity: float | None = None
    neighbor_agreement: float | None = None
    silhouette_score: float | None = None
    silhouette_samples: int = 0
    semantic_pair_count: int = 0


class CachedGraph(BaseModel):
    fingerprint: str
    snapshot: GraphSnapshot


class CachedTopicName(BaseModel):
    title: str = ""
    retry_after: float = 0


class TopicNameCache(BaseModel):
    entries: dict[str, CachedTopicName] = Field(default_factory=dict)


_topic_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


def _mention_edges(scope: Scope, pages: dict[str, GraphPage],
                   established_pairs: set[tuple[str, str]]) -> list[GraphEdge]:
    """读取已有事实和摘要的明确名称提及，补充可追溯的跨页线索。"""
    owners = defaultdict(set)
    for page in pages.values():
        for name in (page.title, *page.aliases):
            if is_constituent_name(page.title, [name]):
                continue
            for variant in identity_names(name):
                if len(variant) >= (3 if variant.isascii() else 2):
                    owners[variant].add(page.page_id)
    names = {name: next(iter(ids)) for name, ids in owners.items() if len(ids) == 1}
    if not names:
        return []

    alternatives = []
    for name in sorted(names, key=lambda value: (-len(value), value)):
        start = r"(?<![a-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
        end = r"(?![a-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
        alternatives.append(start + re.escape(name) + end)
    pattern = re.compile("|".join(alternatives))

    def mentioned(text: str) -> set[str]:
        targets = set()
        for match in pattern.finditer(normalize_name(text)):
            name = match[0]
            targets.add(names[name])
            # 产品全名如 OpenAI o1 同时明确包含已入库的机构名称。
            prefix = re.split(r"[\s\-_/]", name, maxsplit=1)[0]
            if prefix != name and prefix.isascii() and prefix in names:
                targets.add(names[prefix])
        return targets

    result = []
    for page in pages.values():
        facts_by_target = defaultdict(list)
        for fact in page.facts:
            refs = [ref for ref in fact.sources if ref.kb_id == scope.kb_id]
            if refs:
                for target in mentioned(fact.statement) - {page.page_id}:
                    facts_by_target[target].append((fact.statement, refs))
        summary_by_target = {}
        for sentence in re.split(r"(?<=[。！？!?])|\n", page.summary):
            for target in mentioned(sentence) - {page.page_id}:
                summary_by_target.setdefault(target, sentence.strip())

        for target in sorted(facts_by_target.keys() | summary_by_target.keys()):
            pair = tuple(sorted((page.page_id, target)))
            if pair in established_pairs:
                continue
            matches = facts_by_target[target]
            if matches:
                reason = matches[0][0]
                refs = list(dict.fromkeys(ref for _, sources in matches for ref in sources))
                label = "事实提及"
            else:
                reason = summary_by_target[target]
                refs = []
                label = "摘要提及"
            result.append(GraphEdge(
                from_page_id=page.page_id, to_page_id=target, relation_type="wiki_mention",
                reason=reason, sources=refs, weight=len({ref.doc_id for ref in refs}),
                edge_id=hash_text(repr((page.page_id, target, "wiki_mention"))),
                label=label, symmetric=False, kind="mention",
            ))
    return result


# 将指定知识库的页面组织成节点和连边，返回包含主题信息的图谱快照。
def build_graph(scope: Scope, pages: list[GraphPage]) -> GraphSnapshot:
    """将有向 Wiki 关系投影成无向加权图，保留展示所需的原方向和证据。"""
    started = perf_counter()
    active = {page.page_id: page for page in pages
              if (page.user_id, page.kb_id) == (scope.user_id, scope.kb_id)
              and page.page_type != MERGED_PAGE_TYPE}
    ids = sorted(active)
    raw_edges = []
    for page in active.values():
        for edge in page.relations:
            endpoints = {edge.from_page_id, edge.to_page_id}
            refs = [ref for ref in edge.sources if ref.kb_id == scope.kb_id]
            if (len(endpoints) == 2 and endpoints <= active.keys() and page.page_id in endpoints
                    and edge.relation_type != MERGE_RELATION and refs):
                raw_edges.append(edge.model_copy(update={"sources": refs}))

    relations = sorted(merge_relations([], raw_edges), key=relation_key)
    pair_documents = defaultdict(set)
    neighbors = defaultdict(set)
    edges = []
    for edge in relations:
        pair = tuple(sorted((edge.from_page_id, edge.to_page_id)))
        pair_documents[pair].update(ref.doc_id for ref in edge.sources)
        neighbors[edge.from_page_id].add(edge.to_page_id)
        neighbors[edge.to_page_id].add(edge.from_page_id)
        edges.append(GraphEdge(
            **edge.model_dump(),
            edge_id=hash_text(repr(relation_key(edge))),
            label=RELATION_TYPES.get(edge.relation_type, (edge.relation_type, ""))[0],
            symmetric=edge.relation_type in SYMMETRIC_TYPES,
        ))

    pair_weights = {pair: log1p(len(documents)) for pair, documents in pair_documents.items()}
    for edge in _mention_edges(scope, active, set(pair_documents)):
        pair = tuple(sorted((edge.from_page_id, edge.to_page_id)))
        # 引用线索对主题发现贡献较小，已编译关系仍拥有更高权重。
        pair_weights.setdefault(pair, .2)
        neighbors[edge.from_page_id].add(edge.to_page_id)
        neighbors[edge.to_page_id].add(edge.from_page_id)
        edges.append(edge)

    # 多种关系或同一文档的多个 Chunk 不应重复放大对象间的聚类权重。
    vector_ids, vectors = unit_vectors(active)
    semantic = semantic_weights(vector_ids, vectors)
    for pair, bonus in semantic.items():
        pair_weights[pair] = pair_weights.get(pair, 0.) + bonus
    connected = sorted({pid for pair in pair_weights for pid in pair})
    modularity = None
    memberships = []
    if connected:
        indices = {page_id: index for index, page_id in enumerate(connected)}
        graph = igraph.Graph(
            n=len(connected),
            edges=[(indices[left], indices[right]) for left, right in pair_weights],
            directed=False,
        )
        graph.es["weight"] = list(pair_weights.values())
        partition = graph.community_leiden(objective_function="modularity", weights="weight", n_iterations=2)
        memberships = [[connected[index] for index in group] for group in partition]

    def rank(group):
        members = set(group)
        return sorted(group, key=lambda pid: (
            -len(neighbors[pid] & members), -len(neighbors[pid]), active[pid].title.casefold(), pid,
        ))

    topics = []
    topic_by_node = {}
    for term, groups in topic_groups(memberships, active):
        ranked = [rank(group) for group in sorted(groups, key=lambda g: (-len(g), min(g)))]
        heads = [group[0] for group in ranked]
        # 每个局部社群先取一位代表，再轮流补足，避免中心公司主导命名。
        representatives = [group[i] for i in range(3) for group in ranked if i < len(group)][:6 if term else 3]
        members = [pid for group in ranked for pid in group]
        topic_id = hash_text("topic:" + heads[0])[:16]
        topics.append(GraphTopic(
            topic_id=topic_id, title=term or " · ".join(active[pid].title for pid in representatives),
            count=len(members), representatives=representatives, shared_term=term, community_heads=heads,
        ))
        topic_by_node.update(dict.fromkeys(members, topic_id))
    topics.sort(key=lambda topic: (-topic.count, topic.topic_id))
    if connected:
        labels = {topic.topic_id: i for i, topic in enumerate(topics)}
        modularity = graph.modularity([labels[topic_by_node[pid]] for pid in connected], weights="weight")
    isolated = [page_id for page_id in ids if page_id not in topic_by_node]
    if isolated:
        topics.append(GraphTopic(topic_id="isolated", title="未建立关系", count=len(isolated), representatives=[]))
        topic_by_node.update(dict.fromkeys(isolated, "isolated"))

    nodes = [GraphNode(
        page_id=pid, title=active[pid].title, aliases=active[pid].aliases,
        summary=active[pid].summary, page_type=active[pid].page_type, subtype=infer_page_subtype(active[pid]), topic_id=topic_by_node[pid],
        degree=len(neighbors[pid]),
        document_count=len({ref.doc_id for ref in active[pid].sources if ref.kb_id == scope.kb_id}),
    ) for pid in ids]
    score, samples = silhouette(vector_ids, vectors, topic_by_node)
    return GraphSnapshot(neighbor_agreement=neighbor_agreement(vector_ids, vectors, topic_by_node),
                         modularity=modularity, silhouette_score=score, silhouette_samples=samples,
                         semantic_pair_count=len(semantic), nodes=nodes, edges=edges, topics=topics, generated_at=datetime.now(UTC),
                         clustering_seconds=round(perf_counter() - started, 4))


def _cached_graph(scope: Scope, pages: list[GraphPage]) -> GraphSnapshot:
    # 每次读取当前活动页面，编译、合并或删除后的变化会自动让缓存失效。
    fingerprint = hash_text(f"hybrid-v2:{TOP_K}:{MIN_COSINE}:{MAX_BONUS}\n" + "\n".join(
        page.model_dump_json() for page in sorted(pages, key=lambda page: page.page_id)
    ))
    path = _scope_dir(scope) / "graph" / "snapshot.json"
    try:
        cached = CachedGraph.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError):
        cached = None
    if cached and cached.fingerprint == fingerprint:
        snapshot = cached.snapshot
        if "neighbor_agreement" in snapshot.model_fields_set:
            return snapshot
        # 旧快照只补指标，保留原分组和命名缓存，避免重跑 Leiden 改变主题。
        topics = {node.page_id: node.topic_id for node in snapshot.nodes}
        ids, vectors = unit_vectors({page.page_id: page for page in pages if page.page_id in topics})
        snapshot.neighbor_agreement = neighbor_agreement(ids, vectors, topics)
    else:
        snapshot = build_graph(scope, pages)
    try:
        _write_json(path, CachedGraph(fingerprint=fingerprint, snapshot=snapshot).model_dump_json())
    except OSError as exc:
        log_event("graph.cache_write_failed", error_type=type(exc).__name__)
    return snapshot


def _topic_name_input(members: list[GraphNode], topic: GraphTopic) -> dict:
    priority = {pid: index for index, pid in enumerate(topic.representatives)}
    ranked = sorted(members, key=lambda node: (
        priority.get(node.page_id, len(priority)), -node.degree, node.title.casefold(), node.page_id,
    ))
    return {
        "topic_id": topic.topic_id,
        "count": topic.count,
        "shared_term": topic.shared_term,
        "other_titles": [node.title[:40] for node in ranked[len(priority):len(priority) + 60]],
        "members": [
            {"page_id": node.page_id, "title": node.title[:80], "type": node.page_type[:24],
             "summary": node.summary[:100]}
            for node in ranked[:len(priority)]
        ],
    }


# 归并常见的同义一级领域表达，避免模型因措辞差异重新拆出细分类。
_THEME_ALIASES = {
    normalize_name(alias): canonical
    for canonical, aliases in {
        "AI技术与应用": ("AI落地与服务", "AI落地与企业服务", "AI应用与服务", "大模型与AI应用",
                          "大模型技术与应用", "人工智能技术与应用", "企业AI应用"),
        "汽车与自动驾驶": ("汽车产业", "智能汽车产业", "汽车零部件与自动驾驶", "智能驾驶"),
        "游戏与AI": ("中国游戏产业与AI应用", "游戏产业与AI应用", "游戏产业与AI"),
        "量子计算": ("量子计算技术与应用", "量子计算技术与产业生态", "量子计算产业"),
    }.items()
    for alias in aliases
}


def _valid_topic_name(value: object) -> str:
    if not isinstance(value, str):
        return ""
    title = value.strip()
    title = _THEME_ALIASES.get(normalize_name(title), title)
    # 分类应能在侧栏一行或两行显示，并避免代表性实体的简单拼接。
    if not 2 <= len(title) <= 16 or re.search(r"[\n\r·、，,；;：:|<>]", title):
        return ""
    return title


async def _name_topics(scope: Scope, snapshot: GraphSnapshot) -> GraphSnapshot:
    topics = [topic for topic in snapshot.topics if topic.topic_id != "isolated"]
    if not topics:
        return snapshot

    settings = get_settings()
    model = settings.extract_llm_model or settings.llm_model
    if not model or not settings.llm_base_url:
        return snapshot

    prompt = load_prompt("graph_topic_names.md")
    path = _scope_dir(scope) / "graph" / "topic_names.json"
    try:
        cache = TopicNameCache.model_validate_json(await asyncio.to_thread(path.read_bytes))
    except (OSError, ValidationError):
        cache = TopicNameCache()

    members_by_topic = defaultdict(list)
    for node in snapshot.nodes:
        members_by_topic[node.topic_id].append(node)

    names = {}
    pending = []
    for topic in topics:
        members = members_by_topic[topic.topic_id]
        evidence = _topic_name_input(members, topic)
        member_ids = sorted(node.page_id for node in members)
        fingerprint = hash_text(prompt + "\0" + model + "\0" + json.dumps(
            {"evidence": evidence, "member_ids": member_ids}, ensure_ascii=False, sort_keys=True,
        ))
        entry = cache.entries.get(fingerprint)
        if entry and _valid_topic_name(entry.title):
            names[topic.topic_id] = _valid_topic_name(entry.title)
        elif not entry or entry.retry_after <= time():
            pending.append((fingerprint, evidence))

    # 按实际 UTF-8 输入大小分批，普通知识库可在一次请求中命名全部社群。
    batches = []
    batch = []
    batch_bytes = 0
    for item in pending:
        item_bytes = len(json.dumps(item[1], ensure_ascii=False).encode("utf-8")) + 2
        if batch and (len(batch) >= 64 or batch_bytes + item_bytes > 75_000):
            batches.append(batch)
            batch, batch_bytes = [], 0
        batch.append(item)
        batch_bytes += item_bytes
    if batch:
        batches.append(batch)

    # 仅在需要模型分类时记录任务，缓存命中不重复生成性能记录。
    with (performance_run(scope, "topic_merge") if batches else nullcontext()) as run, \
            log_activity("知识主题命名"):
        if run is not None:
            run.update(wiki_count=len(snapshot.nodes), topic_count=len(topics),
                       classified_wiki_count=sum(evidence["count"] for _, evidence in pending),
                       classified_topic_count=len(pending), model=model)
        for batch in batches:
            try:
                result = await asyncio.wait_for(call_llm(
                    prompt, json.dumps({"topics": [evidence for _, evidence in batch]}, ensure_ascii=False),
                    model=model, max_output_tokens=3200,
                    enable_thinking=get_wiki_config().ingest_llm_enable_thinking,
                ), timeout=35)
                labels = result.get("names", {})
                if not isinstance(labels, dict):
                    labels = {}
            except (TimeoutError, ValueError, httpx.HTTPError, NotImplementedError) as exc:
                log_event("graph.topic_naming_failed", error_type=type(exc).__name__)
                labels = {}
            for fingerprint, evidence in batch:
                topic_id = evidence["topic_id"]
                title = _valid_topic_name(labels.get(topic_id))
                if title:
                    names[topic_id] = title
                cache.entries[fingerprint] = CachedTopicName(title=title, retry_after=0 if title else time() + 60)

            try:
                await asyncio.to_thread(_write_json, path, cache.model_dump_json())
            except OSError as exc:
                log_event("graph.topic_name_cache_write_failed", error_type=type(exc).__name__)
        if run is not None:
            resolved = sum(evidence["topic_id"] in names for _, evidence in pending)
            run["status"] = "completed" if resolved == len(pending) else ("partial" if resolved else "failed")

    # 同名也保留独立社群，模型没有权限修改成员或 ID。
    named = [topic.model_copy(update={"title": names.get(topic.topic_id, topic.title)})
             for topic in snapshot.topics]
    return snapshot.model_copy(update={"topics": named})


async def local_graph(scope: Scope) -> GraphSnapshot:
    """仅读取有证据的图数据及本地聚类，不触发命名或分类请求。"""
    async with page_write_lock:
        pages = await list_graph_pages(scope)
    return await asyncio.to_thread(_cached_graph, scope, pages)


# 按知识库读取图谱，返回浏览界面所需的图谱快照。
# 在当前知识库内生成快照，再并行完成主题命名和页面子类型识别。
async def get_graph(scope: Scope) -> GraphSnapshot:
    # 同一知识库的主页和图谱可能同时请求，避免重复聚类或重复调用命名模型。
    key = scope.model_dump_json()
    lock = _topic_locks.setdefault(key, asyncio.Lock())
    async with lock:
        snapshot = await local_graph(scope)
        settings = get_settings()
        model = settings.extract_llm_model or settings.llm_model
        named, subtypes = await asyncio.gather(
            _name_topics(scope, snapshot),
            classify_page_subtypes(scope, snapshot.nodes, model=model,
                                   enabled=bool(model and settings.llm_base_url), call_model=call_llm),
        )
        return named.model_copy(update={"nodes": [
            node.model_copy(update={"subtype": subtypes[node.page_id]}) for node in named.nodes
        ]})
