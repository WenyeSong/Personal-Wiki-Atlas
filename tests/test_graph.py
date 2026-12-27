"""验证知识图谱的关系方向、证据范围、主题分组、命名和缓存刷新。"""

import asyncio
import json

import httpx

from app import main
from app.graph import snapshot as graph
from app.config import Settings
from app.models import Fact, GraphPage, Relation, Scope, SourceRef


def make_pages(scope: Scope) -> list[GraphPage]:
    def page(pid, title, relations=None, **kwargs):
        return GraphPage(
            **scope.model_dump(), page_id=pid, title=title, page_type="concept",
            relations=relations or [], **kwargs,
        )

    def edge(start, end, doc="source", relation_type="developed"):
        return Relation(
            from_page_id=start, to_page_id=end, relation_type=relation_type, reason="有原文依据",
            sources=[SourceRef(kb_id=scope.kb_id, doc_id=doc, chunk_id="1")],
        )

    return [
        page("a", "Anthropic", [edge("a", "b"), edge("a", "c")]),
        page("b", "Claude", [edge("b", "a", relation_type="developed_by"), edge("b", "c")]),
        page("c", "大语言模型"),
        page("d", "汽车", [edge("d", "e"), edge("d", "f")]),
        page("e", "电池", [edge("e", "f")]),
        page("f", "智能驾驶"),
        page("g", "孤立页面", [edge("g", "missing")]),
        page("foreign", "其他用户").model_copy(update={"user_id": "outside"}),
        page("archived", "已合并").model_copy(update={"page_type": "__wiki_merged__"}),
    ]


def test_leiden_communities_use_scoped_evidence_and_preserve_direction():
    scope = Scope(user_id="user", kb_id="kb")
    result = graph.build_graph(scope, make_pages(scope))
    nodes = {node.page_id: node for node in result.nodes}
    assert set(nodes) == set("abcdefg")
    assert nodes["a"].topic_id == nodes["b"].topic_id == nodes["c"].topic_id
    assert nodes["d"].topic_id == nodes["e"].topic_id == nodes["f"].topic_id
    assert nodes["a"].topic_id != nodes["d"].topic_id
    assert nodes["g"].topic_id == "isolated"
    assert len(result.edges) == 6
    relation, = [edge for edge in result.edges if {edge.from_page_id, edge.to_page_id} == {"a", "b"}]
    assert relation.from_page_id == "a" and relation.to_page_id == "b"
    assert relation.weight == 1 and len(relation.sources) == 1
    assert all(topic.count == len([node for node in nodes.values() if node.topic_id == topic.topic_id])
               for topic in result.topics)
    assert graph.build_graph(scope, []).nodes == []


def test_graph_route_cache_refresh_and_asset(monkeypatch):
    scope = Scope(user_id="user", kb_id="kb")
    pages = make_pages(scope)

    async def authorized(requested):
        assert requested == scope

    async def read_pages(requested):
        assert requested == scope
        return pages

    calls = []
    subtype_calls = []

    async def name_topics(prompt, payload, **kwargs):
        data = json.loads(payload)
        if "pages" in data:
            subtype_calls.append(data["pages"])
            return {"subtypes": {page["id"]: "技术" for page in data["pages"]}}
        topics = data["topics"]
        calls.append(topics)
        return {"names": {
            topic["topic_id"]: ("大语言模型" if any(node["title"] == "Claude" for node in topic["members"])
                                else "智能汽车产业")
            for topic in topics
        }}

    monkeypatch.setattr(main, "get_kb_config", authorized)
    monkeypatch.setattr(graph, "list_graph_pages", read_pages)
    monkeypatch.setattr(graph, "get_settings", lambda: Settings(
        llm_base_url="https://model.invalid", llm_model="test",
        extract_llm_model="",
    ))
    monkeypatch.setattr(graph, "call_llm", name_topics)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            params = {"userId": scope.user_id, "kbId": scope.kb_id}
            html = await client.get("/wiki/graph", params=params)
            assert html.status_code == 200 and 'id="graph-canvas"' in html.text
            assert '<option value="basic" selected>初步关系</option>' in html.text
            assert '<option value="detailed">详细关系</option>' in html.text
            focused = await client.get("/wiki/graph", params={**params, "pageId": "a"})
            assert focused.status_code == 200
            assert '<option value="basic">初步关系</option>' in focused.text
            assert '<option value="detailed" selected>详细关系</option>' in focused.text
            assert "悬停连线显示关系" in html.text
            assert 'id="graph-depth"' not in html.text
            prefix = "/wiki/graph/assets/graph.js?v="
            version = html.text.split(prefix, 1)[1].split('"', 1)[0]
            assert version.isdigit()
            asset = await client.get(prefix + version)
            assert asset.headers["cache-control"] == "no-cache"
            assert "neighbor_agreement" in asset.text and "silhouette_score" not in asset.text
            assert asset.status_code == 200 and "javascript" in asset.headers["content-type"]
            assert (await client.get("/wiki/graph/data")).status_code == 400
            first = await client.get("/wiki/graph/data", params=params)
            assert first.status_code == 200 and first.headers["cache-control"] == "no-store"
            assert len(first.json()["nodes"]) == 7
            assert {topic["title"] for topic in first.json()["topics"]} == {"大语言模型", "汽车与自动驾驶", "未建立关系"}
            assert len(calls) == 1
            assert len(calls[0]) == 2
            assert len(subtype_calls) == 1
            assert all(node["subtype"] == "技术" for node in first.json()["nodes"])
            second = await client.get("/wiki/graph/data", params=params)
            assert second.json() == first.json()
            assert len(subtype_calls) == 1
            pages.pop(6)
            third = await client.get("/wiki/graph/data", params=params)
            assert len(third.json()["nodes"]) == 6
            assert "isolated" not in {topic["topic_id"] for topic in third.json()["topics"]}
            assert len(calls) == 1

            pages[0] = pages[0].model_copy(update={"summary": "新研究方向"})
            fourth = await client.get("/wiki/graph/data", params=params)
            assert fourth.status_code == 200
            assert len(calls) == 2 and len(calls[-1]) == 1

    asyncio.run(check())


def test_graph_adds_fact_and_summary_mentions_without_inventing_relations():
    scope = Scope(user_id="user", kb_id="kb")
    ref = SourceRef(kb_id=scope.kb_id, doc_id="report", chunk_id="1")

    def page(pid, title, **kwargs):
        return GraphPage(**scope.model_dump(), page_id=pid, title=title, page_type="concept", **kwargs)

    anthropic = page("a", "Anthropic", facts=[
        Fact(statement="Anthropic 与 OpenAI 都参与了前线部署工程师培训的讨论。", sources=[ref]),
    ])
    openai = page("o", "OpenAI")
    deepseek = page("d", "DeepSeek", facts=[
        Fact(statement="DeepSeek-R1 与 OpenAI o1 对比。", sources=[ref]),
    ])
    model = page("m", "OpenAI o1")
    gpt = page("g", "GPT-4o", summary="OpenAI 的多模态模型。")
    foreign = page("f", "Anthropic").model_copy(update={"user_id": "outside"})
    snapshot = graph.build_graph(scope, [anthropic, openai, deepseek, model, gpt, foreign])
    pairs = {(edge.from_page_id, edge.to_page_id): edge for edge in snapshot.edges}
    assert pairs["a", "o"].label == "事实提及" and pairs["a", "o"].sources == [ref]
    assert pairs["d", "o"].kind == "mention"
    assert pairs["d", "m"].kind == "mention"
    assert pairs["g", "o"].label == "摘要提及" and not pairs["g", "o"].sources
    assert all(edge.kind == "mention" for edge in snapshot.edges)
    assert not any(edge.from_page_id == "f" or edge.to_page_id == "f" for edge in snapshot.edges)


def test_topic_names_fallback_and_retry(monkeypatch):
    scope = Scope(user_id="user", kb_id="kb")
    snapshot = graph.build_graph(scope, make_pages(scope))
    calls = []
    now = [1000.0]

    async def naming(prompt, payload, **kwargs):
        calls.append(json.loads(payload)["topics"])
        if len(calls) == 1:
            first, second = calls[0]
            return {"names": {first["topic_id"]: "人工智能产业", second["topic_id"]: "标题·拼接"}}
        return {"names": {topic["topic_id"]: "智能汽车产业" for topic in calls[-1]}}

    monkeypatch.setattr(graph, "get_settings", lambda: Settings(
        llm_base_url="https://model.invalid", llm_model="test", extract_llm_model="",
    ))
    monkeypatch.setattr(graph, "call_llm", naming)
    monkeypatch.setattr(graph, "time", lambda: now[0])

    async def check():
        first = await graph._name_topics(scope, snapshot)
        original = {topic.topic_id: topic.title for topic in snapshot.topics}
        first_id, second_id = [item["topic_id"] for item in calls[0]]
        titles = {topic.topic_id: topic.title for topic in first.topics}
        first_members = {node.page_id for node in snapshot.nodes if node.topic_id == first_id}
        new_ids = {node.topic_id for node in first.nodes if node.page_id in first_members}
        assert len(new_ids) == 1 and titles[next(iter(new_ids))] == "人工智能产业"
        assert titles[second_id] == original[second_id]
        assert await graph._name_topics(scope, snapshot) == first
        assert len(calls) == 1
        now[0] += 61
        final = await graph._name_topics(scope, snapshot)
        assert len(calls) == 2
        assert [item["topic_id"] for item in calls[-1]] == [second_id]
        assert {topic.title for topic in final.topics} == {"人工智能产业", "汽车与自动驾驶", "未建立关系"}
        assert {node.page_id for node in final.nodes} == {node.page_id for node in snapshot.nodes}
        assert final.edges == snapshot.edges

    asyncio.run(check())


def test_same_names_keep_independent_communities_and_isolated_page(monkeypatch):
    from app.utils.performance import read_performance, record_timing

    scope = Scope(user_id="user", kb_id="kb")
    pages = make_pages(scope)
    # 模型只接收已聚类社群。
    pages[6] = pages[6].model_copy(update={"summary": "车辆零部件供应商"})
    snapshot = graph.build_graph(scope, pages)
    assert len(snapshot.topics) == 3

    async def naming(prompt, payload, **kwargs):
        data = json.loads(payload)
        assert len(data["topics"]) == 2
        record_timing("llm.chat", 1, 2, {"usage": {"prompt_tokens": 500, "completion_tokens": 80}})
        return {"names": {topic["topic_id"]: "汽车与自动驾驶" for topic in data["topics"]}}

    monkeypatch.setattr(graph, "get_settings", lambda: Settings(
        llm_base_url="https://model.invalid", llm_model="test", extract_llm_model="",
    ))
    monkeypatch.setattr(graph, "call_llm", naming)
    result = asyncio.run(graph._name_topics(scope, snapshot))
    assert [(topic.title, topic.count) for topic in result.topics] == [("汽车与自动驾驶", 3)] * 2 + [("未建立关系", 1)]
    assert result.nodes == snapshot.nodes
    assert result.edges == snapshot.edges
    assert next(node for node in result.nodes if node.page_id == "g").degree == 0
    assert asyncio.run(graph._name_topics(scope, snapshot)) == result
    row, = read_performance(scope)
    assert row["operation"] == "topic_merge" and row["status"] == "completed"
    assert row["classified_wiki_count"] == 6 and row["classified_topic_count"] == 2
    assert row["tokens"] == {"prompt_tokens": 500, "completion_tokens": 80}
    assert row["stages"]["llm.chat"]["calls"] == 1
    response = main.render_performance(scope, [row])
    assert "聚类命名" in response.body.decode()
    assert "topic_merge" not in response.body.decode()
    assert "500 / 80" in response.body.decode()
    assert "6/7 个 Wiki · 2/2 个社群/孤立页" in response.body.decode()


def test_model_cannot_move_members(monkeypatch):
    scope = Scope(user_id="user", kb_id="kb")
    snapshot = graph.build_graph(scope, make_pages(scope))

    async def naming(prompt, payload, **kwargs):
        data = json.loads(payload)
        names = {topic["topic_id"]: ("大模型" if any(member["page_id"] == "a" for member in topic["members"])
                                   else "汽车与自动驾驶") for topic in data["topics"]}
        return {"names": names, "overrides": {"c": "汽车与自动驾驶", "foreign": "大模型"}}

    monkeypatch.setattr(graph, "get_settings", lambda: Settings(
        llm_base_url="https://model.invalid", llm_model="test", extract_llm_model="",
    ))
    monkeypatch.setattr(graph, "call_llm", naming)
    result = asyncio.run(graph._name_topics(scope.model_copy(update={"kb_id": "override"}), snapshot))
    titles = {topic.topic_id: topic.title for topic in result.topics}
    assert titles[next(node.topic_id for node in result.nodes if node.page_id == "c")] == "大模型"
    assert result.nodes == snapshot.nodes
    assert result.edges == snapshot.edges and len(result.nodes) == len(snapshot.nodes)


def test_broad_theme_names_normalize_subdomain_aliases():
    assert graph._valid_topic_name("AI落地与服务") == "AI技术与应用"
    assert graph._valid_topic_name("量子计算技术与产业生态") == "量子计算"
    assert graph._valid_topic_name("汽车与自动驾驶") == "汽车与自动驾驶"


def test_hybrid_metrics_and_hidden_neighbors():
    from app.storage.wiki_store import ClusteringPage

    scope = Scope(user_id="user", kb_id="kb")
    pages = [ClusteringPage(**scope.model_dump(), page_id=str(i), title=str(i), page_type="concept",
                            dense_vector=vector)
             for i, vector in enumerate([[1, 0], [1, 0], [0, 1], [0, 1], [0, 0], None])]
    result = graph.build_graph(scope, pages)
    assert result.edges == [] and all(node.degree == 0 for node in result.nodes)
    assert result.semantic_pair_count == 2
    assert result.modularity == 0.5
    assert result.silhouette_score == 1 and result.silhouette_samples == 4
    assert [topic.count for topic in result.topics] == [2, 2, 2]
    assert result.nodes[-1].topic_id == "isolated"
    assert graph.build_graph(scope, pages[:2]).silhouette_score is None
    assert graph.build_graph(scope, pages[4:]).modularity is None


def test_clustering_reader_filters_models_and_invalidates_cache(monkeypatch):
    from app.storage import wiki_store

    scope = Scope(user_id="user", kb_id="kb")
    settings = Settings(embedding_backend="api", embedding_dim=2, embedding_model="sample")
    monkeypatch.setattr(wiki_store, "get_settings", lambda: settings)
    rows = [dict(**scope.model_dump(), page_id=str(i), title=str(i), page_type="concept",
                 embedding_model=model, dense_vector=[1., 0.])
            for i, model in enumerate([settings.embedding_identity] * 2 + ["old"])]
    monkeypatch.setattr(wiki_store, "_iterate_pages", lambda scope, fields: (dict(row) for row in rows))
    result = asyncio.run(graph.local_graph(scope))
    assert result.semantic_pair_count == 1 and result.nodes[-1].topic_id == "isolated"
    rows[1]["dense_vector"] = [0., 1.]
    assert asyncio.run(graph.local_graph(scope)).semantic_pair_count == 0


def test_semantic_weights_require_mutual_neighbors(monkeypatch):
    import numpy as np
    from app.graph import clustering as graph_clustering

    monkeypatch.setattr(graph_clustering, "TOP_K", 1)
    vectors = np.array([[1., 0.], [.8, .6], [.6, .8], [-1., 0.]])
    weights = graph_clustering.semantic_weights(list("abcd"), vectors)
    assert set(weights) == {("b", "c")}
    assert np.isclose(weights["b", "c"], .35 * (.96 - .75) / .25)


def test_shared_domain_groups_disconnected_communities_before_naming():
    scope = Scope(user_id="user", kb_id="kb")
    pages = make_pages(scope)[:6]
    for i, page in enumerate(pages):
        pages[i] = page.model_copy(update={
            "title": ("游戏" if i in (0, 3) else "厂商") + str(i), "summary": "游戏市场",
        })
    pages.extend(GraphPage(**scope.model_dump(), page_id=f"other{i}", title=f"其他{i}", page_type="concept")
                 for i in range(15))
    result = graph.build_graph(scope, pages)
    topic, isolated = result.topics
    assert topic.shared_term == "游戏" and topic.count == 6
    assert isolated.count == 15 and len(result.edges) == 6
    assert len(topic.community_heads) == 2
    assert abs(result.modularity) < 1e-10
    evidence = graph._topic_name_input([x for x in result.nodes if x.topic_id == topic.topic_id], topic)
    assert [row["page_id"] for row in evidence["members"][:2]] == topic.community_heads
    pages = [page.model_copy(update={"summary": "游戏市场"}) for page in pages]
    assert len(graph.build_graph(scope, pages).topics) == 3


def test_neighbor_agreement_uses_five_other_classified_pages(monkeypatch):
    import numpy as np
    from app.graph import clustering

    monkeypatch.setattr(clustering, "BLOCK", 3)
    ids = list("abcdefghijklmn")
    vectors = np.array([[1., 0.]] * 7 + [[0., 1.]] * 7)
    topics = dict(zip(ids, ["a"] * 6 + ["isolated"] + ["b"] * 7))
    assert clustering.neighbor_agreement(ids, vectors, topics) == 1
    assert clustering.neighbor_agreement(ids[:7], vectors[:7], topics) is None
    # 三个页面每页只有两个其他近邻，同组配对为两个有向命中。
    assert clustering.neighbor_agreement(list("abh"), vectors[[0, 1, 7]], topics) == 1 / 3


def test_legacy_snapshot_only_backfills_neighbor_agreement(monkeypatch, tmp_path):
    from app.storage.wiki_store import ClusteringPage

    scope = Scope(user_id="user", kb_id="kb")
    pages = [ClusteringPage(**page.model_dump(), dense_vector=[1., 0.] if i < 3 else [0., 1.])
             for i, page in enumerate(make_pages(scope)[:6])]
    monkeypatch.setattr(graph, "_scope_dir", lambda _: tmp_path)
    expected = graph._cached_graph(scope, pages)
    path = tmp_path / "graph" / "snapshot.json"
    data = json.loads(path.read_text())
    assert data["snapshot"].pop("neighbor_agreement") == .4
    path.write_text(json.dumps(data))
    def unexpected_build(*args):
        raise AssertionError("must preserve existing partition")
    monkeypatch.setattr(graph, "build_graph", unexpected_build)
    assert graph._cached_graph(scope, pages) == expected
    assert json.loads(path.read_text())["snapshot"]["neighbor_agreement"] == .4
