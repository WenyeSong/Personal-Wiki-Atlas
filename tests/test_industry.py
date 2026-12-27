"""验证产业链视图如何筛选节点、划分上下游层级、处理循环关系和展示证据。"""

import asyncio

import httpx

from app import main
from app.graph import snapshot as graph
from app.graph.industry import industry_data
from app.ingest import graph as relation_builder
from app.models import Chunk, GraphPage, Relation, Scope, SourceRef, WikiPage

SCOPE = Scope(user_id="user", kb_id="kb")
REF = SourceRef(kb_id="kb", doc_id="report", chunk_id="1")


def fixture_pages():
    titles = {"server": "AI 服务器", "module": "光模块", "chip": "光芯片", "dc": "数据中心",
              "vendor": "甲公司", "buyer": "乙公司", "tech": "硅光技术", "other": "其他词条"}
    edges = [
        ("server", "module", "depends_on"), ("module", "chip", "has_key_material"),
        ("server", "dc", "integrated_into"), ("vendor", "module", "manufactures"),
        ("vendor", "buyer", "supplies_to"), ("buyer", "server", "manufactures"),
        ("buyer", "module", "purchases"), ("module", "tech", "uses_technology"),
        ("server", "other", "same_category"),
    ]
    return [GraphPage(**SCOPE.model_dump(), page_id=pid, title=title,
                      page_type="concept" if pid == "tech" else "entity", relations=[
                          Relation(from_page_id=a, to_page_id=b, relation_type=kind, reason="原文证据",
                                   sources=[REF]) for a, b, kind in edges if a == pid])
            for pid, title in titles.items()]


def test_industry_depth_roles_evidence_and_cycle():
    pages = fixture_pages()
    snap = graph.build_graph(SCOPE, pages)
    default = industry_data(SCOPE, snap, None, 2)
    assert default["root"] == "module"
    assert default["recommended"] == default["cores"][:8]
    assert set(default["cores"]) == {"module", "server", "chip", "dc", "vendor", "buyer"}
    assert set(default["cores"][:2]) == {"module", "server"}
    for pid in default["cores"]:
        result = industry_data(SCOPE, snap, pid, 1)
        assert any(n["id"] != pid and n["level"] is not None for n in result["nodes"])
    assert set(default["recommended"]) <= {p.page_id for p in pages}
    shallow = industry_data(SCOPE, snap, "server", 1)
    levels = {n["id"]: n["level"] for n in shallow["nodes"]}
    assert levels == dict(server=0, module=-1, dc=1, vendor=None, buyer=None, tech=None, other=None)
    assert ["vendor", "buyer"] in shallow["paths"]
    deep = industry_data(SCOPE, snap, "server", 2)
    assert ["chip", "module", "server"] in deep["paths"]
    assert all(edge["refs"] == [["report", "1"]] for edge in deep["edges"])
    assert ["module", "buyer"] in industry_data(SCOPE, snap, "buyer", 1)["paths"]
    peer = industry_data(SCOPE, snap, "other", 2)
    assert [edge["group"] for edge in peer["edges"]] == ["同类"]
    assert not peer["paths"]
    assert sorted(deep["trade_paths"]) == [["module", "buyer"], ["vendor", "buyer"]]
    pages[0].relations.append(Relation(from_page_id="server", to_page_id="module", relation_type="part_of",
                                       reason="循环测试：核心组件", sources=[REF]))
    cyclic = industry_data(SCOPE, graph.build_graph(SCOPE, pages), "server", 4)
    assert next(n for n in cyclic["nodes"] if n["id"] == "module")["level"] == "cycle"


def test_industry_endpoint_never_calls_model(monkeypatch):
    async def authorized(scope):
        assert scope == SCOPE

    async def read(scope):
        assert scope == SCOPE
        return fixture_pages() + [fixture_pages()[0].model_copy(update={"page_id": "private", "user_id": "other"})]

    calls = []

    async def fail(*args, **kwargs):
        calls.append(1)
        raise AssertionError("industry must not call a model")

    monkeypatch.setattr(main, "get_kb_config", authorized)
    monkeypatch.setattr(graph, "list_graph_pages", read)
    monkeypatch.setattr(graph, "call_llm", fail)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            params = dict(userId="user", kbId="kb")
            for extra, code in [({}, 200), ({"depth": 0}, 422), ({"root": "private"}, 404), ({"root": "server"}, 200)]:
                response = await client.get("/wiki/industry/data", params={**params, **extra})
                assert response.status_code == code
                if code == 200:
                    assert response.json()["recommended"]
                    assert "private" not in response.text
    asyncio.run(check())
    assert not calls


def test_supply_relations_share_existing_request(monkeypatch):
    pages = [WikiPage(**p.model_dump(), normalized_name=p.title, content=p.title)
             for p in fixture_pages()]
    calls = []

    async def model(prompt, payload, **kwargs):
        calls.append(prompt)
        return {"relations": [dict(**r.model_dump(), important=True)
                              for p in pages for r in p.relations]}

    monkeypatch.setattr(relation_builder, "call_llm", model)
    rows = asyncio.run(relation_builder.build_relations(pages, [], [Chunk(**REF.model_dump(), content="甲公司向乙公司供货")]))
    assert len(calls) == 1
    for kind in ("supplies_to", "manufactures", "purchases"):
        assert kind in calls[0] and any(row.relation_type == kind for row in rows)


def test_industry_members_drivers_and_mentions_are_distinct(monkeypatch):
    def edge(src, kind):
        return Relation(from_page_id=src, to_page_id="sector", relation_type=kind,
                        reason="报告中的明确关系", sources=[REF])

    def page(pid, title, kind=None, summary=""):
        return GraphPage(**SCOPE.model_dump(), page_id=pid, title=title, page_type="concept", summary=summary,
                         relations=[edge(pid, kind)] if kind else [])

    pages = [page("sector", "国产算力", summary="涵盖芯片供应链的核心环节"),
             page("vendor", "摩尔线程", "part_of"), page("chip", "海光深算", "part_of"),
             page("fab", "中芯国际", "enables"), page("driver", "DeepSeek", "promotes"),
             page("hint", "超节点", summary="国产算力相关报道")]
    snapshot = graph.build_graph(SCOPE, pages)
    monkeypatch.setattr("app.graph.industry_rules.cached_page_subtypes", lambda *_: dict(
        sector="技术", vendor="公司", chip="产品", fab="公司", driver="公司", hint="其他实体"))
    data = industry_data(SCOPE, snapshot, "sector", 2)
    assert {e["source"]: e["group"] for e in data["edges"]} == {
        "vendor": "参与企业", "chip": "代表产品", "fab": "产业支撑", "driver": "驱动因素"}
    assert not data["paths"] and not data["trade_paths"]
    assert [e["source"] for e in data["clues"]] == ["hint"]
    assert "hint" not in {n["id"] for n in data["nodes"]}
    assert not industry_data(SCOPE, snapshot, "sector", 2, include_clues=False)["clues"]
    assert data["recommended"] == data["cores"] == []
    assert industry_data(SCOPE, snapshot, None, 2)["root"] is None


def test_architecture_does_not_become_supply(monkeypatch):
    titles = {"tdn": "TDN", "tex": "TEx", "gtex": "GTEx", "plant": "Token工厂"}
    edges = [("tex", "depends_on", "tdn"), ("tex", "part_of", "gtex"), ("tdn", "applied_in", "plant")]
    pages = [GraphPage(**SCOPE.model_dump(), page_id=pid, title=title, page_type="entity",
                       relations=[Relation(from_page_id=a, to_page_id=b, relation_type=k,
                                           reason="协同架构", sources=[REF]) for a, k, b in edges if a == pid])
             for pid, title in titles.items()]
    monkeypatch.setattr("app.graph.industry_rules.cached_page_subtypes", lambda *_: dict(
        tdn="系统", tex="设施", gtex="设施", plant="设施"))
    snapshot = graph.build_graph(SCOPE, pages)
    data = industry_data(SCOPE, snapshot, "tdn", 2)
    assert {e["group"] for e in data["edges"]} == {"技术依赖", "组织归属", "应用场景"}
    assert not data["paths"] and not data["trade_paths"]
    assert len(industry_data(SCOPE, snapshot, "tdn", 1)["nodes"]) == 3


def test_optics_components_and_support(monkeypatch):
    pages = fixture_pages()
    pages.append(GraphPage(**SCOPE.model_dump(), page_id="rate", title="单通道400G", page_type="concept",
                           relations=[Relation(from_page_id="rate", to_page_id="module",
                                               relation_type="enables", reason="技术支撑", sources=[REF])]))
    pages[1].relations.append(Relation(from_page_id="chip", to_page_id="module", relation_type="part_of",
                                       reason="光芯片是核心组件", sources=[REF]))
    monkeypatch.setattr("app.graph.industry_rules.cached_page_subtypes", lambda _, nodes: {n.page_id: "技术" for n in nodes})
    data = industry_data(SCOPE, graph.build_graph(SCOPE, pages), "module", 2)
    assert {"技术支撑", "组件"} <= {e["group"] for e in data["edges"]}
    assert all(n["subtype"] == "产品" for n in data["nodes"] if n["id"] in {"module", "chip"})


def test_published_trade_refreshes_cached_industry(monkeypatch, tmp_path):
    pages = fixture_pages()
    vendor = next(page for page in pages if page.page_id == "vendor")
    trade = vendor.relations.pop()
    assert trade.relation_type == "supplies_to"
    monkeypatch.setattr(graph, "_scope_dir", lambda scope: tmp_path)

    async def published(scope):
        return pages

    monkeypatch.setattr(graph, "list_graph_pages", published)

    async def check():
        before = industry_data(SCOPE, await graph.local_graph(SCOPE), "vendor", 1)
        assert not before["trade_paths"]
        vendor.relations.append(trade)
        after = industry_data(SCOPE, await graph.local_graph(SCOPE), "vendor", 1)
        assert ["vendor", "buyer"] in after["trade_paths"]
        assert next(n["level"] for n in after["nodes"] if n["id"] == "buyer") == 1

    asyncio.run(check())
