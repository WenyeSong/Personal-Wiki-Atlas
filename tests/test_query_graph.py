"""验证问答时如何沿图谱关系查找证据、处理别名、限制来源并在检索失败时回退。"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.models import Chunk, Fact, Relation, Scope, WikiPage
from app.query import graph, multihop
from app.query.evidence import prepare_answer_context
from app.utils.prompt_context import context_json
from app.wiki_config import WikiConfig

SCOPE = Scope(user_id="u", kb_id="kb")
A = Chunk(kb_id="kb", doc_id="a", chunk_id="1", content="青松向明月供货。")
B = Chunk(kb_id="kb", doc_id="b", chunk_id="2", content="星河是青松的竞争对手。")


def page(title, relations=(), facts=(), aliases=()):
    return WikiPage(**SCOPE.model_dump(), page_id=title, title=title, normalized_name=title,
                    page_type="entity", content=title + "简介。", relations=list(relations),
                    facts=list(facts), aliases=list(aliases))


def edge(a, kind, b, src=A):
    return Relation(from_page_id=a, relation_type=kind, to_page_id=b, reason="模型推断不可直接作答",
                    sources=[src.source_ref])


def install(monkeypatch, *pages):
    by_id = {p.page_id: p for p in pages}
    listing = AsyncMock(return_value=list(pages))
    monkeypatch.setattr(graph, "list_relation_nodes", listing)

    async def read(scope, ids):
        assert scope == SCOPE and len(ids) <= 6
        return {pid: by_id[pid] for pid in ids}

    monkeypatch.setattr(graph, "batch_read_pages", read)
    monkeypatch.setattr(graph, "get_sources", AsyncMock(return_value={c.source_ref: c for c in (A, B)}))
    return listing


def search(seed, query, **options):
    cfg = WikiConfig(_env_file=None, **options)
    return asyncio.run(multihop.supplement(SCOPE, query, [seed], [], [], cfg))


def test_reverse_and_symmetric_hops_with_evidence(monkeypatch):
    seed = page("明月")
    supplier = page("青松", [edge("青松", "supplies_to", "明月"),
                           edge("青松", "same_category", "雪山")])
    other = page("星河", [edge("星河", "competes_with", "青松", B)],
                 facts=[Fact(statement="星河年报营收为三亿元。", sources=[B.source_ref])])
    install(monkeypatch, seed, supplier, other, page("雪山"))
    question = "明月的供应商的竞争对手营收是多少？"
    monkeypatch.setattr(multihop, "search_wiki", AsyncMock(return_value=([], [])))
    monkeypatch.setattr(multihop, "search_sources", AsyncMock(return_value=[]))
    pages, chunks = search(seed, question)
    assert [p.title for p in pages] == ["明月", "星河", "青松"]
    assert chunks == [A, B]
    context = context_json(prepare_answer_context(pages, chunks, 4000, question=question))
    assert "三亿元" in context and "模型推断不可直接作答" not in context
    assert search(seed, "明月的客户有哪些？") == ([seed], [])
    assert search(seed, question, query_graph_depth=1, enable_source_retrieval=False) == ([seed, supplier], [])


def test_fact_to_edge_and_ambiguous_alias(monkeypatch):
    first = page("清风", facts=[Fact(statement="投资方包括泰山、金石。", sources=[A.source_ref])])
    middle = page("泰山资本", [edge("泰山资本", "subsidiary_of", "泰山集团", B)], aliases=["泰山"])
    parent = page("泰山集团")
    install(monkeypatch, first, middle, parent)
    q = "清风的投资方的母公司是哪家？"
    assert search(first, q)[0] == [first, parent, middle]
    install(monkeypatch, first, middle, parent, page("泰山证券", aliases=["泰山"]))
    assert search(first, q) == ([first], [])


def test_graph_filters_cycles_stale_and_invalid_edges(monkeypatch):
    no_refs = edge("明月", "cooperates_with", "无证据").model_copy(update={"sources": []})
    foreign = edge("明月", "cooperates_with", "越界", A.model_copy(update={"kb_id": "other"}))
    seed = page("明月", [no_refs, foreign, edge("明月", "cooperates_with", "已删除"),
                       edge("明月", "cooperates_with", "明月"), edge("明月", "cooperates_with", "青松")])
    install(monkeypatch, seed, page("青松"), page("无证据"), page("越界"))
    assert [p.title for p in search(seed, "明月的合作方是谁？")[0]] == ["明月", "青松"]
    assert search(seed, "明月的合作方的合作方是谁？") == ([seed], [])


def test_graph_gates_timeout_and_scope(monkeypatch):
    seed = page("明月", [edge("明月", "developed", "青松")])
    listing = install(monkeypatch, seed, page("青松"))
    question = "明月开发了哪些产品？"
    assert search(seed, question, query_graph=False) == ([seed], [])
    assert search(seed, "明月营收是多少？") == ([seed], [])
    listing.assert_not_awaited()
    listing.side_effect = TimeoutError()
    assert search(seed, question) == ([seed], [])
    listing.side_effect = None
    foreign = page("青松").model_copy(update={"user_id": "other"})
    monkeypatch.setattr(graph, "batch_read_pages", AsyncMock(return_value={"青松": foreign}))
    with pytest.raises(PermissionError):
        search(seed, question)


def test_relation_projection_omits_page_content_and_vectors(monkeypatch):
    from app.storage import wiki_store

    def rows(scope, fields):
        assert scope == SCOPE
        assert not {"facts", "content", "dense_vector", "summary"} & set(fields)
        yield page("青松", [edge("青松", "supplies_to", "明月")]).model_dump(include=set(fields))

    monkeypatch.setattr(wiki_store, "_iterate_pages", rows)
    node, = asyncio.run(wiki_store.list_relation_nodes(SCOPE))
    assert node.page_id == "青松" and node.relations[0].to_page_id == "明月"


def test_bridge_already_in_candidates_survives_merge(monkeypatch):
    seed = page("明月")
    supplier = page("青松", [edge("青松", "supplies_to", "明月"),
                           edge("青松", "competes_with", "星河", B)])
    install(monkeypatch, seed, supplier, page("星河"))
    cfg = WikiConfig(_env_file=None, wiki_top_k=4)
    pages, _ = asyncio.run(multihop.supplement(
        SCOPE, "明月的供应商有哪些竞争对手？", [seed, page("其他"), page("干扰"), supplier], [], [], cfg))
    assert [p.title for p in pages] == ["明月", "其他", "星河", "青松"]
