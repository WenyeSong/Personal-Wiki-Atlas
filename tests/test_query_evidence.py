"""验证问答时的证据筛选、输入长度限制、引用范围和补充检索次数。"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.models import Chunk, Fact, QuerySource, RetrievalResult, Scope, WikiPage
from app.query import multihop, pipeline
from app.query.evidence import prepare_answer_context
from app.utils.prompt_context import context_json
from app.wiki_config import WikiConfig

SCOPE = Scope(user_id="u", kb_id="kb")
QUESTION = "该企业参投方中消费电子公司的2025年预测EPS是多少？"


def chunk(n, text):
    return Chunk(kb_id="kb", doc_id="d", chunk_id=str(n), content=text)


def page(name, text, facts=(), refs=()):
    return WikiPage(**SCOPE.model_dump(), page_id=name, title=name, normalized_name=name,
                    page_type="entity", content=text, facts=list(facts), sources=list(refs))


def test_late_fact_is_whole_and_has_only_its_own_sources():
    refs = [chunk(i, "记录").source_ref for i in range(60)]
    fact = Fact(statement="青松市场规模预计为七亿元。", sources=refs[-1:])
    pages = [page(str(i), "例行介绍。" * 500, refs=refs[:1]) for i in range(4)]
    pages.append(page("青松", "历史背景。" * 1000, [fact, fact], refs))
    kwargs = dict(max_tokens=3600, question="青松市场规模是多少？")
    old = prepare_answer_context(pages, [], dynamic=False, **kwargs)
    new = prepare_answer_context(pages, [], **kwargs)
    assert fact.statement not in context_json(old)
    assert len(context_json(new).encode()) <= 3600
    chosen = next(p for p in new["pages"] if p["page_id"] == "青松")
    assert chosen["content"].count(fact.statement) == 1
    assert chosen["sources"] == [refs[-1].model_dump()]
    assert refs[2] not in pipeline._available_refs(new)


def test_fact_missing_from_short_page_and_budget_boundaries():
    raw = chunk(1, '数字 "中文"\\\n' * 200)
    fact = Fact(statement="星辰收入达三亿元。", sources=[raw.source_ref])
    p = page("星辰", "公司概况。", [fact])
    for budget in (200, 520, 1024, 4096, 48000):
        result = prepare_answer_context([p, p], [raw, raw], budget, question="星辰收入")
        assert len(context_json(result).encode()) <= budget
        assert len(result["pages"]) <= 1 and len(result["chunks"]) <= 1
        if budget >= 1024:
            assert fact.statement in result["pages"][0]["content"]
            assert raw.source_ref in pipeline._available_refs(result)
    with pytest.raises(ValueError):
        prepare_answer_context([p], [], 2, question="星辰收入")


def test_gap_queries_use_evidence_only():
    bridge = chunk(1, "投资方包括甲方资本、乙方电子、丙方集团等。")
    plan = multihop.followup_queries
    assert plan(QUESTION, [], [bridge], 1) == ["乙方电子 2025 EPS"]
    assert plan(QUESTION, [], [bridge, chunk(2, "乙方电子2025年EPS为1.2元")], 1) == []
    assert plan("这家公司的营收如何？", [], [bridge], 2) == []
    assert plan(QUESTION, [], [bridge], 0) == []
    pair = "甲机构与乙机构对“全球市场规模”的预测差多少？"
    assert plan(pair, [], [chunk(1, "甲机构预计全球市场规模10亿元")], 2) == ["乙机构 全球市场规模"]


def test_followup_timeout_preserves_first_round_and_other_channel(monkeypatch):
    async def timeout(*args):
        await asyncio.sleep(1)

    bridge = chunk(1, "投资方包括乙方电子。")
    table = chunk(2, "乙方电子 2025 EPS 1.2")
    raw = AsyncMock(return_value=[table, bridge])
    monkeypatch.setattr(multihop, "search_wiki", timeout)
    monkeypatch.setattr(multihop, "search_sources", raw)
    config = WikiConfig(_env_file=None, query_followup_timeout=0.02, source_top_k=2)
    pages, chunks = asyncio.run(multihop.supplement(SCOPE, QUESTION, [], [bridge], [], config))
    assert pages == [] and chunks == [bridge, table]
    raw.assert_awaited_once()
    assert raw.await_args.args[2].wiki_top_k == 3
    assert raw.await_args.args[2].source_top_k == 2


def test_followup_rejects_other_kb(monkeypatch):
    bridge = chunk(1, "投资方包括乙方电子。")
    foreign = page("乙方电子", "未授权").model_copy(update={"kb_id": "other"})
    monkeypatch.setattr(multihop, "search_wiki", AsyncMock(return_value=([foreign], [])))
    monkeypatch.setattr(multihop, "search_sources", AsyncMock(return_value=[]))
    with pytest.raises(PermissionError):
        asyncio.run(multihop.supplement(SCOPE, QUESTION, [], [bridge], [], WikiConfig(_env_file=None)))


def test_timeline_reuses_first_round_candidate_ids(monkeypatch):
    original = page("青松", "2024 年青松开始生产电视。")
    later = page("显示技术", "2026 年青松发布新屏幕。")
    hits = [RetrievalResult(page_id=later.page_id, channel="bm25", rank=8, score=1)]
    read = AsyncMock(return_value={later.page_id: later})
    monkeypatch.setattr(multihop, "batch_read_pages", read)
    config = WikiConfig(_env_file=None)
    question = "青松从2024年到2026年有什么变化？"
    pages, _ = asyncio.run(multihop.supplement(SCOPE, question, [original], [], hits, config))
    assert pages == [original, later]
    asyncio.run(multihop.supplement(SCOPE, question, pages, [], hits, config))
    read.assert_awaited_once_with(SCOPE, [later.page_id])


@pytest.mark.parametrize("enabled", [True, False])
def test_pipeline_switches_and_single_generation(monkeypatch, enabled):
    first = chunk(1, "投资方包括乙方电子。")
    second = chunk(2, "乙方电子 2025 EPS 1.2")
    config = WikiConfig(_env_file=None, query_input_max_bytes=48000,
                        query_multihop=enabled, query_dynamic_budget=enabled)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: config)
    monkeypatch.setattr(pipeline, "get_kb_config", AsyncMock(return_value={}))
    monkeypatch.setattr(pipeline, "search_wiki", AsyncMock(return_value=([], [])))
    monkeypatch.setattr(pipeline, "search_sources", AsyncMock(return_value=[first]))
    monkeypatch.setattr(pipeline, "record_retrieval_hits", AsyncMock())
    monkeypatch.setattr(multihop, "search_wiki", AsyncMock(return_value=([], [])))
    raw = AsyncMock(return_value=[second])
    monkeypatch.setattr(multihop, "search_sources", raw)
    generation = AsyncMock(return_value=pipeline.AnswerDraft(answer="示例", sources=[first.source_ref]))
    monkeypatch.setattr(pipeline, "generate_answer", generation)
    verified = QuerySource(**first.source_ref.model_dump(), doc_name="报告")
    monkeypatch.setattr(pipeline, "validate_citations", AsyncMock(return_value=([verified], [])))
    monkeypatch.setattr(pipeline, "record_citation", AsyncMock())
    asyncio.run(pipeline._query(SCOPE, QUESTION))
    generation.assert_awaited_once()
    assert raw.await_count == int(enabled)
    assert (second.source_ref in pipeline._available_refs(generation.await_args.args[1])) == enabled


def test_complete_page_keeps_date_missing_from_fact():
    src = chunk(1, "报道").source_ref
    fact = Fact(statement="青松推出了新版产品。", sources=[src])
    original = "2026 年，青松推出新版产品。"
    item = page("青松", original, [fact], [src])
    for limit in (310, 48000):
        ctx = prepare_answer_context([item], [], limit, question="青松新版产品时间")
        assert original in ctx["pages"][0]["content"]
        assert len(context_json(ctx).encode()) <= limit
