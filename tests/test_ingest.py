"""验证文档从知识抽取到 Wiki 页面发布的流程，包括页面归属、证据校验和异常处理。"""

import asyncio
import json

import pytest

from app.clients.llm_client import LLMJSONShapeError
from app.ingest import compiler, pipeline
from app.models import (
    CandidatePage, ChartEvidence, Chunk, Fact, KnowledgeObject, PageMatch, Relation, RetrievalResult, Scope, SourceRef, WikiPage,
)
from app.utils.hashing import hash_text
from app.wiki_config import WikiConfig

SCOPE = Scope(user_id="u", kb_id="kb")
CHUNK = Chunk(kb_id="kb", doc_id="doc", chunk_id="1", content="样例设备和扩展模块有关。")
KNOWLEDGE = KnowledgeObject(name="样例设备", sources=[CHUNK.source_ref], important=True)
OLD_REF = SourceRef(kb_id="kb", doc_id="earlier", chunk_id="1")


def test_ingest_extraction_runs_two_at_once_and_returns_batch_order(monkeypatch):
    chunks = [CHUNK.model_copy(update={"chunk_id": str(index)}) for index in range(3)]
    monkeypatch.setattr(pipeline, "prepare_context", lambda chunks, config, **kwargs: [[chunk] for chunk in chunks])
    completed = []
    active = peak = 0
    last_batch_finished = asyncio.Event()

    async def extract(batch, config, **kwargs):
        nonlocal active, peak
        index = batch[0].chunk_id
        active += 1
        peak = max(peak, active)
        if index == "0":
            await last_batch_finished.wait()
        elif index == "2":
            last_batch_finished.set()
        active -= 1
        completed.append(index)
        return [KnowledgeObject(name=index, sources=[batch[0].source_ref])]

    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def check():
        results = await asyncio.wait_for(pipeline._extract_batches("doc", chunks, WikiConfig(extract_concurrency=2)), timeout=1)
        assert [[item.name for item in batch] for batch in results] == [["0"], ["1"], ["2"]]

    asyncio.run(check())
    assert completed == ["1", "2", "0"] and peak == 2


def test_ingest_extraction_cancels_other_batch_on_failure(monkeypatch):
    chunks = [CHUNK, CHUNK.model_copy(update={"chunk_id": "2"})]
    monkeypatch.setattr(pipeline, "prepare_context", lambda chunks, config, **kwargs: [[chunk] for chunk in chunks])
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def extract(batch, config, **kwargs):
        if batch[0].chunk_id == "1":
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        await started.wait()
        raise RuntimeError("抽取失败")

    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def check():
        with pytest.raises(RuntimeError, match="抽取失败"):
            await asyncio.wait_for(pipeline._extract_batches("doc", chunks, WikiConfig()), timeout=1)
        assert cancelled.is_set()

    asyncio.run(check())


# 构造指定 ID、标题和正文的测试页面。
# 沿用固定的访问范围，并附上一条旧来源。
def page(page_id="p", title="样例设备", content="# 样例设备\n采用标准支架。"):
    return WikiPage(**SCOPE.model_dump(), page_id=page_id, title=title, normalized_name=title,
                    page_type="concept", content=content, sources=[OLD_REF])


@pytest.mark.parametrize("include_summary_hit", [False, True])
def test_compile_filters_with_name_to_title_similarity(monkeypatch, include_summary_hit):
    knowledge = KnowledgeObject(name="OpenAI", summary="这是一段不同于名称的摘要。", sources=[CHUNK.source_ref])
    candidates = [CandidatePage(page=page("o1", "OpenAI o1"), hits=[
        RetrievalResult(page_id="o1", channel="title_dense", rank=1, score=0.8),
    ])]
    if include_summary_hit:
        candidates.append(CandidatePage(page=page("gpt", "GPT-4o"), hits=[
            RetrievalResult(page_id="gpt", channel="summary_bm25", rank=1, score=3),
        ]))

    async def match(*args):
        return PageMatch(candidates=candidates)

    async def embed_name(text):
        assert include_summary_hit and text == knowledge.name
        return [1.0, 0.0]

    async def read_titles(scope, page_ids):
        assert include_summary_hit and scope == SCOPE and page_ids == ["gpt"]
        return {"gpt": [0.0, 1.0]}

    async def resolve(knowledge, chunks, match, config):
        assert [item.page.page_id for item in match.candidates] == ["o1"]
        return compiler.CompileDecision(action="skip", reason="公司与模型是不同对象"), {}, {}, set()

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "embed", embed_name)
    monkeypatch.setattr(compiler, "read_title_vectors", read_titles)
    monkeypatch.setattr(compiler, "resolve_page_match", resolve)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, [CHUNK], WikiConfig(_env_file=None)))
    assert result.reason == "公司与模型是不同对象"


def test_compile_preserves_low_similarity_relation_candidates(monkeypatch):
    knowledge = KNOWLEDGE.model_copy(update={"name": "GPT-6.3 Astra"})
    parent = page("openai", "OpenAI").model_copy(update={"summary": "开发 GPT-6.3 Astra"})

    async def match(*args):
        return PageMatch(candidates=[CandidatePage(page=parent, hits=[
            RetrievalResult(page_id=parent.page_id, channel="summary_bm25", rank=1, score=7.99),
        ])])

    async def embed_name(text):
        assert text == knowledge.name
        return [1.0, 0.0]

    async def read_titles(scope, ids):
        return {parent.page_id: [0.0, 1.0]}

    async def llm(system, prompt, **kwargs):
        assert not json.loads(prompt)["candidates"]
        return {"action": "create", "reason": "独立产品", "content": "# GPT-6.3 Astra\n这是测试正文。"}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "embed", embed_name)
    monkeypatch.setattr(compiler, "read_title_vectors", read_titles)
    monkeypatch.setattr(compiler, "call_llm", llm)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, [CHUNK], WikiConfig(_env_file=None)))
    assert result.action == "create" and result.related_page_ids == ["openai"]


@pytest.mark.parametrize("concurrency", [1, 2])
def test_compile_concurrency_retries_shared_page_without_losing_updates(monkeypatch, concurrency):
    from app.models import CompileResult

    objects = [KNOWLEDGE.model_copy(update={"name": name}) for name in ("A", "B")]
    active = peak = 0
    calls = []

    async def compile_(scope, item, chunks, config, *, staged):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        base = staged.get("p", page())
        calls.append((item.name, base.content))
        await asyncio.sleep(0)
        active -= 1
        return CompileResult(action="update", reason="融合事实", knowledge=item,
                             page=base.model_copy(update={"content": base.content + item.name, "version": 2}))

    monkeypatch.setattr(pipeline, "compile_page", compile_)

    async def check():
        staged = {}
        config = WikiConfig(_env_file=None, compile_concurrency=concurrency)
        async for _, result in pipeline._compile_objects(SCOPE, objects, [CHUNK], config, staged):
            assert isinstance(result, CompileResult)
            staged[result.page.page_id] = result.page
        assert staged["p"].content.endswith("AB")
        assert peak == concurrency
        assert len(calls) == (2 if concurrency == 1 else 3)

    asyncio.run(check())


# 验证唯一同名页面能直接确定更新目标。
# 断言只编译一次，并保留旧引用和新引用。
@pytest.mark.parametrize("important", [False, True])
def test_exact_short_circuit_and_compile_once(monkeypatch, important):
    calls = []

    # 模拟找到唯一一个同名页面。
    # 确认名称查询使用预期访问范围。
    async def find(scope, name):
        assert scope == SCOPE
        return [page()]

    # 充当不应被调用的候选检索替身。
    # 任何调用都会使测试立即失败。
    async def unexpected(*args):
        pytest.fail("唯一名称命中不得进行候选检索")

    # 记录模型收到的编译上下文。
    # 返回更新既有页面的决策。
    async def llm(system, body, **kwargs):
        calls.append(json.loads(body))
        return {"action": "update", "target_page_id": "p", "reason": "同名", "content": "# 样例设备\n往生堂堂主，可接入扩展模块。"}

    monkeypatch.setattr(compiler, "find_page_by_name", find)
    monkeypatch.setattr(compiler, "retrieve_candidate_pages", unexpected)
    monkeypatch.setattr(compiler, "call_llm", llm)
    knowledge = KNOWLEDGE.model_copy(update={"important": important})
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, [CHUNK], WikiConfig(min_source_chunks=2)))
    assert len(calls) == 1 and calls[0]["forced_target_page_id"] == "p"
    assert result.page.sources == [OLD_REF, CHUNK.source_ref]
    assert result.page.page_id == "p" and result.page.version == 2
    assert CHUNK.content not in result.page.content


def test_extract_accepts_integer_chunk_id_but_checks_that_source_exists(monkeypatch):
    from app.ingest import extractor

    chunk = CHUNK.model_copy(update={"chunk_id": "6"})
    ref = chunk.source_ref.model_dump()
    model_ref = {**ref, "chunk_id": 6}

    async def llm(*args, max_output_tokens, enable_thinking, model=None, reasoning_effort=None):
        assert max_output_tokens == 4000 and enable_thinking is False
        return {"objects": [{
            "name": "样例设备", "sources": [ref],
            "aliases": [OLD_REF.model_dump(), "设备别名"],
            "facts": [{"statement": chunk.content, "sources": [model_ref]}],
        }]}

    monkeypatch.setattr(extractor, "call_llm", llm)
    config = WikiConfig(_env_file=None, extract_output_max_tokens=4000, ingest_llm_enable_thinking=False)
    objects = asyncio.run(extractor.extract_knowledge([chunk], config))
    assert objects[0].aliases == ["设备别名"]
    assert objects[0].sources == [chunk.source_ref]
    assert objects[0].facts[0].sources == [chunk.source_ref]

    model_ref["chunk_id"] = 7
    with pytest.raises(ValueError, match="批次之外的证据"):
        asyncio.run(extractor.extract_knowledge([chunk], config))


def test_extract_reports_invalid_source_format(monkeypatch):
    from app.ingest import extractor

    async def llm(*args, **kwargs):
        return {"objects": [{"name": "样例设备", "sources": []}]}

    monkeypatch.setattr(extractor, "call_llm", llm)
    with pytest.raises(extractor.LLMResponseError, match=r"字段 0\.sources"):
        asyncio.run(extractor.extract_knowledge([CHUNK], WikiConfig(_env_file=None)))


@pytest.mark.parametrize("in_batch", [False, True])
def test_extract_retries_inconsistent_citations_with_same_batch(monkeypatch, in_batch):
    from app.ingest import extractor

    second = CHUNK.model_copy(update={"chunk_id": "2"})
    attempts = []

    async def llm(system, prompt, **kwargs):
        attempts.append((system, prompt))
        cited = second.source_ref if in_batch else OLD_REF
        object_refs = [CHUNK.source_ref.model_dump()]
        if len(attempts) == 2:
            cited = second.source_ref
            object_refs.append(cited.model_dump())
        return {"objects": [{
            "name": "样例设备", "sources": object_refs,
            "facts": [{"statement": CHUNK.content, "sources": [cited.model_dump()]}],
        }]}

    monkeypatch.setattr(extractor, "call_llm", llm)
    objects = asyncio.run(extractor.extract_knowledge([CHUNK, second], WikiConfig(_env_file=None)))
    assert len(attempts) == (1 if in_batch else 2)
    if not in_batch:
        assert attempts[0][1] == attempts[1][1]
        assert "上次输出未通过引用校验" in attempts[1][0]
    assert objects[0].sources == [CHUNK.source_ref, second.source_ref]
    assert objects[0].facts[0].sources == [second.source_ref]


@pytest.mark.parametrize("wrong_top_level", [False, True])
def test_compile_retries_invalid_decision_format(monkeypatch, wrong_top_level):
    attempts = []

    async def llm(system, prompt, **kwargs):
        attempts.append(json.loads(prompt))
        if wrong_top_level and len(attempts) == 1:
            raise LLMJSONShapeError("模型响应必须为 JSON 对象")
        return {"action": "skip", "reason": "证据不足"} if len(attempts) == 2 else {"action": "skip"}

    monkeypatch.setattr(compiler, "call_llm", llm)
    decision, *_ = asyncio.run(compiler.resolve_page_match(KNOWLEDGE, [CHUNK], PageMatch(), WikiConfig(_env_file=None)))
    assert decision.action == "skip"
    assert attempts[0] | {"format_retry": True} == attempts[1]


def test_compile_retries_update_without_content(monkeypatch):
    saved = page()
    attempts = []

    async def llm(system, prompt, **kwargs):
        attempts.append(json.loads(prompt))
        decision = {"action": "update", "reason": "补充证据", "target_page_id": saved.page_id}
        if len(attempts) == 2:
            decision["content"] = saved.content
        return decision

    monkeypatch.setattr(compiler, "call_llm", llm)
    decision, *_ = asyncio.run(compiler.resolve_page_match(
        KNOWLEDGE, [CHUNK], PageMatch(exact_page=saved), WikiConfig(_env_file=None),
    ))
    assert decision.content == saved.content and len(attempts) == 2
    assert attempts[1]["format_retry"]


@pytest.mark.parametrize("replacement", ["# 样例设备\n\n## 定义\n\n设备亦称",
                                         "# 样例设备\n\n## 定义\n\n设备类型。"])
def test_truncated_full_update_is_retried(monkeypatch, replacement):
    old_content = "# 样例设备\n\n## 定义\n\n" + "既有技术事实与原文说明。" * 60
    saved = page(content=old_content)
    attempts = []

    async def llm(system, prompt, **kwargs):
        attempts.append(json.loads(prompt))
        return {"action": "update", "reason": "更新事实", "target_page_id": saved.page_id,
                "content": replacement if len(attempts) == 1 else old_content + "新增事实。"}

    monkeypatch.setattr(compiler, "call_llm", llm)
    decision, *_ = asyncio.run(compiler.resolve_page_match(
        KNOWLEDGE, [CHUNK], PageMatch(exact_page=saved), WikiConfig(_env_file=None),
    ))
    assert decision.content.startswith(old_content)
    assert len(attempts) == 2 and attempts[1]["format_retry"]


def test_compile_keeps_only_charts_used_by_its_facts(monkeypatch):
    charts = [Chunk(kb_id=SCOPE.kb_id, doc_id="doc", chunk_id=f"chart-p10-n{number}", content=f"图表 {number}",
                    chart=ChartEvidence(page_number=10, figure_number=number, title="数据")) for number in (22, 23)]
    used, unused = charts
    knowledge = KnowledgeObject(name="数据", sources=[used.source_ref, unused.source_ref])

    async def match(*args):
        return PageMatch()

    async def llm(system, prompt, **kwargs):
        assert [entry["chunk_id"] for entry in json.loads(prompt)["chunks"]] == [used.chunk_id, unused.chunk_id]
        return {"action": "create", "reason": "独立对象", "content": "现金为 100 百万元。", "facts": [
            {"statement": "现金为 100 百万元。", "sources": [used.source_ref.model_dump()]},
        ]}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    config = WikiConfig(_env_file=None, min_source_chunks=2)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, charts, config))
    assert result.page.sources == [used.source_ref]


@pytest.mark.parametrize("fixed_on_retry", [True, False])
def test_compile_retries_foreign_citation_only_once(monkeypatch, fixed_on_retry):
    current = page()
    foreign = SourceRef(kb_id=SCOPE.kb_id, doc_id="other-doc", chunk_id="1")
    other = page(page_id="other").model_copy(update={"sources": [foreign]})
    attempts = []

    async def match(*args):
        return PageMatch(candidates=[
            CandidatePage(page=candidate, hits=[
                RetrievalResult(page_id=candidate.page_id, channel="title_dense", rank=index, score=0.9),
            ]) for index, candidate in enumerate([current, other], 1)
        ])

    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        attempts.append(payload)
        source = CHUNK.source_ref if payload["citation_retry"] and fixed_on_retry else foreign
        return {
            "action": "update", "target_page_id": current.page_id, "reason": "更新设备说明",
            "content": "补充设备说明。",
            "facts": [{"statement": CHUNK.content, "sources": [source.model_dump()]}],
        }

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    run = compiler.compile_page(SCOPE, KNOWLEDGE, [CHUNK], WikiConfig(_env_file=None))
    if fixed_on_retry:
        result = asyncio.run(run)
        assert result.page.sources == [OLD_REF, CHUNK.source_ref]
        assert result.page.facts[0].sources == [CHUNK.source_ref]
    else:
        with pytest.raises(compiler.LLMResponseError, match="重试后.*未提供的证据"):
            asyncio.run(run)
    assert [attempt["citation_retry"] for attempt in attempts] == [False, True]
    assert attempts[0] | {"citation_retry": True} == attempts[1]


# 验证同名页面有歧义时并行执行两种候选检索。
# 确认合并后同一页面仍保留两路原始得分。
def test_ambiguous_name_runs_both_routes_concurrently(monkeypatch):
    # 模拟返回两个同名页面。
    # 两个不同的页面 ID 用于触发候选检索。
    async def find(*args):
        return [page(), page("other")]

    # 用异步事件协调标题向量和正文词法检索替身。
    # 检查回退路径和候选的两路命中记录。
    async def check():
        async def title(scope, name, top_k):
            assert scope == SCOPE and top_k == 5
            return [RetrievalResult(page_id="p", channel="title_dense", rank=1, score=0.7),
                    RetrievalResult(page_id="weak", channel="title_dense", rank=2, score=0.2)]

        # 模拟读取去重后的候选页面。
        # 断言批量读取仅收到一个页面 ID。
        async def read(scope, page_ids):
            assert scope == SCOPE and page_ids == ["p"]
            return {"p": page().model_copy(update={"summary": KNOWLEDGE.name})}

        monkeypatch.setattr(compiler, "find_page_by_name", find)
        async def summary(*args):
            return [RetrievalResult(page_id="p", channel="summary_bm25", rank=1, score=2)]

        monkeypatch.setattr(compiler, "summary_keyword_search", summary)
        monkeypatch.setattr(compiler, "title_dense_search", title)
        monkeypatch.setattr(compiler, "batch_read_pages", read)
        config = WikiConfig(
            enable_exact_name_match=True, enable_title_dense_match=True, enable_content_bm25_match=True,
            title_match_top_k=5, content_match_top_k=5,
        )
        match = await compiler.match_page(SCOPE, KNOWLEDGE, config)
        assert match.exact_page is None
        assert [hit.channel for hit in match.candidates[0].hits] == ["title_dense", "summary_bm25"]

    asyncio.run(check())


# 在有限输入预算下编译具有超长历史章节的页面。
# 确认可见章节被更新，旧历史记录完整保留。
@pytest.mark.parametrize("invalid_edit", [None, "readonly", "duplicate", "full_and_partial", "still_invalid"])
def test_truncated_candidate_keeps_unseen_markdown(monkeypatch, invalid_edit):
    omitted = "# 历史\n" + "过往记载。" * 2000
    current = page(content=omitted + "\n\n# 样例设备\n过去的说明。")
    reviewed_sections = []
    final_attempts = []

    # 模拟编译只收到一个相关候选页面。
    # 候选正文包含用于测试截断的长章节。
    async def match(*args):
        return PageMatch(candidates=[CandidatePage(page=current, hits=[
            RetrievalResult(page_id=current.page_id, channel="title_dense", rank=1, score=0.9),
        ])])

    # 检查候选正文被截断，并验证可编辑章节和输入体积。
    # 仅为模型看到的完整章节返回一项修改。
    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        if "evidence" in payload:
            reviewed_sections.extend(item["content"] for item in payload["evidence"] if item["kind"] == "wiki_section")
            return {"summary": "旧页面另有历史资料，保留原文。"}
        assert "".join(reviewed_sections) == current.content
        candidate = payload["candidates"][0]
        assert payload["batch_review"]["summary"] == "旧页面另有历史资料，保留原文。"
        assert not candidate["complete"]
        assert any(section["index"] == 1 and section["editable"] for section in candidate["sections"])
        assert len((system + body).encode()) < 12000
        retry = payload["section_edit_retry"]
        final_attempts.append(retry)
        edit = {"index": 1, "content": "# 样例设备\n过去的说明。补充接口说明。"}
        result = {"action": "update", "target_page_id": "p", "reason": "相关", "section_edits": [edit]}
        if invalid_edit and (not retry or invalid_edit == "still_invalid"):
            if invalid_edit in {"readonly", "still_invalid"}:
                result["section_edits"] = [{"index": 0, "content": "旧文不应被覆盖"}]
            elif invalid_edit == "duplicate":
                result["section_edits"].append(edit)
            else:
                result["content"] = "全文不应被覆盖"
        return result

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    run = compiler.compile_page(SCOPE, KNOWLEDGE, [CHUNK], WikiConfig(compile_input_max_bytes=12000))
    if invalid_edit == "still_invalid":
        with pytest.raises(compiler.LLMResponseError, match="只能编辑已完整展示的章节"):
            asyncio.run(run)
    else:
        result = asyncio.run(run)
        assert result.page.content.startswith(omitted)
        assert "补充接口说明" in result.page.content
    assert final_attempts == ([False, True] if invalid_edit else [False])


def test_over_budget_reviews_every_chunk_and_retries_current_round(monkeypatch):
    import httpx

    config = WikiConfig(
        compile_input_max_bytes=12000, compile_batch_max_bytes=1100,
        compile_batch_summary_max_bytes=110, compile_batch_output_max_tokens=200,
    )
    chunks = [
        CHUNK.model_copy(update={"chunk_id": "1", "content": '第一段\\n"样例设备"。' * 210}),
        CHUNK.model_copy(update={"chunk_id": "2", "content": "第二段带来源🌿。" * 215}),
    ]
    knowledge = KNOWLEDGE.model_copy(update={"sources": [chunk.source_ref for chunk in chunks]})
    sent: dict[str, list[str]] = {chunk.chunk_id: [] for chunk in chunks}
    attempts = []
    successful = []

    async def match(*args):
        return PageMatch()

    async def llm(system, body, *, max_output_tokens, enable_thinking, unwrap_single_object=False, reasoning_effort=None):
        payload = json.loads(body)
        assert len((system + body).encode()) <= config.compile_input_max_bytes - 128
        if "evidence" not in payload:
            assert max_output_tokens == config.compile_output_max_tokens
            assert payload["chunks"] == []
            assert payload["batch_review"]["summary"].startswith(f"轮次 {len(successful)}")
            assert payload["knowledge"]["source_count"] == 2
            assert all("".join(sent[chunk.chunk_id]) == chunk.content for chunk in chunks)
            facts = payload["batch_review"]["facts"]
            assert {fact["sources"][0]["chunk_id"] for fact in facts} == {"1", "2"}
            return {"action": "create", "reason": "独立主题", "content": "# 样例设备\n融合两段知识。", "facts": facts}

        assert max_output_tokens == config.compile_batch_output_max_tokens
        assert len(json.dumps(payload["evidence"], ensure_ascii=False, separators=(",", ":")).encode()) <= 1100
        attempts.append(body)
        if len(attempts) == 2:
            raise httpx.ReadTimeout("temporary failure")
        if len(attempts) == 3:
            assert attempts[-1] == attempts[-2]
        if successful:
            assert payload["rolling_summary"].startswith(f"轮次 {len(successful)}")
        else:
            assert payload["rolling_summary"] == ""
        assert len(json.dumps(payload["rolling_summary"], ensure_ascii=False).encode()) <= 110
        successful.append(body)
        facts = []
        for item in payload["evidence"]:
            sent[item["chunk_id"]].append(item["content"])
            facts.append({
                "statement": f"来自原文 {item['chunk_id']} 的事实",
                "sources": [{key: item[key] for key in ("kb_id", "doc_id", "chunk_id")}],
            })
        return {"summary": f"轮次 {len(successful)} 摘要", "facts": facts}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, chunks, config))
    assert len(successful) > 2
    assert result.page.sources == knowledge.sources
    assert len(result.page.facts) == 2


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_oversized_summary_is_rewritten_or_fails_without_truncation(monkeypatch, retry_succeeds):
    chunk = CHUNK.model_copy(update={"content": "样例设备相关证据。" * 600})
    config = WikiConfig(compile_input_max_bytes=12000, compile_batch_max_bytes=3000, compile_batch_summary_max_bytes=80)
    # 字符串本身很短，JSON 转义和多字节字符使实际传输超限。
    oversized = ('"\\\n胡🌿' * 9) + "保留末尾证据"
    compressed = "保留末尾证据"
    original_fact = {"statement": "已校验的事实", "sources": [chunk.source_ref.model_dump()]}
    attempts = []
    final_reached = False

    async def match(*args):
        return PageMatch()

    async def llm(system, body, **kwargs):
        nonlocal final_reached
        payload = json.loads(body)
        assert len((system + body).encode()) <= config.compile_input_max_bytes - 128
        if "oversized_summary" in payload:
            attempts.append(payload)
            assert payload["oversized_summary"] == oversized
            assert payload["summary_max_bytes"] == 80
            assert payload["suggested_max_chars"] == 19
            return {"summary": compressed if retry_succeeds else oversized, "facts": []}
        if "evidence" not in payload:
            final_reached = True
            assert payload["batch_review"]["summary"] == compressed
            assert payload["batch_review"]["facts"] == [original_fact]
            return {"action": "create", "reason": "独立主题", "content": "# 样例设备\n这是测试正文。", "facts": [original_fact]}
        attempts.append(payload)
        if len(attempts) == 1:
            assert len(oversized) < payload["summary_max_bytes"]
            assert len(json.dumps(oversized, ensure_ascii=False).encode()) > payload["summary_max_bytes"]
            return {"summary": oversized, "facts": [original_fact]}
        assert payload["rolling_summary"] == compressed
        return {"summary": compressed, "facts": []}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    run = compiler.compile_page(SCOPE, KNOWLEDGE, [chunk], config)
    if retry_succeeds:
        result = asyncio.run(run)
        assert result.page.facts[0].statement == original_fact["statement"]
        assert final_reached
    else:
        with pytest.raises(compiler.CompileBudgetExceeded, match="滚动摘要重试后仍超限"):
            asyncio.run(run)
        assert len(attempts) == 2
        assert not final_reached


def test_invalid_intermediate_citation_never_reaches_final_compile(monkeypatch):
    chunk = CHUNK.model_copy(update={"content": "样例设备。" * 3000})
    calls = 0

    async def match(*args):
        return PageMatch()

    async def llm(system, body, **kwargs):
        nonlocal calls
        calls += 1
        assert "evidence" in json.loads(body)
        return {"summary": "", "facts": [{"statement": "未授权证据", "sources": [OLD_REF.model_dump()]}]}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    with pytest.raises(ValueError, match="当前批次之外"):
        asyncio.run(compiler.compile_page(SCOPE, KNOWLEDGE, [chunk], WikiConfig(compile_input_max_bytes=12000)))
    assert calls == 1


@pytest.mark.parametrize("retry_succeeds", [True, False])
def test_batch_review_retries_empty_citation_fields(monkeypatch, retry_succeeds):
    calls = []
    valid_fact = {"statement": "原文包含说明", "sources": [CHUNK.source_ref.model_dump()]}
    invalid_fact = {**valid_fact, "sources": [{"kb_id": "", "doc_id": "", "chunk_id": CHUNK.chunk_id}]}

    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        calls.append(payload["citation_retry"])
        fact = valid_fact if payload["citation_retry"] and retry_succeeds else invalid_fact
        return {"summary": "已审阅原文", "facts": [fact]}

    monkeypatch.setattr(compiler, "call_llm", llm)
    review = compiler._review_in_batches(KNOWLEDGE, [CHUNK], PageMatch(), WikiConfig(), final_summary_budget=1000)
    if retry_succeeds:
        result, = asyncio.run(review)
        assert result.facts[0].model_dump() == valid_fact
    else:
        with pytest.raises(compiler.LLMResponseError, match="第 1 批编译证据重试后"):
            asyncio.run(review)
    assert calls == [False, True]


def test_wiki_only_review_keeps_summary_and_ignores_facts(monkeypatch):
    async def llm(system, body, **kwargs):
        assert all(item["kind"] == "wiki_section" for item in json.loads(body)["evidence"])
        return {"summary": "旧页可用于比较", "facts": [
            {"statement": "候选页内容", "sources": [{"kb_id": "", "doc_id": "", "chunk_id": "1"}]},
        ]}

    monkeypatch.setattr(compiler, "call_llm", llm)
    existing = page().model_copy(update={"content": "# 样例设备\n旧页面。"})
    result, = asyncio.run(compiler._review_in_batches(
        KNOWLEDGE, [], PageMatch(exact_page=existing), WikiConfig(), final_summary_budget=1000,
    ))
    assert result.summary == "旧页可用于比较" and result.facts == []


# 验证同一原文可支持多个新页面，并在跳过时保留来源。
# 同时检查未知更新目标会被拒绝，并校验固定哈希样例。
def test_create_and_skip_keep_chunk_and_reject_unknown_page(monkeypatch):
    # 单来源非重要对象只有存在更新候选才进入模型编译。
    async def match(*args):
        if not args[1].important:
            existing = page()
            return PageMatch(candidates=[CandidatePage(page=existing, hits=[
                RetrievalResult(page_id=existing.page_id, channel="title_dense", rank=1, score=0.9),
            ])])
        return PageMatch()

    responses = iter([
        {"action": "create", "reason": "独立条目", "content": "# 样例设备\n这是测试正文。"},
        {"action": "create", "reason": "独立料理", "content": "# 扩展模块\n这是测试正文。"},
        {"action": "create", "reason": "模型误判可以建页", "content": "# 来源不足的对象\n这是测试正文。"},
        {"action": "skip", "reason": "证据不足"},
        {"action": "update", "reason": "声称相关", "target_page_id": "unlisted", "content": "# 错误\n这是测试正文。"},
    ])

    # 按预设顺序返回模型决策。
    # 依次覆盖新建、跳过和非法更新。
    async def llm(system, body, **kwargs):
        context = json.loads(body)
        assert context["can_create"] is context["knowledge"]["important"]
        return next(responses)

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)

    # 编译共享同一证据的两个知识对象并检查新建页面。
    # 随后验证跳过的来源和非法更新报错。
    async def check():
        config = WikiConfig(min_source_chunks=2, allow_important_single_source=True)
        first = await compiler.compile_page(SCOPE, KNOWLEDGE, [CHUNK], config)
        second = await compiler.compile_page(SCOPE, KNOWLEDGE.model_copy(update={"name": "扩展模块"}), [CHUNK], config)
        assert first.page.page_id != second.page.page_id
        assert first.page.sources == second.page.sources == [CHUNK.source_ref]
        insufficient = KNOWLEDGE.model_copy(update={"important": False})
        fallback = await compiler.compile_page(SCOPE, insufficient, [CHUNK], config)
        assert fallback.action == "skip" and fallback.page is None
        assert fallback.knowledge.sources == [CHUNK.source_ref] and "建页证据不足" in fallback.reason
        skipped = await compiler.compile_page(SCOPE, KNOWLEDGE, [CHUNK], config)
        assert skipped.page is None and skipped.knowledge.sources == [CHUNK.source_ref]
        with pytest.raises(ValueError, match="候选页面"):
            await compiler.compile_page(SCOPE, KNOWLEDGE, [CHUNK], config)

    asyncio.run(check())
    assert hash_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("filtered_candidate", [False, True])
def test_no_candidate_and_insufficient_sources_skip_before_model(monkeypatch, filtered_candidate):
    knowledge = KNOWLEDGE.model_copy(update={"important": False})

    async def match(*args):
        candidates = [CandidatePage(page=page(), hits=[
            RetrievalResult(page_id="p", channel="title_dense", rank=1, score=0.2),
        ])] if filtered_candidate else []
        return PageMatch(candidates=candidates)

    async def unexpected(*args, **kwargs):
        pytest.fail("无可更新页面且不具备建页资格，不应调用编译 LLM")

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", unexpected)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, [CHUNK], WikiConfig(_env_file=None)))
    assert result.action == "skip" and result.knowledge == knowledge
    assert result.related_page_ids == (["p"] if filtered_candidate else [])
    assert "后端预筛" in result.reason


# 模拟页面发布失败的导入流程。
# 验证失败状态仍保存被跳过知识的原始证据。
def test_pipeline_preserves_skipped_source_on_publish_failure(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    from app.ingest import pipeline
    from app.models import CompileResult, Document
    from app.storage import state_store

    # 返回已处理完成的测试文档。
    # 文档包含本例使用的原文片段。
    async def document(*args):
        return Document(**SCOPE.model_dump(), doc_id=CHUNK.doc_id, doc_name="原文", status="COMPLETED", chunks=[CHUNK])

    # 模拟从原文提取两个知识对象。
    # 第二个对象使用另一名称触发跳过分支。
    async def extract(*args, **kwargs):
        return [KNOWLEDGE, KNOWLEDGE.model_copy(update={"name": "相关事实"})]

    # 按知识对象名称返回建页或跳过决策。
    # 跳过结果携带原知识对象以供状态记录。
    async def compile_(scope, item, chunks, config, **kwargs):
        if item.name != KNOWLEDGE.name:
            return CompileResult(action="skip", reason="不单独建页", knowledge=item)
        return CompileResult(action="create", reason="独立主题", knowledge=item, page=page())

    # 为候选页面和关系生成提供空结果替身。
    # 让本用例直接覆盖发布失败。
    async def none_found(*args):
        return []

    # 模拟存储层写入失败。
    # 抛出固定异常供导入流程处理。
    async def write(*args):
        raise RuntimeError("write failed")

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(
        pipeline, "get_wiki_config", lambda: WikiConfig(lint_after_ingest=False, enable_semantic_dedup=False),
    )
    monkeypatch.setattr(pipeline, "get_document", document)
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)
    monkeypatch.setattr(pipeline, "compile_page", compile_)
    monkeypatch.setattr(pipeline, "select_candidate_pages", none_found)
    monkeypatch.setattr(pipeline, "build_relations", none_found)
    monkeypatch.setattr(pipeline, "upsert_page", write)

    # 执行导入并确认写入异常向调用方传出。
    # 读取落盘状态，验证失败标记和跳过项来源。
    async def check():
        with pytest.raises(RuntimeError, match="write failed"):
            await pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id)
        state = await state_store.get_ingest_state(SCOPE, CHUNK.doc_id)
        assert state.status == "failed"
        assert state.skipped[0].knowledge.sources == [CHUNK.source_ref]

    asyncio.run(check())
    summary, = [record.message for record in caplog.records if record.message.startswith("[ingest.result]")]
    assert "status=failed" in summary and "elapsed_min=" in summary and "outcome=error" in summary


@pytest.mark.parametrize("prior_compile_error", [False, True])
def test_pipeline_recompiles_unchanged_source_after_page_deletion(monkeypatch, tmp_path, caplog, prior_compile_error):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    from app.ingest import pipeline
    from app.models import CompileResult, Document, IngestState
    from app.storage import state_store
    from app.utils.hashing import hash_chunks

    saved = page()
    visible = {saved.page_id: saved}

    async def document(*args):
        return Document(**SCOPE.model_dump(), doc_id=CHUNK.doc_id, doc_name="原文",
                        status="COMPLETED", chunks=[CHUNK])

    async def read_pages(scope, page_ids):
        return {page_id: visible[page_id] for page_id in page_ids if page_id in visible}

    async def extract(*args, **kwargs):
        assert not visible or prior_compile_error
        return []

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(enable_semantic_dedup=False))
    monkeypatch.setattr(pipeline, "get_document", document)
    monkeypatch.setattr(pipeline, "batch_read_pages", read_pages)
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def check():
        await state_store.save_ingest_state(IngestState(**SCOPE.model_dump(), doc_id=CHUNK.doc_id,
                                            content_hash=hash_chunks([CHUNK]), status="completed",
                                            page_ids=[saved.page_id]))
        result = await pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id)
        assert result.status == "unchanged" and result.page_ids == [saved.page_id]
        if prior_compile_error:
            previous = await state_store.get_ingest_state(SCOPE, CHUNK.doc_id)
            previous.skipped.append(CompileResult(
                action="skip", reason="编译异常（LLMResponseError），请检查模型输出或重试", knowledge=KNOWLEDGE,
            ))
            await state_store.save_ingest_state(previous)
        else:
            visible.clear()
        result = await pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id)
        assert result.status == "completed"
        assert result.page_ids == ([saved.page_id] if prior_compile_error else [])

    asyncio.run(check())
    summaries = [record.message for record in caplog.records if record.message.startswith("[ingest.result]")]
    assert len(summaries) == 2
    assert "status=unchanged" in summaries[0] and "status=completed" in summaries[1]
    assert all("elapsed_min=" in summary and " min" in summary for summary in summaries)
    assert f"page_titles=[{saved.title}]" in summaries[0] and "page_count=1" in summaries[0]


# 验证关系生成能够使用待发布页面和候选页面。
# 确认关系权重由来源文档计算，缺失证据时校验失败。
def test_graph_uses_current_pages_and_validates_evidence(monkeypatch, caplog):
    from app.ingest import graph

    staged = page()
    candidate = page("candidate", "扩展模块").model_copy(update={"summary": "可接入样例设备"})
    refs = [CHUNK.source_ref, OLD_REF]
    chunks = [CHUNK, Chunk(**OLD_REF.model_dump(), content="扩展模块可接入样例设备。")]

    # 核对关系模型输入里标注的可写页面和相关页面。
    # 构造带两条原文证据的关系响应。
    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        assert payload["writable_pages"] == [{"page_id": "p", "title": "样例设备"}]
        assert payload["related_pages"][0]["page_id"] == candidate.page_id
        assert payload["related_pages"][0]["content"] == candidate.summary
        valid = {
            "from_page_id": "p", "to_page_id": "candidate", "reason": "接口兼容",
            "relation_type": "uses_tool", "important": True, "sources": [ref.model_dump() for ref in refs],
        }
        return {"relations": [
            {**valid, "to_page_id": "unknown"},
            {**valid, "to_page_id": "p"},
            {**valid, "from_page_id": "candidate", "to_page_id": "p", "relation_type": "tool_for"},
            {**valid, "sources": []},
            {**valid, "sources": [SourceRef(kb_id="kb", doc_id="unseen", chunk_id="1").model_dump()]},
            {"from_page_id": "p"},
            valid,
            {**valid, "relation_type": "unregistered_relation"},
            {**valid, "relation_type": "mentioned_with", "important": False},
        ]}

    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    monkeypatch.setattr(graph, "call_llm", llm)
    relations = asyncio.run(graph.build_relations([staged], [candidate], chunks))
    assert len(relations) == 1 and relations[0].weight == 2 and relations[0].relation_type == "uses_tool"
    assert len([record for record in caplog.records if "[ingest.relation_rejected]" in record.message]) == 6
    with pytest.raises(ValueError, match="合法证据"):
        graph.validate_relations(relations, {"p", "candidate"}, {CHUNK.source_ref})


def test_relation_recompile_corrects_direction_and_retires_unjustified_edge(monkeypatch):
    from app.ingest import graph

    company = page("parent", "OpenAI")
    child = page("child", "奥链")
    product = page("model", "模型 M")
    profession = page("profession", "前线部署工程师")
    chunk = CHUNK.model_copy(update={"content": "奥链是 OpenAI 的子公司。OpenAI 开发模型 M，并招聘前线部署工程师。"})
    ref = chunk.source_ref

    def edge(start, end, kind):
        return Relation(from_page_id=start, to_page_id=end, relation_type=kind,
                        reason=chunk.content, sources=[ref], weight=1)

    company = company.model_copy(update={"relations": [
        edge("parent", "child", "subsidiary_of"), edge("parent", "model", "developed"),
        edge("parent", "profession", "participated_in"),
    ]})
    product = product.model_copy(update={"relations": [edge("model", "parent", "developed_by")]})

    async def llm(system, body, **kwargs):
        assert "子公司 → 母公司" in system
        payload = json.loads(body)
        old = {row["relation_type"]: row["review_id"] for row in payload["existing_relations"]}
        return {"relations": [
            {**edge("child", "parent", "subsidiary_of").model_dump(mode="json"), "important": True},
            {**edge("model", "parent", "developed_by").model_dump(mode="json"), "important": True},
        ], "rejected_relations": [
            {"review_id": old["participated_in"], "reason": "职业不是可参与的活动"},
            {"review_id": "unknown", "reason": "未知 ID 不得撤销"},
        ]}

    monkeypatch.setattr(graph, "call_llm", llm)
    rejected = set()
    edges = asyncio.run(graph.build_relations([company], [child, product, profession], [chunk], rejected))
    assert rejected == {("parent", "profession", "participated_in")}
    staged, related = graph.prepare_relation_pages([company], [child, product, profession], edges, rejected)
    assert [(edge.from_page_id, edge.to_page_id, edge.relation_type) for edge in staged[0].relations] == [
        ("parent", "model", "developed"),
    ]
    updated = {page.page_id: page for page in related}
    assert updated["model"].relations == []
    assert updated["child"].relations[0].to_page_id == "parent"
    assert updated["child"].version == child.version + 1
    assert "profession" not in updated


def test_non_independent_fact_routes_to_owner_and_keeps_owner_identity(monkeypatch):
    actor = page("anthropic", "Anthropic").model_copy(update={"page_type": "entity"})
    event_name = "Anthropic 数据中心融资利息分担"
    knowledge = KnowledgeObject(name=event_name, page_type="entity", important=True,
                                independent=False, owner_name="Anthropic", aliases=["融资利息分担"],
                                sources=[CHUNK.source_ref])

    async def match(scope, item, *args):
        assert item.name == "Anthropic" and item.aliases == [] and item.independent
        return PageMatch(exact_page=actor)

    async def llm(system, body, **kwargs):
        assert "一次性融资" in system
        payload = json.loads(body)
        assert payload["knowledge"]["name"] == "Anthropic"
        return {"action": "update", "target_page_id": "anthropic", "reason": "补充主体事实",
                "title": event_name, "content": "# Anthropic\n## 商业合作\n承担融资利息。",
                "facts": [{"statement": "承担融资利息。", "sources": [CHUNK.source_ref.model_dump()]}]}

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge, [CHUNK], WikiConfig()))
    assert result.action == "update" and result.page.title == "Anthropic"
    assert event_name not in result.page.aliases and "融资利息分担" not in result.page.aliases
    assert result.page.facts[0].sources == [CHUNK.source_ref]
    # 缺失归属主体时，重要性也不能让补充事实单独建页。
    result = asyncio.run(compiler.compile_page(SCOPE, knowledge.model_copy(update={"owner_name": None}),
                                               [CHUNK], WikiConfig()))
    assert result.action == "skip" and result.knowledge.sources == [CHUNK.source_ref]


def test_parallel_entity_facts_are_distributed_to_existing_objects():
    from app.ingest.identity import distribute_parallel_entities
    from app.lint.structural import check_parallel_entities
    from app.storage.wiki_store import identity_names, is_constituent_name

    tex = page("tex", "TEx (Token Exchange)").model_copy(update={
        "page_type": "entity", "aliases": ["Token流通服务枢纽"],
    })
    otex = page("otex", "OTEx (Overseas Token Exchange)").model_copy(update={
        "page_type": "entity", "aliases": ["Token流通服务出海枢纽"],
    })
    combined_name = "Token流通服务枢纽 (TEx) 与 出海枢纽 (OTEx)"
    shared = Fact(statement="TEx与OTEx共同构建供给体系。", sources=[CHUNK.source_ref])
    exclusive = Fact(statement="OTEx 面向境外业务。", sources=[CHUNK.source_ref])
    combined = KnowledgeObject(name=combined_name, page_type="entity", aliases=["TEx", "OTEx"],
                               important=True, facts=[shared, exclusive], sources=[CHUNK.source_ref])
    individual = KnowledgeObject(name="TEx", page_type="entity", sources=[CHUNK.source_ref],
                                 summary="TEx 的定义。")
    result = distribute_parallel_entities([combined, individual], [tex, otex])
    by_name = {item.name: item for item in result}
    assert set(by_name) == {tex.title, otex.title}
    assert by_name[tex.title].facts == [shared]
    assert by_name[otex.title].facts == [shared, exclusive]
    assert all(item.aliases == [] and item.sources == [CHUNK.source_ref] for item in result)
    assert all(not item.important for item in result)
    assert is_constituent_name(combined_name, ["TEx"])
    assert "tex" in identity_names(tex.title)
    assert not is_constituent_name(combined_name, [combined_name])
    assert distribute_parallel_entities([combined], [tex]) == [combined]
    historic = page("combined", combined_name).model_copy(update={"page_type": "entity", "aliases": ["TEx", "OTEx"]})
    issue, = check_parallel_entities([tex, otex, historic])
    assert issue.page_id == "combined" and issue.code == "parallel_entities"


def test_graph_reuses_candidates_from_wiki_matching(monkeypatch):
    from app.ingest import graph

    staged = page()
    candidate = page("candidate", "扩展模块")
    monkeypatch.setattr(graph, "get_wiki_config", lambda: WikiConfig(wiki_top_k=1))

    async def read(scope, ids):
        assert scope == SCOPE and ids == [candidate.page_id]
        return {candidate.page_id: candidate}

    monkeypatch.setattr(graph, "batch_read_pages", read)
    assert asyncio.run(graph.select_candidate_pages(SCOPE, [staged], [staged.page_id, candidate.page_id])) == [candidate]


def test_graph_recovers_exact_match_candidates_and_historical_sources(monkeypatch):
    from app.ingest import graph

    staged = page("company", "OpenAI").model_copy(update={"sources": [CHUNK.source_ref]})
    candidate = page("product", "OpenAI o1")
    keyword_candidate = page("keyword", "其他摘要命中").model_copy(update={"sources": []})
    historical = Chunk(**OLD_REF.model_dump(), content="OpenAI 开发了 OpenAI o1。")

    async def search(scope, title, top_k):
        assert scope == SCOPE and title == "OpenAI"
        return [RetrievalResult(page_id=keyword_candidate.page_id, channel="summary_bm25", rank=1, score=2)]

    async def vectors(scope, ids):
        assert scope == SCOPE and ids == [staged.page_id]
        return {staged.page_id: [0.4, 0.6]}

    async def neighbors(scope, vector, exclude_ids, top_k):
        assert scope == SCOPE and vector == [0.4, 0.6] and exclude_ids == {staged.page_id}
        return [
            RetrievalResult(page_id=candidate.page_id, channel="title_dense", rank=1, score=0.801),
            RetrievalResult(page_id="below_threshold", channel="title_dense", rank=2, score=0.79),
        ]

    async def read(scope, ids):
        assert scope == SCOPE and ids == [candidate.page_id, keyword_candidate.page_id]
        return {candidate.page_id: candidate, keyword_candidate.page_id: keyword_candidate}

    async def get_sources(scope, refs):
        assert scope == SCOPE and refs == [OLD_REF]
        return {OLD_REF: historical}

    monkeypatch.setattr(graph, "summary_keyword_search", search)
    monkeypatch.setattr(graph, "read_title_vectors", vectors)
    monkeypatch.setattr(graph, "title_neighbors", neighbors)
    monkeypatch.setattr(graph, "batch_read_pages", read)
    monkeypatch.setattr(graph, "get_sources", get_sources)

    async def check():
        nearby = {}
        related = await graph.select_candidate_pages(SCOPE, [staged], [], [staged.page_id], nearby)
        assert related == [candidate, keyword_candidate]
        assert nearby == {("company", "product"): 0.801}
        chunks = await graph.collect_relation_evidence(SCOPE, [staged], related, [CHUNK])
        assert chunks == [CHUNK, historical]

    asyncio.run(check())


def test_high_title_review_distinguishes_relationship_and_duplicate_and_retries_omission(monkeypatch):
    from app.ingest import graph

    company = page("company", "OpenAI")
    product = page("product", "OpenAI o1")
    duplicate = page("duplicate", "Open AI")
    chunk = CHUNK.model_copy(update={"content": "Open AI 是 OpenAI 的另一种写法。OpenAI 开发了 OpenAI o1。"})
    ref = chunk.source_ref.model_dump()
    attempts = []

    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        pairs = {(row["page_id"], row["related_page_id"]) for row in payload["similar_titles"]}
        attempts.append(pairs)
        if len(attempts) == 1:
            assert pairs == {("company", "product"), ("company", "duplicate")}
            return {"relations": [{"from_page_id": "company", "to_page_id": "product",
                                   "relation_type": "developed", "reason": "开发模型", "important": True,
                                   "sources": [ref]}], "title_reviews": [
                                       {"page_id": "company", "related_page_id": "product", "decision": "related",
                                        "reason": "机构和模型是两个实体", "sources": [ref]},
                                   ]}
        assert pairs == {("company", "duplicate")}
        assert {item["page_id"] for item in payload["related_pages"]} == {"duplicate"}
        assert "本轮仅复核" in system
        return {"relations": [], "title_reviews": [
            {"page_id": "company", "related_page_id": "duplicate", "decision": "duplicate",
             "primary_page_id": "company", "reason": "同一机构的两种写法", "sources": [ref]},
        ]}

    monkeypatch.setattr(graph, "call_llm", llm)
    issues = []
    relations = asyncio.run(graph.build_relations([company], [product, duplicate], [chunk], set(),
                           {("company", "product"): 0.801, ("company", "duplicate"): 0.95}, issues))
    assert len(attempts) == 2
    assert [(edge.from_page_id, edge.to_page_id, edge.relation_type) for edge in relations] == [
        ("company", "product", "developed"),
    ]
    issue, = issues
    assert issue.code == "duplicate" and issue.related_page_id == "duplicate"
    assert issue.suggested_primary_page_id == "company"
    assert issue.merge_proposal.page_versions == {"company": 1, "duplicate": 1}


def test_ingest_saves_title_merge_review_after_publication(monkeypatch):
    from uuid import uuid4

    from app.models import CompileResult, Document, LintIssue, PageMergeProposal
    from app.storage import state_store

    staged = page("company", "OpenAI").model_copy(update={"version": 2})
    duplicate = page("duplicate", "Open AI")

    async def document(*args):
        return Document(**SCOPE.model_dump(), doc_id=CHUNK.doc_id, doc_name="原文",
                        status="COMPLETED", chunks=[CHUNK])

    async def extract(*args, **kwargs):
        return [KNOWLEDGE]

    async def compile_(*args, **kwargs):
        return CompileResult(action="update", reason="同名", knowledge=KNOWLEDGE, page=staged)

    async def select(scope, pages, compiled_ids, lookup_ids, nearby, current_chunks):
        assert lookup_ids == [staged.page_id]
        nearby[staged.page_id, duplicate.page_id] = 0.95
        return [duplicate]

    async def review(pages, related, chunks, rejected, nearby, issues):
        issues.append(LintIssue(code="duplicate", message="同一机构", page_id=staged.page_id,
                                related_page_id=duplicate.page_id, suggested_primary_page_id=staged.page_id,
                                suggestion="同一身份", merge_proposal=PageMergeProposal(
                                    proposal_id=uuid4(), page_versions={staged.page_id: 2, duplicate.page_id: 1},
                                )))
        return []

    async def evidence(*args):
        return [CHUNK]

    published = []

    async def write(scope, page):
        published.append(page.page_id)

    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(_env_file=None, lint_after_ingest=False,
                                                                           enable_semantic_dedup=False))
    monkeypatch.setattr(pipeline, "get_document", document)
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)
    monkeypatch.setattr(pipeline, "compile_page", compile_)
    monkeypatch.setattr(pipeline, "select_candidate_pages", select)
    monkeypatch.setattr(pipeline, "collect_relation_evidence", evidence)
    monkeypatch.setattr(pipeline, "build_relations", review)
    monkeypatch.setattr(pipeline, "upsert_page", write)

    async def check():
        result = await pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id)
        assert published == [staged.page_id]
        assert result.merge_review_report_id is not None
        state = await state_store.get_ingest_state(SCOPE, CHUNK.doc_id)
        assert state.merge_review_report_id == result.merge_review_report_id
        report = await state_store.read_lint_report(SCOPE, result.merge_review_report_id)
        assert report.issues[0].merge_proposal.page_versions == {staged.page_id: 2, duplicate.page_id: 1}

    asyncio.run(check())


def test_disclosure_only_is_skipped_before_retrieval(monkeypatch):
    chunk = CHUNK.model_copy(update={"content": "免责声明\n本公司具备证券投资咨询业务资格。"})
    fact = Fact(statement="本公司具备证券投资咨询业务资格。", sources=[chunk.source_ref])
    obj = KNOWLEDGE.model_copy(update={"important": False, "facts": [fact]})
    def unexpected(*args):
        pytest.fail("免责声明对象不应进入检索")
    monkeypatch.setattr(compiler, "match_page", unexpected)
    result = asyncio.run(compiler.compile_page(SCOPE, obj, [chunk], WikiConfig(min_source_chunks=2)))
    assert result.action == "skip" and result.knowledge == obj
    mixed = obj.model_copy(update={"facts": [fact, fact.model_copy(update={"statement": "公司新增两个营业部。"})]})
    assert not compiler._only_disclosure_evidence(mixed, [chunk])


def test_merge_repeated_knowledge_preserves_sources_and_ambiguous_names():
    from app.ingest.identity import merge_repeated_knowledge

    second = CHUNK.model_copy(update={"chunk_id": "2"})
    third = CHUNK.model_copy(update={"chunk_id": "3"})
    first = KnowledgeObject(name="样例公司", page_type="entity", sources=[CHUNK.source_ref],
                            facts=[Fact(statement="经营游戏", sources=[CHUNK.source_ref])])
    duplicate = first.model_copy(update={"sources": [CHUNK.source_ref, second.source_ref],
                                         "facts": [Fact(statement="经营游戏", sources=[second.source_ref])],
                                         "important": True})
    ambiguous = first.model_copy(update={"sources": [third.source_ref], "facts": []})
    merged, separate = merge_repeated_knowledge([first, duplicate, ambiguous])
    assert merged.sources == [CHUNK.source_ref, second.source_ref]
    assert merged.facts[0].sources == [CHUNK.source_ref, second.source_ref]
    assert merged.important
    assert separate == ambiguous
    published = page("company-1", "样例公司").model_copy(update={"page_type": "entity"})
    assert len(merge_repeated_knowledge([first, ambiguous], [published])) == 1
    second_page = published.model_copy(update={"page_id": "company-2"})
    assert len(merge_repeated_knowledge([first, ambiguous], [published, second_page])) == 2


def test_extract_compact_references_map_to_full_sources_and_retry_unknown_ref(monkeypatch):
    from app.ingest import extractor

    other = CHUNK.model_copy(update={"doc_id": "another-doc"})
    attempts = []

    async def llm(system, prompt, **kwargs):
        records = json.loads(prompt)
        assert [row["ref"] for row in records] == ["r1", "r2"]
        assert [row["chunk_id"] for row in records] == ["1", "1"]
        assert all("doc_id" not in row and "kb_id" not in row for row in records)
        attempts.append(system)
        return {"objects": [{
            "name": "样例设备",
            "sources": ["r1"],
            "facts": [{"statement": "来自第二份文档", "sources": ["r3" if len(attempts) == 1 else "r2"]}],
        }]}

    monkeypatch.setattr(extractor, "call_llm", llm)
    objects = asyncio.run(extractor.extract_knowledge([CHUNK, other], WikiConfig(_env_file=None)))
    assert len(attempts) == 2
    assert objects[0].sources == [CHUNK.source_ref, other.source_ref]
    assert objects[0].facts[0].sources == [other.source_ref]


def test_route_composite_concept_to_parent_preserves_section_and_evidence():
    from app.ingest.identity import route_subject_sections

    parent = KnowledgeObject(name="量子计算", page_type="concept", sources=[OLD_REF], important=True)
    subtopic = KnowledgeObject(name="量子计算与AI融合", page_type="concept", sources=[CHUNK.source_ref],
                               facts=[Fact(statement="AI 辅助量子纠错校准。", sources=[CHUNK.source_ref])])
    independent = KnowledgeObject(name="量子机器学习", page_type="concept", sources=[CHUNK.source_ref])
    combined, kept = route_subject_sections([subtopic, parent, independent], [])
    assert combined.name == "量子计算" and combined.independent
    assert combined.section_hints == ["量子计算与AI融合"]
    assert combined.sources == [OLD_REF, CHUNK.source_ref]
    assert combined.facts == subtopic.facts
    assert kept == independent
    existing = page("quantum", "量子计算")
    routed, = route_subject_sections([subtopic], [existing])
    assert routed.owner_name == "量子计算" and not routed.independent
    ambiguous, = route_subject_sections([subtopic], [existing, existing.model_copy(update={"page_id": "other"})])
    assert not ambiguous.independent and ambiguous.owner_name is None
    assert ambiguous.facts == subtopic.facts


def test_category_peer_is_recalled_from_source_and_classification_prioritized(monkeypatch):
    from app.ingest import graph

    valorant = page("valorant", "无畏契约").model_copy(update={"page_type": "entity"})
    delta = page("delta", "三角洲行动").model_copy(update={"page_type": "entity"})
    unrelated = page("other", "其他游戏").model_copy(update={"page_type": "entity"})
    generic = CHUNK.model_copy(update={"content": "《无畏契约》和《三角洲行动》在本报告中出现。"})
    category = CHUNK.model_copy(update={"chunk_id": "39",
        "content": "165帧已经成为《和平精英》、《三角洲行动》、《无畏契约》主流竞技射击类手游的性能标杆。"})

    async def names(scope):
        assert scope == SCOPE
        return {"三角洲行动": "delta", "其他游戏": "other"}

    async def read(scope, ids):
        assert ids == ["delta"]
        return {"delta": delta}

    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        assert payload["chunks"][0]["chunk_id"] == "39"
        assert "同一具体产品类别" in system
        return {"relations": [{
            "from_page_id": "valorant", "to_page_id": "delta", "relation_type": "same_category",
            "important": True, "reason": "原文明示两者为主流竞技射击类手游",
            "sources": [category.source_ref.model_dump()],
        }]}

    monkeypatch.setattr(graph, "page_entity_names", names)
    monkeypatch.setattr(graph, "batch_read_pages", read)
    monkeypatch.setattr(graph, "call_llm", llm)
    async def check():
        candidates = await graph.select_candidate_pages(SCOPE, [valorant], current_chunks=[generic, category])
        assert candidates == [delta] and unrelated not in candidates
        edges = await graph.build_relations([valorant], candidates, [generic, category])
        assert len(edges) == 1 and edges[0].relation_type == "same_category"
        assert {edges[0].from_page_id, edges[0].to_page_id} == {"valorant", "delta"}
        assert edges[0].sources == [category.source_ref]

    asyncio.run(check())


@pytest.mark.parametrize("error", [False, True])
def test_empty_compilation_distinguishes_errors_from_skips(monkeypatch, tmp_path, error):
    from app.models import CompileResult, Document
    from app.storage import state_store

    async def document(*args):
        return Document(**SCOPE.model_dump(), doc_id=CHUNK.doc_id, doc_name="原文", status="COMPLETED", chunks=[CHUNK])

    async def extract(*args, **kwargs):
        return [KNOWLEDGE, KNOWLEDGE.model_copy(update={"name": "相关事实"})]

    async def compile_one(scope, item, *args, **kwargs):
        if error and item.name == KNOWLEDGE.name:
            raise RuntimeError("compile failed")
        return CompileResult(action="skip", reason="证据不足", knowledge=item)

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(enable_semantic_dedup=False))
    monkeypatch.setattr(pipeline, "get_document", document)
    monkeypatch.setattr(pipeline, "schedule_profile", lambda doc: None)
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)
    monkeypatch.setattr(pipeline, "compile_page", compile_one)
    task = pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id)
    if error:
        with pytest.raises(RuntimeError, match="compile failed"):
            asyncio.run(task)
    else:
        assert asyncio.run(task).status == "completed"
    state = asyncio.run(state_store.get_ingest_state(SCOPE, CHUNK.doc_id))
    assert state.status == ("failed" if error else "completed")
    assert len(state.skipped) == 2


def test_document_outlook_routes_to_extracted_author():
    from app.ingest.identity import route_document_topics, route_subject_sections
    from app.models import Fact

    author = KNOWLEDGE.model_copy(update={"name": "庞亚平", "page_type": "entity", "subtype": "人物"})
    fact = Fact(statement="庞亚平预计市场震荡修复。", sources=[CHUNK.source_ref])
    topic = KNOWLEDGE.model_copy(update={"name": "2026年12月市场展望", "facts": [fact], "subtype": "其他概念"})
    law = KNOWLEDGE.model_copy(update={"name": "中华人民共和国公司法"})
    title = "易方达基金庞亚平：2026年12月市场展望.pdf"
    routed = route_document_topics([author, topic, law], title)
    assert routed[1].owner_name == author.name
    merged = route_subject_sections(routed, [])
    assert len(merged) == 2
    assert merged[0].facts == [fact]
    assert merged[0].section_hints == [topic.name]
    assert merged[1] == law
    unmatched = route_document_topics([topic], title)[0]
    assert not unmatched.independent and unmatched.owner_name is None
    assert unmatched.facts == [fact]


def test_extraction_document_metadata_in_user_message(monkeypatch):
    from app.ingest import extractor

    async def llm(system, prompt, **kwargs):
        metadata, records = prompt.split("\n", 1)
        assert json.loads(metadata) == {"document_name": "市场展望.pdf", "document_type": "研报"}
        assert json.loads(records)[0]["content"] == CHUNK.content
        assert "市场展望.pdf" not in system
        return {"objects": []}

    monkeypatch.setattr(extractor, "call_llm", llm)
    asyncio.run(extractor.extract_knowledge(
        [CHUNK], WikiConfig(), document_name="市场展望.pdf", document_type="研报",
    ))


def test_ingest_ranks_before_compiling_default_new_page_limit(monkeypatch):
    from app.models import CompileResult, Document
    from app.utils.performance import read_performance

    objects = [KNOWLEDGE.model_copy(update={"name": f"设备{i}"}) for i in range(26)]
    objects[-1].facts = [Fact(statement="最后出现的关键事实", sources=[CHUNK.source_ref])]
    published = []
    matched = []
    compiled = []

    async def document(*args):
        return Document(**SCOPE.model_dump(), doc_id=CHUNK.doc_id, doc_name="原文",
                        status="COMPLETED", chunks=[CHUNK])

    async def extract(*args, **kwargs):
        return [*objects, objects[0]]

    async def match(scope, knowledge, *args):
        matched.append(knowledge.name)
        return PageMatch()

    async def llm(system, prompt, **kwargs):
        name = json.loads(prompt)["knowledge"]["name"]
        compiled.append(name)
        return {"action": "create", "reason": "新建", "content": f"# {name}\n正文。"}

    async def empty(*args):
        return []

    async def publish(scope, pages):
        published.extend(p.page_id for p in pages)

    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(
        _env_file=None, lint_after_ingest=False, enable_semantic_dedup=False))
    monkeypatch.setattr(pipeline, "get_document", document)
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)
    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    monkeypatch.setattr(pipeline, "select_candidate_pages", empty)
    monkeypatch.setattr(pipeline, "collect_relation_evidence", empty)
    monkeypatch.setattr(pipeline, "build_relations", empty)
    monkeypatch.setattr(pipeline, "upsert_pages", publish)

    result = asyncio.run(pipeline.ingest(SCOPE.user_id, SCOPE.kb_id, CHUNK.doc_id))
    assert len(matched) == 26
    assert len(compiled) == len(published) == 25
    assert compiled[0] == "设备25"
    assert published == result.page_ids
    metrics = next(row for row in read_performance(SCOPE) if row["operation"] == "compile")
    assert metrics["extracted_object_count"] == 27
    assert metrics["organized_object_count"] == 26
    assert metrics["new_candidate_count"] == 26
    assert metrics["selected_candidate_count"] == metrics["created_page_count"] == 25
    assert metrics["updated_page_count"] == 0


def test_dynamic_budget_is_conservative():
    from app.ingest.ranking import adaptive_count

    assert adaptive_count([], 20) == 0
    assert adaptive_count([1] * 25, 20) == 20
    assert adaptive_count([1] * 4 + [0], 20) == 5
    assert adaptive_count(list(range(15, 0, -1)), 20) == 15
    assert adaptive_count([10] + [1] * 19, 20) == 20
    assert adaptive_count([10] * 13 + [1] * 12, 20) == 13


def test_rank_ties_and_duplicate_evidence():
    from app.ingest.ranking import rank_candidates

    extra = CHUNK.model_copy(update={"chunk_id": "2", "heading_path": ["第二节"]})
    fact = Fact(statement="有证据的事实", sources=KNOWLEDGE.sources)
    repeated = KNOWLEDGE.model_copy(update={"sources": KNOWLEDGE.sources * 4, "facts": [fact] * 3})
    single = KNOWLEDGE.model_copy(update={"facts": [fact]})
    broad = single.model_copy(update={"sources": [CHUNK.source_ref, extra.source_ref], "important": False})
    ranked = rank_candidates({0: repeated, 1: single, 2: broad}, 60)
    assert ranked[0][0] == 2
    assert ranked[1][1] == ranked[2][1] < ranked[0][1]


@pytest.mark.parametrize("fuzzy_action", ["update", "create"])
def test_rank_preserves_updates_and_blocks_unselected_creation(monkeypatch, fuzzy_action):
    objects = [KNOWLEDGE.model_copy(update={"name": name}) for name in ("模糊", "已有", "核心", "次要")]
    objects[2].facts = [Fact(statement="有独立证据", sources=KNOWLEDGE.sources)]
    seen = {}

    async def match(scope, obj, *args):
        if obj.name == "已有":
            return PageMatch(exact_page=page("old", "已有"))
        if obj.name == "模糊":
            return PageMatch(candidates=[CandidatePage(page=page("fuzzy", "相似标题"), hits=[
                RetrievalResult(page_id="fuzzy", channel="title_dense", rank=1, score=0.8)])])
        return PageMatch()

    async def llm(system, body, **kwargs):
        payload = json.loads(body)
        name = payload["knowledge"]["name"]
        seen[name] = payload["can_create"]
        result = {"reason": "明确", "content": "# 条目\n正文。"}
        if name == "已有" or (name == "模糊" and fuzzy_action == "update"):
            return dict(result, action="update", target_page_id="old" if name == "已有" else "fuzzy")
        return dict(result, action="create")

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)

    async def run():
        config = WikiConfig(_env_file=None, max_pages_per_ingest=1, compile_concurrency=2)
        return {obj.name: result.action async for obj, result in
                pipeline._compile_objects(SCOPE, objects, [CHUNK], config, {})}

    assert asyncio.run(run()) == {"已有": "update", "核心": "create", "次要": "skip",
                                  "模糊": "update" if fuzzy_action == "update" else "skip"}
    assert seen == {"已有": False, "核心": True, "模糊": False}


def test_dynamic_ranking_skips_weak_tail_before_llm(monkeypatch):
    objects = [KNOWLEDGE.model_copy(update={"name": f"设备{i}"}) for i in range(10)]
    for obj in objects[4:]:
        obj.facts = [Fact(statement="有独立证据", sources=obj.sources)]
    compiled = []

    async def match(*args):
        return PageMatch()

    async def llm(system, prompt, **kwargs):
        compiled.append(json.loads(prompt)["knowledge"]["name"])
        return {"action": "create", "reason": "新建", "content": "# 设备\n正文。"}

    async def run():
        config = WikiConfig(_env_file=None, compile_concurrency=3)
        return [result async for _, result in pipeline._compile_objects(SCOPE, objects, [CHUNK], config, {})]

    monkeypatch.setattr(compiler, "match_page", match)
    monkeypatch.setattr(compiler, "call_llm", llm)
    results = asyncio.run(run())
    assert sorted(compiled) == [obj.name for obj in objects[4:]]
    assert sum(r.action == "skip" and "本篇选取前 6" in r.reason for r in results) == 4


def test_rank_summary_prefers_unambiguous_mentions_and_ignores_headings():
    from app.ingest.ranking import rank_candidates

    a = KNOWLEDGE.model_copy(update={"name": "Alpha", "aliases": ["共享", "ABC"]})
    b = KNOWLEDGE.model_copy(update={"name": "Beta", "aliases": ["共享", "贝塔"]})
    candidates = {0: a, 1: b}
    assert rank_candidates(candidates, 60, summary="共享 ABCD") == [(0, 0.), (1, 0.)]
    assert rank_candidates(candidates, 60, summary="贝塔")[0][0] == 1
    assert rank_candidates(candidates, 60, summary="abc")[0][0] == 0


def test_fact_graph_is_undirected_and_uses_updates_as_context():
    from app.ingest.ranking import rank_candidates

    def obj(name, statement):
        return KNOWLEDGE.model_copy(update={"name": name, "facts": [Fact(statement=statement, sources=KNOWLEDGE.sources)]})

    a = obj("甲方", "甲方研究乙方和丙方。")
    b = obj("乙方", "乙方独立研究。")
    c = obj("丙方", "丙方独立研究。")
    ranked = rank_candidates({3: b, 7: a}, 60, context={11: c})
    assert ranked[0][0] == 7 and ranked[0][1] > ranked[1][1] and len(ranked) == 2
    assert ranked == rank_candidates({3: obj("乙方", "甲方与甲方。"), 7: a}, 60, context={11: c})


def test_evidence_counts_as_one_vote_against_topic():
    from app.ingest.ranking import rank_candidates

    extra = CHUNK.model_copy(update={"chunk_id": "2"})
    a = KNOWLEDGE.model_copy(update={"name": "对象甲", "sources": [CHUNK.source_ref, extra.source_ref],
                                    "facts": [Fact(statement="额外事实", sources=KNOWLEDGE.sources)]})
    b = KNOWLEDGE.model_copy(update={"name": "对象乙"})
    ranked = rank_candidates({0: a, 1: b}, 60, summary="重点介绍对象乙")
    assert ranked[0][1] == ranked[1][1] > 0


@pytest.mark.parametrize("name,baseline", [("extract.md", 15114), ("compile.md", 9427)])
@pytest.mark.parametrize("granularity", ["standard", "focused", "exhaustive"])
def test_prompt_compaction_preserves_evidence_budget(monkeypatch, name, baseline, granularity):
    from app.utils import prompt_loader

    system, reserve = prompt_loader.ingest_prompt(name, granularity)
    suffix = "\n" + prompt_loader.load_prompt(f"granularity/{granularity}.md")
    assert system == prompt_loader.load_prompt(name) + suffix
    assert reserve == max(baseline + len(suffix.encode()), len(system.encode()))
    monkeypatch.setattr(prompt_loader, "load_prompt", lambda path: "长" * baseline if path == name else "粒度")
    longer, reserve = prompt_loader.ingest_prompt(name, granularity)
    assert reserve == len(longer.encode())


@pytest.mark.parametrize("broken", ["# 设备\n\n企业（简称", "# 设备", "# 设备\n\n由模块组成。"])
@pytest.mark.parametrize("repair", [True, False])
def test_incomplete_page_has_one_repair(monkeypatch, broken, repair):
    facts = [Fact(statement=s, sources=[CHUNK.source_ref]) for s in ("包含模块。", "支持扩展。")]
    obj = KNOWLEDGE.model_copy(update={"facts": facts})
    prompts = []

    async def llm(system, prompt, **kwargs):
        prompts.append(json.loads(prompt))
        fixed = repair and len(prompts) == 2
        return dict(action="create", title=obj.name, reason="有证据", content="设备包含模块且支持扩展。" if fixed else broken,
                    facts=[f.model_dump() for f in facts] if fixed else [])

    monkeypatch.setattr(compiler, "call_llm", llm)
    job = compiler.resolve_page_match(obj, [CHUNK], PageMatch(), WikiConfig(_env_file=None))
    if repair:
        assert asyncio.run(job)[0].facts == facts
    else:
        with pytest.raises(compiler.LLMResponseError, match="重试后"):
            asyncio.run(job)
    assert len(prompts) == 2 and prompts[1]["format_retry"] and prompts[1]["repair"]
    assert prompts[0]["chunks"] == prompts[1]["chunks"]


def test_short_complete_page_no_extra_call(monkeypatch):
    from unittest.mock import AsyncMock
    llm = AsyncMock(return_value=dict(action="create", reason="证据充分", title="设备", content="# 设备\n\n用于测试。"))
    monkeypatch.setattr(compiler, "call_llm", llm)
    asyncio.run(compiler.resolve_page_match(KNOWLEDGE, [CHUNK], PageMatch(), WikiConfig(_env_file=None)))
    llm.assert_awaited_once()
