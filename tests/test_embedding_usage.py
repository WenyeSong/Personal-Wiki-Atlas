"""验证单任务向量用量、跨服务传递以及旧记录展示。"""
import asyncio
import json
from functools import partial

import httpx

from app import main
from app.clients import embedding_client, knowledge_client
from app.config import Settings
from app.models import Scope
from app.storage import state_store
from app.utils import embedding_usage, performance
from app.page_browser.browser import render_embedding_usage
from mock_service.main import app as mock_app
from mock_service.routes import rag


SCOPE = Scope(user_id="user001", kb_id="kb001")


def test_embedding_counts_batches_retries_and_incomplete(monkeypatch, tmp_path):
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    settings = Settings(_env_file=None, embedding_backend="api", embedding_dim=1,
                        embedding_model="test", embedding_base_url="https://embed.example", embedding_batch_size=1)
    monkeypatch.setattr(embedding_client, "get_settings", lambda: settings)
    responses = iter([None, {"total_tokens": 12, "prompt_tokens": 12}, {"prompt_tokens": 3},
                      {"input_tokens": 4}, {}, {"total_tokens": -1}])

    def respond(request):
        usage = next(responses)
        if usage is None:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(200, json={"usage": usage, "data": [{"index": 0, "embedding": [1.0]}]})

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    with performance.performance_run(SCOPE, "compile"):
        asyncio.run(embedding_client.batch_embed(["a", "b", "c", "d", "e"]))
    row, = performance.read_performance(SCOPE)
    assert row["embedding"]["local"] == dict(tokens=19, calls=1, texts=5, requests=6, batches=5, missing=2)
    assert row["tokens"]["prompt_tokens"] is None
    html = render_embedding_usage(SCOPE, [row], {}).body.decode()
    assert "≥ 19" in html and "完整上报 0 / 1" in html


def test_upstream_embedding_attribution_isolated(monkeypatch):
    monkeypatch.setattr(rag.repository, "has_knowledge_base", lambda _: True)

    async def search(scope, question, *args, **kwargs):
        await asyncio.sleep(0)
        performance.record_timing("embedding.batch", 0, 1, {"usage": {"total_tokens": int(question)}})
        performance.record_timing("embedding.encode", 0, 1, {"items": 1})
        return []

    monkeypatch.setattr(rag, "hybrid_search", search)

    async def task(n):
        with embedding_usage.capture_embeddings() as usage:
            performance.record_timing("embedding.batch", 0, 1, {"usage": {"total_tokens": 5}})
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app)) as client:
                await knowledge_client._post_json("http://mock", "/api/kb/document/chunks/query.json", {
                    "userId": SCOPE.user_id, "kbIds": [SCOPE.kb_id], "query": str(n),
                }, client=client)
            assert usage["local"]["tokens"] == 5
            assert usage["upstream"]["tokens"] == n and usage["upstream"]["calls"] == 1
            assert usage["unknown_responses"] == 0

    async def check():
        await asyncio.gather(task(10), task(31))

    asyncio.run(check())


def test_embedding_page_scope_filters_legacy_and_missing(monkeypatch):
    async def authorized(scope):
        return None

    monkeypatch.setattr(main, "get_kb_config", authorized)
    with embedding_usage.capture_embeddings() as usage:
        embedding_usage.merge_retrieval_usage(json.dumps(dict(usage["local"], tokens=12, calls=1, requests=1)))
    with embedding_usage.capture_embeddings() as partial_usage:
        for header in (None, "invalid", '{"tokens": -123}'):
            embedding_usage.merge_retrieval_usage(header)
        assert partial_usage["unknown_responses"] == 3
    query = dict(operation="query", started_at="2026-01-01T01:00:00+00:00", status="completed", embedding=usage)
    rows = [query, dict(query, embedding=partial_usage), dict(query, status="failed"),
            dict(operation="compile", started_at=query["started_at"], status="completed", doc_name="old.pdf",
                 stages={"embedding.encode": {"calls": 3, "seconds": 1.25}})]
    monkeypatch.setattr(main, "read_performance", lambda scope: rows if scope == SCOPE else [])

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            params = {"kbId": SCOPE.kb_id, "userId": SCOPE.user_id}
            url = "/wiki/performance/embedding"
            page = await client.get(url, params=params)
            assert page.status_code == 200 and "old.pdf" in page.text and "1.25 s" in page.text
            assert "完整上报 1 / 2" in page.text and "上游未上报" in page.text and "12.0" in page.text
            assert "old.pdf" not in (await client.get(url, params=dict(params, operation="query"))).text
            assert "old.pdf" not in (await client.get(url, params=dict(params, kbId="kb002"))).text

    asyncio.run(check())


def test_chat_embedding_record_uses_existing_question_without_copying_text(monkeypatch, tmp_path):
    from uuid import uuid4
    from app.query import chat, pipeline
    from app.models import QueryResponse

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path / "chat")
    question = "测试 <实体> 的来源"
    job_id = str(uuid4())

    async def fake_query(scope, text):
        assert text == question
        performance.record_timing("embedding.encode", 0, 1, {"items": 2})
        performance.record_timing("embedding.batch", 0, 1, {"usage": {"total_tokens": 123}})
        return QueryResponse(answer="结果", pages=[], sources=[])

    monkeypatch.setattr(pipeline, "_query", fake_query)
    chat._insert(SCOPE, job_id, question)
    asyncio.run(chat._run(SCOPE, job_id, question, pipeline.query))
    row, = performance.read_performance(SCOPE)
    assert row["turn_id"] == job_id and question not in str(row)
    labels = chat.question_labels(SCOPE, [job_id])
    html = render_embedding_usage(SCOPE, [row], labels).body.decode()
    assert "测试 &lt;实体&gt; 的来源" in html and "123.0" in html
    assert not chat.question_labels(Scope(user_id="other", kb_id=SCOPE.kb_id), [job_id])
