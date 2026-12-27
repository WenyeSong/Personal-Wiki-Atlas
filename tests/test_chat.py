"""验证问答任务在客户端退出后仍能完成，并检查回答预览、历史分页和中断恢复。"""

import asyncio
from uuid import uuid4

import httpx
import pytest

from app import main
from app.models import QueryResponse, QuerySource, Scope, WikiPage
from app.query import chat


@pytest.fixture(autouse=True)
def local_chat(monkeypatch, tmp_path):
    monkeypatch.setattr(chat, "CHAT_DIR", tmp_path / "chat")

    async def config(scope):
        return {}

    monkeypatch.setattr(main, "get_kb_config", config)


def test_chat_survives_client_exit_and_restores_history(monkeypatch):
    async def check():
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def query(user, kb, question):
            calls.append((user, kb, question))
            started.set()
            await release.wait()
            return QueryResponse(answer="**答案** [kb:d:1]", pages=[
                WikiPage(user_id=user, kb_id=kb, page_id="p", page_type="concept", normalized_name="a",
                         title="示例", summary="摘要", content="整篇正文不应保存")],
                sources=[QuerySource(kb_id=kb, doc_id="d", chunk_id="1", doc_name="研报.pdf")])

        monkeypatch.setattr(main, "query", query)
        scope = dict(userId="u", kbId="kb")
        job_id = str(uuid4())
        body = dict(**scope, query="问题", jobId=job_id)
        transport = httpx.ASGITransport(app=main.app)
        url = "/wiki/chat/history"
        async with main.app.router.lifespan_context(main.app):
            async with httpx.AsyncClient(transport=transport, base_url="http://wiki") as client:
                response = await asyncio.wait_for(client.post("/wiki/chat/jobs", json=body), 2)
                assert response.status_code == 202
                assert response.json()["id"] == job_id
            await asyncio.wait_for(started.wait(), 2)
            async with httpx.AsyncClient(transport=transport, base_url="http://wiki") as client:
                assert (await client.get(url)).status_code == 400
                assert (await client.get(url, params=scope)).json()["turns"][0]["status"] == "running"
                for other in [dict(scope, userId="v"), dict(scope, kbId="other")]:
                    assert not (await client.get(url, params=dict(other, jobId=job_id))).json()["turns"]
                assert (await client.post("/wiki/chat/jobs", json=body)).status_code == 202
                assert (await client.post("/wiki/chat/jobs", json=dict(body, query="不同问题"))).status_code == 409
                release.set()
                await asyncio.gather(*list(chat._tasks))
                assert calls == [("u", "kb", "问题")]
        async with main.app.router.lifespan_context(main.app):
            async with httpx.AsyncClient(transport=transport, base_url="http://wiki") as client:
                response = await client.get(url, params=scope)
                assert response.headers["cache-control"] == "no-store"
                turn, = response.json()["turns"]
                assert turn["status"] == "completed" and turn["question"] == "问题"
                result = turn["result"]
                assert "研报.pdf" in result["answer_html"] and "<strong>答案</strong>" in result["answer_html"]
                assert result["pages"] == [dict(page_id="p", title="示例", summary="摘要")]

    asyncio.run(check())


def test_chat_pagination_and_interruption(monkeypatch):
    monkeypatch.setattr(chat, "PAGE_SIZE", 2)
    scope = Scope(user_id="u", kb_id="kb")

    async def check():
        started = asyncio.Event()

        async def query(user, kb, question):
            if question == "失败":
                raise RuntimeError("internal")
            started.set()
            await asyncio.Event().wait()

        await chat.submit(scope, uuid4(), "失败", query)
        await asyncio.gather(*list(chat._tasks))
        for text in ["二", "三"]:
            started.clear()
            await chat.submit(scope, uuid4(), text, query)
            await started.wait()
        await chat.shutdown()

    asyncio.run(check())
    recent = chat.history(scope, None, None)
    assert [t["question"] for t in recent["turns"]] == ["二", "三"]
    assert {t["status"] for t in recent["turns"]} == {"interrupted"}
    first = chat.history(scope, recent["before"], None)
    assert first["before"] is None and first["turns"][0]["status"] == "failed"


@pytest.mark.parametrize("fail", [False, True])
def test_chat_preview_before_generation(monkeypatch, fail):
    from app.models import Chunk
    from app.query import pipeline

    async def check():
        scope = Scope(user_id="u", kb_id="kb")
        job = uuid4()
        started, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def wiki(*args):
            calls.append("wiki")
            return [WikiPage(**scope.model_dump(), page_id="a", title="芯片", normalized_name="芯片",
                             page_type="concept", summary="摘要", content="完整正文")], []

        async def sources(*args):
            calls.append("sources")
            return [Chunk(kb_id="kb", doc_id="d", chunk_id=str(n), content="片段" * 250,
                          heading_path=["芯片技术"]) for n in (1, 2)]

        async def answer(*args):
            started.set()
            await release.wait()
            if fail:
                raise RuntimeError("generation failed")
            return pipeline.AnswerDraft(answer="最终回答", sources=[])

        async def noop(*args):
            return []

        async def no_citations(*args):
            return [], []

        for name, fn in dict(get_kb_config=noop, search_wiki=wiki, search_sources=sources,
                             record_retrieval_hits=noop, generate_answer=answer,
                             validate_citations=no_citations, _recover_citations=no_citations).items():
            monkeypatch.setattr(pipeline, name, fn)

        async def query(user, kb, question):
            return await pipeline._query(scope, question)

        await chat.submit(scope, job, "如何制造芯片？", query)
        try:
            await asyncio.wait_for(started.wait(), 2)
            turn, = chat.history(scope, None, job)["turns"]
            assert turn["status"] == "running" and turn["result"] is None
            preview = turn["preview"]
            assert preview["pages"] == [{"title": "芯片", "page_id": "a", "summary": "摘要"}]
            doc, = preview["documents"]
            assert doc["chunk_id"] == "1" and len(doc["summary"]) == 240
            chat._update(scope, str(job), "running")
            assert chat.history(scope, None, None)["turns"][0]["preview"] == preview
            assert not chat.history(Scope(user_id="other", kb_id="kb"), None, job)["turns"]
        finally:
            release.set()
            await asyncio.gather(*list(chat._tasks))
        final, = chat.history(scope, None, job)["turns"]
        assert final["preview"] == preview
        assert final["status"] == ("failed" if fail else "completed")
        if not fail:
            assert final["result"]["answer"] == "最终回答"
        assert sorted(calls) == ["sources", "wiki"]

    asyncio.run(check())
