"""验证问答接口的参数校验、证据筛选、原文检索和引用回查，并核对服务公开的路由。"""

import asyncio

import httpx
import pytest

from app.main import app
from app.models import Chunk, Document, Scope, WikiPage
from app.query.evidence import prepare_answer_context
from app.retrieval.source import rank_source_chunks
from app.utils.prompt_context import context_json


def test_answer_budget_keeps_later_relevant_sections_and_source_chunks():
    scope = Scope(user_id="user001", kb_id="kb001")
    chunks = [Chunk(kb_id=scope.kb_id, doc_id="doc004", chunk_id=str(index), content=content)
              for index, content in enumerate([
                  "星河实习生入职应提交材料。" * 65,
                  "星河实习生入职应提交材料。" * 45 + "着装要求为周一至周四穿正装，周五可穿休闲装。",
              ], 1)]
    text = "# 星河实习通知\n\n## 入职\n\n" + chunks[0].content + "\n\n## 着装规范\n\n周一至周四穿正装，周五可穿休闲装。"
    page = WikiPage(**scope.model_dump(), page_id="page", title="实习通知", normalized_name="实习通知",
                    page_type="concept", content=text, sources=[chunk.source_ref for chunk in chunks])
    question = "星河的实习生着装"

    document = Document(**scope.model_dump(), doc_id="doc004", doc_name="实习通知", status="COMPLETED", chunks=chunks)
    ranked = rank_source_chunks(scope, question, [document], 2)
    assert [chunk.chunk_id for chunk in ranked] == ["2", "1"]
    context = prepare_answer_context([page], ranked, 1500, question=question)

    assert len(context_json(context).encode()) <= 1500
    assert "## 着装规范" in context["pages"][0]["content"]
    assert "周五可穿休闲装" in context["pages"][0]["content"]
    assert context["chunks"][0]["chunk_id"] == "2"
    assert "周一至周四穿正装" in context["chunks"][0]["content"]


def test_local_hybrid_source_recovers_semantic_chunk_and_reuses_scoped_vectors(monkeypatch):
    from collections import OrderedDict

    from app.config import Settings
    from app.retrieval import source

    scope = Scope(user_id="user001", kb_id="kb001")
    query = "着装"
    snippets = ["着装规定", "周一至周四穿正装", "无关事项"]
    chunks = [Chunk(kb_id=scope.kb_id, doc_id="doc", chunk_id=str(i), content=snippet)
              for i, snippet in enumerate(snippets, 1)]
    document = Document(**scope.model_dump(), doc_id="doc", doc_name="通知", status="COMPLETED", chunks=chunks)
    unauthorized = document.model_copy(update={"user_id": "other"})
    vectors = dict(zip([query, *snippets], [[1, 0], [0.9, 0.1], [1, 0], [-1, 0]], strict=True))
    calls = []

    async def embed(texts):
        calls.append(texts)
        return [vectors[text] for text in texts]

    async def load_documents(authorized):
        assert authorized == scope
        return [document, unauthorized]

    monkeypatch.setattr(source, "_read_documents", load_documents)
    monkeypatch.setattr(source, "_vectors", OrderedDict())
    monkeypatch.setattr(source, "batch_embed", embed)
    settings = Settings(_env_file=None, embedding_backend="api", embedding_dim=2)
    monkeypatch.setattr(source, "get_settings", lambda: settings)
    for _ in range(2):
        results = asyncio.run(source.search_chunks_by_keyword_and_vector(scope, query, 3))
        assert [chunk.chunk_id for chunk in results] == ["1", "2"]
    assert calls == [[query, *snippets], [query]]


# 检查 Wiki 服务公开的三个 HTTP 入口。
# 确认缺少必需访问范围的问答请求返回校验错误。
def test_openapi_and_required_scope():
    # 在应用生命周期内通过 ASGI 客户端调用接口。
    # 断言 OpenAPI 路径及缺少范围时的状态码。
    async def check():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://wiki") as client:
                paths = (await client.get("/openapi.json")).json()["paths"]
                assert set(paths) == {
                    "/wiki/ingest", "/wiki/ingest/status", "/wiki/query", "/wiki/lint", "/wiki/pages",
                    "/wiki/pages/{page_id}", "/wiki/pages/{page_id}/download", "/wiki/pages/{page_id}/references",
                    "/wiki/pages/{page_id}/sources/{doc_id}/{chunk_id}",
                    "/wiki/pages/{page_id}/sources/{doc_id}",
                    "/wiki/documents", "/wiki/documents/{doc_id}", "/wiki/documents/{doc_id}/reparse", "/wiki/documents/{doc_id}/chunks/{chunk_id}",
                    "/wiki/documents/{doc_id}/chunks/{chunk_id}/preview.png", "/wiki/documents/{doc_id}/profile",
                    "/wiki/chat/jobs", "/wiki/chat/history",
                    "/wiki/workspace", "/wiki/workspace/progress", "/wiki/chat", "/wiki/performance", "/wiki/performance/embedding", "/wiki/documents/{doc_id}/view", "/wiki/documents/{doc_id}/download",
                    "/wiki/lint/merge", "/wiki/lint/reports/{report_id}", "/wiki/graph", "/wiki/graph/data", "/wiki/industry/data",
                }
                response = await client.post("/wiki/query", json={"query": "胡桃"})
                assert response.status_code == 422

    asyncio.run(check())


# 用模拟 HTTP 召回测试问答对原文的回查。
# 验证回答、统计记录及上游路径。
@pytest.mark.parametrize("citation_mode", ["initial", "recover", "unavailable", "invalid", "mixed"])
def test_query_mock_recall_checks_original_reference_and_records_counts(monkeypatch, tmp_path, caplog, citation_mode):
    import json
    from functools import partial

    from app.clients import knowledge_client
    from app.models import RetrievalResult, Scope
    from app.query import pipeline, retriever
    from app.storage import state_store
    from app.utils.logger import logger
    from app.wiki_config import WikiConfig
    from mock_service.main import app as mock_app

    scope = Scope(user_id="user001", kb_id="kb001")
    request_paths = []
    transport = httpx.ASGITransport(app=mock_app)
    wiki_client = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=app), base_url="http://wiki")
    caplog.set_level("INFO", logger=logger.name)

    # 记录 HTTP 客户端每次发送请求的路径。
    # 供测试验证检索和引用回查的调用顺序。
    async def audit(request):
        request_paths.append(request.url.path)

    client = partial(httpx.AsyncClient, transport=transport, event_hooks={"request": [audit]})
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", client)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: WikiConfig(
        source_search_backend="local", source_top_k=1, query_input_max_bytes=48000,
        query_llm_model="glm-5.3", query_llm_reasoning_effort="high",
    ))
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    # 模拟 Wiki 检索未读到正文但存在一条关键词命中。
    # 在返回替身结果前确认调用使用预期范围。
    async def wiki(authorized, question, config):
        assert authorized == scope
        return [RetrievalResult(page_id="matched", channel="rrf", rank=1, score=0.016)], [
            RetrievalResult(page_id="matched", channel="bm25", rank=1, score=5),
        ]

    async def read_pages(authorized, page_ids):
        assert authorized == scope and page_ids == ["matched"]
        return {}

    # 检查模型输入的问题和召回片段正文。
    # 返回带固定原文引用的测试答案。
    reference = {"kb_id": "kb001", "doc_id": "doc002", "chunk_id": "1"}
    answer_text = (
        "## 特殊料理\n\n- 胡桃的特殊料理是**幽幽大行军**。[kb001:doc002:1]\n"
        "- [kb001:missing:2]\n\n<script>alert(1)</script>"
    )
    calls = []

    async def answer(system, body, **kwargs):
        assert kwargs["model"] == "glm-5.3" and kwargs["reasoning_effort"] == "high"
        context = json.loads(body)
        calls.append(context)
        assert context["question"] == "胡桃的特殊料理是什么？"
        assert "幽幽大行军" in context["chunks"][0]["content"]
        if "answer" in context:
            assert context["answer"] == answer_text
            return {"sources": [reference if citation_mode == "recover" else {**reference, "doc_id": "unavailable"}]}
        if citation_mode in {"invalid", "mixed"}:
            invalid = {**reference, "doc_id": "outside-context"}
            return {"answer": answer_text, "sources": [invalid, reference] if citation_mode == "mixed" else [invalid]}
        return {
            "answer": answer_text,
            "sources": [reference] if citation_mode == "initial" else [],
        }

    monkeypatch.setattr(pipeline, "call_llm", answer)
    monkeypatch.setattr(retriever, "hybrid_search_with_channels", wiki)
    monkeypatch.setattr(retriever, "batch_read_pages", read_pages)

    # 执行问答，核对答案和引用的片段标识。
    # 检查事件统计以及配置、召回和详情接口的请求顺序。
    async def check():
        # 通过 A02/A01 构建本地候选，并回查引用。
        question = "胡桃的特殊料理是什么？"
        async with wiki_client() as client:
            response = await client.post("/wiki/query", json={
                "userId": scope.user_id, "kbId": scope.kb_id, "query": question,
            })
        assert response.status_code == 200
        assert response.json()["answer"] == answer_text
        html = response.json()["answer_html"]
        assert "<h2>特殊料理</h2>" in html and "<strong>幽幽大行军</strong>" in html and "<li>" in html
        assert "[kb001:" not in html and "<script>" not in html
        if citation_mode in {"unavailable", "invalid"}:
            assert "inline-citation" not in html
        else:
            assert 'href="/wiki/pages?userId=user001&amp;kbId=kb001&amp;docId=doc002"' in html
            assert ">原神料理介绍.pdf</a>" in html
        expected_sources = [] if citation_mode in {"unavailable", "invalid"} else [{**reference, "doc_name": "原神料理介绍.pdf"}]
        assert response.json()["sources"] == expected_sources
        assert len(calls) == (1 if citation_mode in {"initial", "mixed"} else 2)
        assert (await state_store.get_document_statistics(scope, "doc002")) == {
            "document_hits": 1, "chunk_hits": 1, "citations": len(expected_sources),
        }
        assert request_paths[:2] == [
            "/api/knowledgecorpus/kbmanage/detail.json",
            "/api/knowledgecorpus/docmanage/list.json",
        ]
        assert set(request_paths[2:]) == {"/api/knowledgecorpus/docmanage/detail.json"}
        trace_id = response.headers["X-Request-ID"]
        events = [record.message for record in caplog.records if record.name == logger.name]
        ranking, = [message for message in events if message.startswith("[query.ranking]")]
        assert "rrf_fusion" in ranking and "page_id=matched, channel=rrf, rank=1" in ranking
        assert "融合 Wiki 排名" in ranking
        request, = [message for message in events if message.startswith("[wiki.request]")]
        context, = [message for message in events if message.startswith("[query.context]")]
        assert "input_budget_bytes=48000" in context
        assert "elapsed_ms=" in request and "status_code=200" in request and "started_at=" in request
        assert "提交知识库问答" in request
        assert f"query={question}" in request and "userId=user001" in request
        assert all(f"request_id={trace_id}" in message for message in events)
        persisted = json.loads(next(tmp_path.glob("*/retrieval/*.json")).read_text())
        assert persisted["request_id"] == trace_id and persisted["hits"][-1]["channel"] == "rrf"
        assert all(question not in message for message in events if message != request)

    asyncio.run(check())


def test_file_lookup_and_scoped_original_download(monkeypatch, tmp_path):
    from functools import partial
    from app.clients import knowledge_client
    from app.storage import state_store
    from app.query import retriever
    from app.models import Scope
    from mock_service.main import app as mock_app
    from mock_service.uploads import stage_upload, process_upload

    scope = Scope(user_id="user001", kb_id="kb001")
    original = "小鹿的研究笔记。\n完整的第二段。".encode()
    path, uploaded = stage_upload(scope, "小鹿.txt", original)
    process_upload(path)
    make_wiki = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=app), base_url="http://wiki")
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient",
                        partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=mock_app)))
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    page = WikiPage(**scope.model_dump(), page_id="genshin", title="原神", normalized_name="原神",
                    page_type="concept", content="原神", summary="游戏介绍")

    async def list_pages(authorized):
        assert authorized == scope
        return [page]

    monkeypatch.setattr(retriever, "list_pages", list_pages)
    async def check():
        async with make_wiki() as client:
            for question in ("原神", "什么是原神？", "目前和原神有关的文件有哪些"):
                res = await client.post("/wiki/query", json={"userId": "user001", "kbId": "kb001", "query": question})
                assert res.status_code == 200
                result = res.json()
                assert result["mode"] == "lookup" and not result["sources"]
                assert [page["page_id"] for page in result["pages"]] == ["genshin"]
                assert {d["doc_id"] for d in result["documents"]} == {"doc001", "doc002"}
                assert all(d["summary"] and d["download_url"] is None for d in result["documents"])
            res = await client.post("/wiki/query", json={"userId": "user001", "kbId": "kb001", "query": "只要原神相关原文"})
            assert res.json()["mode"] == "documents" and not res.json()["pages"]
            assert {d["doc_id"] for d in res.json()["documents"]} == {"doc001", "doc002"}
            res = await client.post("/wiki/query", json={"userId": "user001", "kbId": "kb001", "query": "小鹿"})
            card, = res.json()["documents"]
            assert card["doc_id"] == uploaded.doc_id
            view = await client.get(card["view_url"])
            assert view.status_code == 200 and "完整的第二段。" in view.text
            download = await client.get(card["download_url"])
            assert download.content == original and "attachment;" in download.headers["content-disposition"]
            assert (await client.get(card["download_url"].replace("user001", "user002"))).status_code == 404

    asyncio.run(check())


def test_wiki_object_lookup_uses_names_and_relations_without_embedding(monkeypatch):
    from app.models import Relation
    from app.query import pipeline, retriever

    scope = Scope(user_id="user001", kb_id="kb001")

    def page(page_id, title, **kwargs):
        return WikiPage(**scope.model_dump(), page_id=page_id, title=title, normalized_name=title,
                        content=title, page_type="concept", **kwargs)

    anthropic = page("a", "Anthropic")
    claude = page("c", "Claude", relations=[
        Relation(from_page_id="a", to_page_id="c", relation_type="develops", reason="开发"),
    ])
    other = page("o", "Other", summary="Unrelated")
    mentioned = page("m", "AI 行业", summary="介绍 Anthropic")

    async def list_pages(authorized):
        assert authorized == scope
        return [other, claude, mentioned, anthropic, anthropic.model_copy(update={"user_id": "other"})]

    async def get_kb_config(authorized):
        assert authorized == scope

    async def unexpected(*args):
        pytest.fail("Wiki 对象查找不应调用混合检索、原文检索或回答模型")

    monkeypatch.setattr(retriever, "list_pages", list_pages)
    monkeypatch.setattr(pipeline, "get_kb_config", get_kb_config)
    for name in ("search_wiki", "search_sources", "find_documents", "generate_answer"):
        monkeypatch.setattr(pipeline, name, unexpected)

    for question in ("跟anthropic有关的wiki知识对象", "有哪些跟Anthropic有关的Wiki知识对象",
                     "Anthropic 的 wiki 知识对象"):
        result = asyncio.run(pipeline._query(scope, question))
        assert result.mode == "wiki"
        assert [page.page_id for page in result.pages] == ["a", "c", "m"]
        assert not result.documents and not result.sources


def test_uncached_report_intro_prefers_authors_headline_over_disclaimer():
    from app.query.documents import _document_intro
    from app.models import Chunk, Document
    chunk = Chunk(kb_id="kb001", doc_id="doc", chunk_id="1",
                  content="请务必阅读正文之后的免责条款部分 1 / 7\n[Table_Title] 人形机器\n人产业进展\n[Table_Summary] 报告要点：")
    doc = Document(user_id="u", kb_id="kb001", doc_id="doc", doc_name="研究.pdf", status="COMPLETED", chunks=[chunk])
    assert _document_intro(doc) == "人形机器人产业进展"


def test_lookup_spelling_and_semantic_fallback(monkeypatch):
    from app.models import RetrievalResult
    from app.query import documents, pipeline, retriever

    scope = Scope(user_id="u", kb_id="kb")
    def page(title):
        return WikiPage(**scope.model_dump(), page_id=title, title=title, normalized_name=title.casefold(),
                        content=title, page_type="concept")

    pages = [page("OpenAI"), page("ChatGPT"), page("脑机接口"), page("低分")]
    docs = [Document(**scope.model_dump(), doc_id=p.title, doc_name=p.title + ".pdf",
                     status="COMPLETED", chunks=[]) for p in pages]
    calls = []

    async def search(s, term, top_k):
        calls.append(term)
        if term == "故障测试":
            raise RuntimeError("offline")
        return [RetrievalResult(page_id=name, channel="title_dense", score=score, rank=i)
                for i, (name, score) in enumerate([("其他库", .99), ("脑机接口", .9), ("低分", .4)], 1)]

    async def empty(*args, **kwargs):
        return None

    monkeypatch.setattr(pipeline, "get_kb_config", empty)
    monkeypatch.setattr(documents, "get_profile", empty)
    monkeypatch.setattr(documents, "_read_documents", lambda s: asyncio.sleep(0, result=docs))
    monkeypatch.setattr(retriever, "list_pages", lambda s: asyncio.sleep(0, result=pages))
    monkeypatch.setattr(retriever, "title_dense_search", search)

    for topic in ("openAI和chatpgt", "iopenAI和chatpgt", "OpenAI和ChatGPT", "OpenAI和chatpgt和OpenAI"):
        result = asyncio.run(pipeline._query(scope, "什么是" + topic))
        assert result.mode == "lookup"
        assert [p.title for p in result.pages] == ["OpenAI", "ChatGPT"]
        assert [d.doc_id for d in result.documents] == ["OpenAI", "ChatGPT"]
    assert not calls
    result = asyncio.run(pipeline._query(scope, "神经信号交互是什么？"))
    assert [p.title for p in result.pages] == ["脑机接口"]
    assert [d.doc_id for d in result.documents] == ["脑机接口"]
    result = asyncio.run(pipeline._query(scope, "什么是OpenAI和故障测试"))
    assert [p.title for p in result.pages] == ["OpenAI"]
    assert calls == ["神经信号交互", "故障测试"]
