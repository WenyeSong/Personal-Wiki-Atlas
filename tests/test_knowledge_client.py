"""通过 HTTPX ASGI 传输验证知识库客户端与 Mock 服务（A01–A08 / R01–R04 / P01–P03）的接口契约。"""

import asyncio
import json
from functools import partial

import httpx
import pytest

from app.clients import knowledge_client
from app.clients.knowledge_client import KnowledgeConflictError, KnowledgeNotFoundError
from app.config import Settings
from app.ingest import dedup, pipeline
from app.main import app as wiki_app
from app.models import Chunk, Document, IngestState, Scope
from app.storage import state_store
from app.utils.hashing import hash_chunks, hash_text
from app.wiki_config import WikiConfig
from mock_service import repository, retrieval
from mock_service.main import app
from mock_service.routes import pressure


def test_r01_uses_documented_payload_preserves_rank_and_rejects_foreign_kb(monkeypatch):
    from app.query.retriever import search_sources

    scope = Scope(user_id="user001", kb_id="kb001")
    settings = Settings(_env_file=None, rag_base_url="http://rag.example", rag_bearer_token="test-token")
    monkeypatch.setattr(knowledge_client, "get_settings", lambda: settings)
    rows = [
        {"chunkId": "3", "content": "着装要求", "metadata": {"title": "第一章 / 着装规范"}, "doc": {"kbId": "kb001", "docId": "doc004"}},
        {"chunkId": 2, "content": "相关制度", "doc": {"kbId": "kb001", "docId": "doc004"}},
    ]

    def respond(request):
        assert request.url.path == "/api/kb/document/chunks/query.json"
        assert request.headers["Authorization"] == "Bearer test-token"
        assert json.loads(request.content) == {
            "userId": "user001", "kbIds": ["kb001"], "query": "着装", "topN": "10", "chunkType": "all",
        }
        return httpx.Response(200, json={"code": "200", "message": "success", "data": {"total": str(len(rows)), "chunks": rows}})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))

    async def check():
        config = WikiConfig(source_search_backend="rag", source_top_k=10, enable_source_retrieval=True)
        chunks = await search_sources(scope, "着装", config)
        assert [item.chunk_id for item in chunks] == ["3", "2"]
        assert chunks[0].heading_path == ["第一章", "着装规范"]
        assert chunks[0].order == 3 and chunks[1].order == 2
        rows[0]["doc"]["kbId"] = "other"
        with pytest.raises(knowledge_client.KnowledgeError, match="超出当前知识库"):
            await search_sources(scope, "着装", config)

    asyncio.run(check())


def test_r01_and_a03_work_end_to_end_against_mock(monkeypatch):
    settings = Settings(_env_file=None, embedding_backend="mock")
    monkeypatch.setattr(retrieval, "get_settings", lambda: settings)
    monkeypatch.setattr(knowledge_client, "get_settings", lambda: settings)
    transport = httpx.ASGITransport(app=app)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))

    async def check():
        scope = Scope(user_id="user001", kb_id="kb001")
        # 客户端方法直调验证
        r01_chunks = await knowledge_client.recall_chunks_via_r01(scope, "幽幽大行军", 5)
        a03_chunks = await knowledge_client.recall_chunks(scope, "幽幽大行军", 5)
        assert r01_chunks and r01_chunks[0].doc_id == "doc002"
        assert a03_chunks and a03_chunks[0].doc_id == "doc002"

        async with httpx.AsyncClient(transport=transport, base_url="http://mock") as raw_http:
            # R01 契约检查：code="200", data={"total": str, "chunks": [...]}
            r01_res = await raw_http.post("/api/kb/document/chunks/query.json", json={
                "userId": "user001", "kbIds": ["kb001"], "query": "幽幽大行军", "topN": "5", "chunkType": "all",
            })
            r01_body = r01_res.json()
            assert r01_body["code"] == "200" and r01_body["message"] == "success"
            assert isinstance(r01_body["data"]["total"], str)
            assert r01_body["data"]["chunks"][0]["doc"]["docId"] == "doc002"
            assert r01_body["data"]["chunks"][0]["chunkIndex"] == 1

            # A03 契约检查：code="0000", kbConfigs + 无权限库自动剔除 + docs 去重数组
            a03_res = await raw_http.post("/api/knowledgecorpus/retrieval/recall.json", json={
                "userId": "user001",
                "query": "幽幽大行军",
                "topN": "5",
                "kbConfigs": [
                    {"kbId": "kb001", "chunkType": "ALL", "weight": 1.0},
                    {"kbId": "unauthorized_kb", "chunkType": "ALL", "weight": 1.0},
                ],
            })
            a03_body = a03_res.json()
            assert a03_body["code"] == "0000" and a03_body["data"]["total"] >= 1
            assert {d["kbId"] if "kbId" in d else "kb001" for d in a03_body["data"]["docs"]} == {"kb001"}
            assert any(d["docId"] == "doc002" for d in a03_body["data"]["docs"])

    asyncio.run(check())


def test_document_and_list_respect_scope_and_pagination(monkeypatch):
    transport = httpx.ASGITransport(app=app)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))

    async def check():
        scope = Scope(user_id="user001", kb_id="kb001")
        # 上游接口 A01：验证允许访问的文档详情包含分片，且支持 withChunks=False。
        detail_full = await knowledge_client.get_document(scope, "doc001", with_chunks=True)
        detail_meta = await knowledge_client.get_document(scope, "doc001", with_chunks=False)
        assert detail_full.chunks and not detail_meta.chunks and detail_meta.chunk_count == len(detail_full.chunks)

        # 上游接口 A01、R02：先校验文档范围，再读取完整分片（R02 解包 data.chunks）。
        recipe = await knowledge_client.get_document(scope, "doc002")
        assert recipe.chunks and await knowledge_client.get_all_chunks(scope, "doc002") == recipe.chunks

        # 上游接口 A02：验证小 page_size 自动翻页遍历完整列表。
        paged_docs = await knowledge_client.list_documents(scope, page_size=2)
        assert {doc.doc_id for doc in paged_docs} == {
            "doc001", "doc002", "doc004", "doc005", "doc006",
        }
        # 验证 A02 按 docIds 筛选
        filtered = await knowledge_client.list_documents(scope, doc_ids=["doc001", "doc004"])
        assert {doc.doc_id for doc in filtered} == {"doc001", "doc004"}

        # 上游接口 A04：验证存量统计与 config 字段齐备
        kb_info = await knowledge_client.get_kb_config(scope)
        assert kb_info["kbId"] == "kb001" and int(kb_info["docCount"]) == 5 and "embeddingModel" in kb_info["config"]

        # 上游接口 R03 / R04：文档摘要读取与批量读取
        summary = await knowledge_client.get_document_summary(scope, "doc001")
        assert "胡桃" in summary
        summaries = await knowledge_client.batch_get_summaries(scope, ["doc001", "doc002", "missing_doc"])
        assert set(summaries) == {"doc001", "doc002"}

        denied = Scope(user_id="other", kb_id="kb001")
        assert await knowledge_client.list_documents(denied) == []
        with pytest.raises(KnowledgeNotFoundError) as exc:
            await knowledge_client.get_all_chunks(denied, "doc001")
        assert exc.value.code == "DOCUMENT_NOT_FOUND"

    asyncio.run(check())


def test_kb_lifecycle_and_doc_management_operations(monkeypatch, tmp_path):
    from mock_service import uploads

    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)
    transport = httpx.ASGITransport(app=app)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    wiki_client = partial(httpx.AsyncClient, transport=httpx.ASGITransport(app=wiki_app), base_url="http://wiki")

    async def check():
        # 1. 创建个人知识库 -> 修改配置 -> 上传文档 -> 同名冲突拦截 -> 修改元数据 -> 重试 -> 删除库
        created_kb = await knowledge_client.create_kb("wecom_user1", "我的企微知识库")
        scope = Scope(user_id="wecom_user1", kb_id=created_kb["kbId"])
        updated_kb = await knowledge_client.update_kb_config(scope, similarityThreshold="0.35")
        assert updated_kb["config"]["similarityThreshold"] == "0.35"

        doc = await knowledge_client.upload_document(
            scope, "周报.txt", "本周完成了编译层接口对齐。".encode(),
            content_time="2026-12-21 10:00:00", expire_time="2027-12-21 10:00:00",
        )
        assert doc.doc_name == "周报.txt"
        assert doc.expire_time == "2027-12-21 10:00:00"

        # 同名文件上传在客户端抛 KnowledgeConflictError，在 Web 路由返回 409
        with pytest.raises(KnowledgeConflictError):
            await knowledge_client.upload_document(scope, "周报.txt", "重复内容".encode())
        async with wiki_client() as wiki:
            dup_res = await wiki.post(
                "/wiki/documents",
                params={"userId": scope.user_id, "kbId": scope.kb_id},
                files={"file": ("周报.txt", "重复内容".encode())},
            )
            assert dup_res.status_code == 409

        # A07 更新文档名称与过期时间
        renamed = await knowledge_client.update_document(scope, doc.doc_id, {
            "docName": "12月周报.txt", "expireTime": "2028-01-01 00:00:00",
        })
        assert renamed.doc_name == "12月周报.txt" and renamed.expire_time == "2028-01-01 00:00:00"

        # A08 重试接口可正常调用
        retried = await knowledge_client.retry_document(scope, doc.doc_id)
        assert retried is not None and retried.doc_id == doc.doc_id

        # 删库并返回删除文档数
        deleted_count = await knowledge_client.delete_kb(scope)
        assert deleted_count == 1
        with pytest.raises(KnowledgeNotFoundError):
            await knowledge_client.get_kb_config(scope)

    asyncio.run(check())


def test_p01_p02_p03_semantic_dedup_and_probe_contracts(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    scope = Scope(user_id="test-user", kb_id="test-kb")
    settings = Settings(
        _env_file=None, app_env="local", mock_mode=True, enable_pressure=True,
        pressure_api_key="p01-test-key", embedding_backend="mock", embedding_model="test", embedding_dim=3,
    )
    transport = httpx.ASGITransport(app=app)
    client = partial(httpx.AsyncClient, transport=transport)
    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", client)
    monkeypatch.setattr(knowledge_client, "get_settings", lambda: settings)
    monkeypatch.setattr(dedup, "get_settings", lambda: settings)
    monkeypatch.setattr(pressure, "get_settings", lambda: settings)
    monkeypatch.setattr(retrieval, "get_settings", lambda: settings)
    config = WikiConfig(
        _env_file=None, enable_semantic_dedup=True, semantic_dedup_top_k=5,
        semantic_dedup_similarity_threshold=0.85, semantic_dedup_min_coverage=0.8,
    )
    monkeypatch.setattr(dedup, "get_wiki_config", lambda: config)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: config)
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    def document(doc_id, contents, *, user_id=scope.user_id, kb_id=scope.kb_id, status="COMPLETED"):
        return Document(
            doc_id=doc_id, doc_name=doc_id, user_id=user_id, kb_id=kb_id, status=status,
            chunks=[
                Chunk(doc_id=doc_id, kb_id=kb_id, chunk_id=f"{doc_id}-{index}", order=index, content=content)
                for index, content in enumerate(contents)
            ],
        )

    originals = ["启动数据库", "验证连接"]
    paraphrases = ["启动数据服务", "确认连通性"]
    current = document("current", originals)
    monkeypatch.setattr(repository, "load_documents", lambda: [
        current,
        document("duplicate", paraphrases),
        document("partial", [*originals, "权限配置", "备份策略"]),
        document("another-user", originals, user_id="another-user"),
        document("another-kb", originals, kb_id="another-kb"),
        document("pending", originals, status="PENDING"),
    ])
    vectors = {
        "启动数据库": [1, 0, 0], "验证连接": [0, 1, 0],
        "启动数据服务": [0.98, 0.05, 0], "确认连通性": [0.04, 0.98, 0],
        "权限配置": [0, 0, 1], "备份策略": [0, 0, -1],
    }

    async def embed(texts):
        return [vectors[text] for text in texts]

    candidate_batches = []

    async def embed_candidates(texts):
        candidate_batches.append(texts)
        await asyncio.sleep(0)
        return await embed(texts)

    monkeypatch.setattr(retrieval, "batch_embed", embed_candidates)
    monkeypatch.setattr(dedup, "batch_embed", embed)
    extracted = []

    async def extract(batch, config, **kwargs):
        extracted.append(batch)
        return []

    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def check():
        assert (await dedup.detect_duplicate_documents(scope, current, "new-hash", [])).status == "disabled"
        result = await pipeline.ingest(scope.user_id, scope.kb_id, current.doc_id)
        reports = list(tmp_path.glob(f"*/{hash_text(current.doc_id)}.duplicates"))
        assert [json.loads(report.read_text()) for report in reports] == [["duplicate"]]
        assert result.status == "completed" and extracted
        hits = await knowledge_client.raw_search(scope, [1, 0, 0], 2, exclude_doc_id="current")
        assert [hit.chunk.doc_id for hit in hits] == ["partial", "duplicate"]
        assert hits[0].score > hits[1].score >= 0.85
        assert len(candidate_batches) == 1
        batched = await knowledge_client.raw_search_batch(scope, [[1, 0, 0], [0, 1, 0]], 2,
                                                        exclude_doc_id="current")
        singles = [await knowledge_client.raw_search(scope, vector, 2, exclude_doc_id="current")
                   for vector in ([1, 0, 0], [0, 1, 0])]
        for actual, expected in zip(batched, singles, strict=True):
            assert [hit.chunk.source_ref for hit in actual] == [hit.chunk.source_ref for hit in expected]
            assert [hit.score for hit in actual] == pytest.approx([hit.score for hit in expected])
        paraphrases[0] = "启动数据库服务"
        vectors[paraphrases[0]] = [0.98, 0.05, 0]
        await knowledge_client.raw_search(scope, [1, 0, 0], 2, exclude_doc_id="current")
        assert candidate_batches[1:] == [[paraphrases[0]]]

        # P03 encode_sparse + P02 pressure_search 验证
        sparse_vec = await knowledge_client.encode_sparse(scope, "启动数据库")
        assert set(sparse_vec) == {"indices", "values", "dim"} and sparse_vec["indices"]
        p02_chunks = await knowledge_client.pressure_search(scope, "启动数据库", top_k=3)
        assert any(c.doc_id in {"current", "partial"} for c in p02_chunks)

        # P01 入参校验：未授权 403、额外未定义字段 422、维度错误 422、上游限流 503
        documented_payload = {"denseVec": [1.0, 0.0, 0.0], "topN": 5, "collectionName": "kb_chunks"}
        async with client(base_url="http://mock") as http:
            denied = await http.post("/api/pressure/raw_search.json", json=documented_payload)
            assert denied.status_code == 403
            extra_field = await http.post(
                "/api/pressure/raw_search.json",
                json={**documented_payload, "undocumentedField": "bad"},
                headers={"X-Pressure-Key": "p01-test-key"},
            )
            assert extra_field.status_code == 422
            wrong_dim = await http.post(
                "/api/pressure/raw_search.json",
                json={"denseVec": [1.0, 0.0]},
                headers={"X-Pressure-Key": "p01-test-key"},
            )
            assert wrong_dim.status_code == 422

            async def throttled_recall(*args, **kwargs):
                request = httpx.Request("POST", "http://embedding.example/embeddings")
                httpx.Response(429, request=request).raise_for_status()

            monkeypatch.setattr(pressure, "vector_recall", throttled_recall)
            throttled = await http.post(
                "/api/pressure/raw_search.json",
                json=documented_payload,
                headers={"X-Pressure-Key": "p01-test-key"},
            )
            assert throttled.status_code == 503
            assert "Embedding 服务暂时限流" in throttled.json()["detail"]

    asyncio.run(check())
    summaries = [record.message for record in caplog.records if record.message.startswith("[ingest.p01_summary]")]
    assert len(summaries) == 1
    assert "calls=1" in summaries[0] and "mode=batch" in summaries[0] and "candidate_docs=2" in summaries[0]
    assert not any(record.message.startswith("[ingest.p01]") for record in caplog.records)


def test_dedup_bounds_concurrent_p01_calls_and_reuses_client(monkeypatch):
    scope = Scope(user_id="scope-user", kb_id="scope-kb")
    document = Document(**scope.model_dump(), doc_id="d", doc_name="测试", status="COMPLETED", chunks=[
        Chunk(kb_id=scope.kb_id, doc_id="d", chunk_id=str(index), content=str(index)) for index in range(7)
    ])
    monkeypatch.setattr(dedup, "get_wiki_config", lambda: WikiConfig(_env_file=None, semantic_dedup_concurrency=3))
    active = peak = 0
    client_ids = set()
    queried = []

    async def embed(texts):
        return [[float(value), 1.0] for value in texts]

    async def search(authorized, vector, top_k, *, exclude_doc_id, client):
        nonlocal active, peak
        assert authorized == scope and exclude_doc_id == "d"
        client_ids.add(id(client))
        queried.append(vector[0])
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0)
        active -= 1
        return []

    monkeypatch.setattr(dedup, "batch_embed", embed)
    monkeypatch.setattr(dedup, "raw_search", search)
    monkeypatch.setattr(dedup, "get_settings", lambda: Settings(_env_file=None, mock_mode=False))
    assert asyncio.run(dedup.check_semantic_duplicate(scope, document)) == []
    assert peak == 3 and len(client_ids) == 1 and queried == list(range(7))


def test_dedup_fast_paths_and_timeout_allow_ingest_to_continue(monkeypatch, tmp_path):
    scope = Scope(user_id="timeout-user", kb_id="timeout-kb")
    current = Document(**scope.model_dump(), doc_id="current", doc_name="测试", status="COMPLETED", chunks=[
        Chunk(kb_id=scope.kb_id, doc_id="current", chunk_id="1", content="原文"),
    ])
    original = current.model_copy(update={"doc_id": "old", "chunks": [
        current.chunks[0].model_copy(update={"doc_id": "old"}),
    ]})
    fingerprint = hash_chunks(current.chunks)
    history = IngestState(**scope.model_dump(), doc_id="old", status="completed", content_hash=fingerprint)
    config = WikiConfig(_env_file=None, enable_semantic_dedup=True, semantic_dedup_timeout_seconds=0.05)
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    monkeypatch.setattr(dedup, "get_wiki_config", lambda: config)
    monkeypatch.setattr(pipeline, "get_wiki_config", lambda: config)
    events = []

    async def get_document(_, doc_id, **kwargs):
        return current if doc_id == "current" else original

    async def embed(texts):
        return [[1.0] for _ in texts]

    async def stalled_search(*args, **kwargs):
        events.append("started")
        try:
            await asyncio.Event().wait()
        finally:
            events.append("cancelled")

    async def extract(*args, **kwargs):
        events.append("extracted")
        return []

    monkeypatch.setattr(pipeline, "get_document", get_document)
    monkeypatch.setattr(dedup, "get_document", get_document)
    monkeypatch.setattr(dedup, "batch_embed", embed)
    monkeypatch.setattr(dedup, "raw_search", stalled_search)
    monkeypatch.setattr(dedup, "get_settings", lambda: Settings(_env_file=None, mock_mode=False))
    monkeypatch.setattr(pipeline, "extract_knowledge", extract)

    async def check():
        exact = await dedup.detect_duplicate_documents(scope, current, fingerprint, [history], semantic=True)
        assert exact.status == "exact_match" and exact.matches == ["old"] and not events
        # 模拟库里的旧文档正文已经变化，旧哈希不能短路 P01。
        original.chunks[0] = original.chunks[0].model_copy(update={"content": "改过的原文"})
        await state_store.save_ingest_state(history)
        result = await pipeline.ingest(scope.user_id, scope.kb_id, current.doc_id)
        state = await state_store.get_ingest_state(scope, current.doc_id)
        assert result.status == "completed" and state.dedup_status == "timeout"
        assert events == ["started", "cancelled", "extracted"]
        report, = tmp_path.glob("*/*.duplicates")
        assert json.loads(report.read_text()) == []

    asyncio.run(check())


def test_settings_accept_interface_and_local_names(tmp_path, monkeypatch):
    """分别加载两套环境变量，防止开关或服务地址被忽略。"""
    keys = ("AGG_BASE_URL", "USE_MOCK", "DAILY_REPORT_HOUR",
            "AGGREGATOR_BASE_URL", "MOCK_MODE", "SCHEDULER_HOUR")
    for key in (*keys, "PARSING_BASE_URL"):
        monkeypatch.delenv(key, raising=False)
    path = tmp_path / ".env"
    for url, mock, hour in (keys[:3], keys[3:]):
        path.write_text(f"{url}=http://agg\n{mock}=false\n{hour}=7\nPARSING_BASE_URL=http://parser\n")
        settings = Settings(_env_file=path)
        assert settings.aggregator_base_url == "http://agg"
        assert not settings.mock_mode and settings.scheduler_hour == 7
        assert settings.parsing_base_url == "http://parser"


def test_chunk_index_precedes_numeric_id():
    """文档内位置与切块编号不一致时，按上游原文位置还原。"""
    scope = Scope(user_id="u", kb_id="kb")
    for index in (0, "1"):
        chunk = knowledge_client._parse_chunk(
            {"chunkId": "9", "chunkIndex": index, "content": "原文", "doc": {"docId": "d"}}, scope)
        assert chunk.order == int(index) and chunk.chunk_id == "9"


def test_accepted_upload_resolves_only_exact_document(monkeypatch):
    """上游仅返回受理数时，不能把同名旧文档当作新上传结果。"""
    from unittest.mock import AsyncMock

    scope = Scope(user_id="u", kb_id="kb")
    item = {"docName": "报告.pdf", "docUrl": "https://files/new"}
    old = Document(**scope.model_dump(), doc_name=item["docName"], doc_id="old",
                   doc_url="https://files/old", status="COMPLETED")
    new = old.model_copy(update={"doc_id": "new", "doc_url": item["docUrl"]})
    submit = AsyncMock(return_value={"accepted": 1})
    monkeypatch.setattr(knowledge_client, "_mock_request", submit)
    monkeypatch.setattr(knowledge_client, "list_documents", AsyncMock(side_effect=[[old, new], [old]]))
    assert asyncio.run(knowledge_client.upload_documents_by_url(scope, [item])) == [new]
    with pytest.raises(knowledge_client.KnowledgeError, match="已受理"):
        asyncio.run(knowledge_client.upload_documents_by_url(scope, [item]))
    assert submit.await_count == 2
