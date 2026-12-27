"""验证 Wiki Schema、向量复用，以及可选的真实 Milvus 四字段读写。"""

import asyncio
import json
import os
from functools import partial
from uuid import uuid4

import httpx
import pytest
from pymilvus import MilvusClient

from app.clients import embedding_client
from app.clients.milvus_client import close_client
from app.config import Settings, get_settings
from app.models import Relation, Scope, SourceRef, WikiPage
from app.retrieval.dense import dense_search, title_dense_search
from app.retrieval.keyword import content_keyword_search, keyword_search
from app.storage import wiki_store
from app.storage.schema import build_wiki_schema, init_wiki_collection
from app.storage.wiki_store import batch_read_pages, delete_page, find_page_by_name, normalize_name, upsert_page


def test_existing_inverse_edges_are_one_connection_on_both_pages(monkeypatch):
    scope = Scope(user_id="u", kb_id="kb")
    first = SourceRef(kb_id="kb", doc_id="d1", chunk_id="1")
    second = SourceRef(kb_id="kb", doc_id="d2", chunk_id="1")
    company = WikiPage(**scope.model_dump(), page_id="company", title="OpenAI", normalized_name="openai",
                       page_type="entity", content="OpenAI", relations=[
                           Relation(from_page_id="company", to_page_id="model", relation_type="developed",
                                    reason="开发模型", sources=[first], weight=1),
                       ])
    model = WikiPage(**scope.model_dump(), page_id="model", title="模型 M", normalized_name="模型 m",
                     page_type="entity", content="模型 M", relations=[
                         Relation(from_page_id="model", to_page_id="company", relation_type="developed_by",
                                  reason="由 OpenAI 开发", sources=[second], weight=1),
                     ])

    def scan(requested, fields):
        assert requested == scope
        return (page.model_dump(include=set(fields)) for page in (company, model))

    monkeypatch.setattr(wiki_store, "_iterate_pages", scan)
    for page, other_title in [(company, model.title), (model, company.title)]:
        (edge, title), = asyncio.run(wiki_store.list_page_connections(scope, page))
        assert title == other_title
        assert (edge.from_page_id, edge.to_page_id, edge.relation_type) == ("company", "model", "developed")
        assert set(edge.sources) == {first, second} and edge.weight == 2


# 读取 Wiki 的 Milvus Schema 检查字段绑定。
# 确认两套 BM25 输入独立，且标题和综合文本都有稠密向量字段。
def test_schema_has_distinct_bm25_inputs():
    schema = build_wiki_schema(MilvusClient).to_dict()
    functions = {tuple(item["input_field_names"]): item["output_field_names"]
                 for item in schema["functions"]}
    assert functions == {
        ("search_text",): ["bm25_vector"],
        ("content",): ["content_bm25_vector"],
        ("summary_text",): ["summary_bm25_vector"],
    }
    assert {"title_vector", "dense_vector"} <= {item["name"] for item in schema["fields"]}


def test_remote_embedding_splits_batches_and_preserves_input_order(monkeypatch, caplog):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    settings = Settings(
        _env_file=None, embedding_backend="api", embedding_base_url="https://embedding.example/v1",
        embedding_api_key="test", embedding_model="test", embedding_dim=1, embedding_batch_size=20,
    )
    monkeypatch.setattr(embedding_client, "get_settings", lambda: settings)
    batch_sizes = []

    def respond(request):
        inputs = json.loads(request.content)["input"]
        batch_sizes.append(len(inputs))
        return httpx.Response(200, json={"data": [
            {"index": index, "embedding": [float(value)]}
            for index, value in reversed(list(enumerate(inputs)))
        ]})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(embedding_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    vectors = asyncio.run(embedding_client.batch_embed([str(index) for index in range(21)]))
    assert batch_sizes == [20, 1]
    assert vectors == [[float(index)] for index in range(21)]
    summary, = [record.message for record in caplog.records if record.message.startswith("[embedding.encode]")]
    assert "items=21" in summary and "batches=2" in summary
    assert not any(record.message.startswith("[embedding.batch]") for record in caplog.records)


@pytest.mark.parametrize("statuses,retry_after,waits", [
    ([429, 200], "3", [3]),
    ([429, 429, 429], None, [1, 2]),
    ([429], "30", []),
])
def test_remote_embedding_rate_limit_has_bounded_retry(monkeypatch, caplog, statuses, retry_after, waits):
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    settings = Settings(_env_file=None, embedding_backend="api", embedding_base_url="https://embedding.example/v1",
                        embedding_api_key="test", embedding_model="test", embedding_dim=1)
    monkeypatch.setattr(embedding_client, "get_settings", lambda: settings)
    requests = []
    delays = []

    def respond(request):
        status = statuses[len(requests)]
        requests.append(json.loads(request.content)["input"])
        if status == 429:
            headers = {"Retry-After": retry_after} if retry_after else {}
            headers["X-DashScope-Request-Id"] = "test-embedding-request"
            return httpx.Response(429, headers=headers, json={"error": {
                "code": "Throttling.RateQuota", "type": "rate_limit", "message": "含业务原文的完整错误消息",
            }})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})

    async def sleep(delay):
        delays.append(delay)

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(embedding_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    monkeypatch.setattr(embedding_client.asyncio, "sleep", sleep)
    if statuses[-1] == 200:
        assert asyncio.run(embedding_client.batch_embed(["文本"])) == [[1.0]]
    else:
        with pytest.raises(httpx.HTTPStatusError) as error:
            asyncio.run(embedding_client.batch_embed(["文本"]))
        assert error.value.response.status_code == 429
    assert delays == waits and requests == [["文本"]] * len(statuses)
    assert "provider_error_code=Throttling.RateQuota" in caplog.text
    assert "provider_request_id=test-embedding-request" in caplog.text
    if retry_after:
        assert f"retry_after={retry_after}" in caplog.text
    assert "含业务原文的完整错误消息" not in caplog.text


# 用内存替身模拟页面的首次写入和多次更新。
# 按每批向量请求的大小验证重算与复用。
def test_embedding_reuse_on_writes(monkeypatch):
    scope = Scope(user_id="user", kb_id="kb")
    page = WikiPage(**scope.model_dump(), page_id="p", title="胡桃", normalized_name="胡桃",
                    page_type="concept", content="正文")
    requests = []

    class FakeClient:
        row = None

        # 核对页面读取带有用户和知识库过滤条件。
        # 有已保存页面时返回内存中的记录。
        def query(self, **kwargs):
            assert 'user_id == "user"' in kwargs["filter"] and 'kb_id == "kb"' in kwargs["filter"]
            return [self.row] if self.row else []

        # 将模拟写入的第一行保存在内存中。
        # 后续查询可以读到最新版本。
        def upsert(self, *, collection_name, data, timeout):
            self.row = data[0]

        insert = upsert

    # 记录每次批量向量生成使用的输入文本。
    # 为每条文本返回只含长度的测试向量。
    async def embed_all(texts):
        requests.append(texts)
        return [[float(len(text))] for text in texts]

    client = FakeClient()
    settings = Settings(_env_file=None, embedding_backend="mock")
    monkeypatch.setattr(embedding_client, "get_settings", lambda: settings)
    monkeypatch.setattr(wiki_store, "get_client", lambda: client)
    monkeypatch.setattr(wiki_store, "batch_embed", embed_all)

    # 分别更新页面正文、标题和版本，并观察向量复用。
    # 确认由 Milvus 生成的 BM25 字段不在写入数据中。
    async def check():
        assert await embedding_client.embed("同一文本") == await embedding_client.embed("同一文本")
        await upsert_page(scope, page)
        title_vector = client.row["title_vector"]
        await upsert_page(scope, page.model_copy(update={"content": "新增正文", "version": 2}))
        assert title_vector == client.row["title_vector"]
        await upsert_page(scope, page.model_copy(update={"title": "新标题", "content": "新增正文", "version": 3}))
        await upsert_page(scope, page.model_copy(update={"title": "新标题", "content": "新增正文", "version": 4}))
        assert "bm25_vector" not in client.row and "content_bm25_vector" not in client.row

    asyncio.run(check())
    assert [len(batch) for batch in requests] == [2, 1, 2, 0]


def test_publish_related_pages_checks_versions_before_batch_write(monkeypatch):
    scope = Scope(user_id="user", kb_id="kb")
    company = WikiPage(**scope.model_dump(), page_id="company", title="公司", normalized_name="公司",
                       page_type="entity", content="公司介绍")
    child = WikiPage(**scope.model_dump(), page_id="child", title="子公司", normalized_name="子公司",
                     page_type="entity", content="子公司介绍")
    ref = SourceRef(kb_id="kb", doc_id="d", chunk_id="1")
    relation = Relation(from_page_id="child", to_page_id="company", relation_type="subsidiary_of",
                        reason="子公司关系", sources=[ref], weight=1)
    written = []
    rows = {}

    class FakeClient:
        def query(self, **kwargs):
            ids = json.loads(kwargs["filter"].split("page_id in ", 1)[1])
            return [rows[pid] for pid in ids if pid in rows]

        def upsert(self, *, data, **kwargs):
            written.append([row["page_id"] for row in data])
            rows.update({row["page_id"]: row for row in data})

        insert = upsert

    embedding_requests = []

    async def embed_all(texts):
        embedding_requests.append(texts)
        return [[1.0] for _ in texts]

    monkeypatch.setattr(wiki_store, "get_client", lambda: FakeClient())
    monkeypatch.setattr(wiki_store, "get_settings", lambda: Settings(_env_file=None))
    monkeypatch.setattr(wiki_store, "batch_embed", embed_all)

    async def check():
        await upsert_page(scope, company)
        updated = company.model_copy(update={"version": 2})
        linked = child.model_copy(update={"relations": [relation]})
        await wiki_store.upsert_pages(scope, [updated, linked])
        assert written == [["company"], ["company", "child"]]
        assert rows["child"]["relations"][0]["to_page_id"] == "company"
        assert len(embedding_requests) == 2 and len(embedding_requests[-1]) == 2
        with pytest.raises(ValueError, match="页面版本已变化"):
            await wiki_store.upsert_pages(scope, [updated, linked])
        assert len(written) == 2
        assert len(embedding_requests) == 2

    asyncio.run(check())


# 在显式启用时连接独立的测试 Milvus 集合。
# 验证真实索引的四路检索、范围隔离和页面更新。
@pytest.mark.skipif(os.getenv("RUN_MILVUS_INTEGRATION") != "1", reason="需要可访问的测试 Milvus 实例")
def test_actual_milvus_four_search_fields_and_scope():
    assert os.environ["WIKI_COLLECTION"].startswith("wiki_test_"), "请设置独立测试 Wiki Collection"
    assert get_settings().embedding_backend == "mock", "集成测试使用确定性本地向量"
    token = "wiki" + uuid4().hex
    scope = Scope(user_id=token, kb_id="kb")
    page = WikiPage(**scope.model_dump(), page_id=str(uuid4()), title=token,
                    normalized_name=normalize_name(token), aliases=["ＡＬＩＡＳ"],
                    page_type="concept", content=f"胡桃是往生堂第七十七代堂主。 {token} original evidence")

    # 初始化集合并对写入的测试页面运行四路检索。
    # 验证别名、隔离和更新后的查询，再清理测试页面。
    async def check():
        await asyncio.to_thread(init_wiki_collection)
        await upsert_page(scope, page)
        try:
            for search in (title_dense_search, content_keyword_search, dense_search, keyword_search):
                hits = await search(scope, token)
                assert page.page_id in {hit.page_id for hit in hits}
                assert await search(Scope(user_id="unrelated", kb_id=scope.kb_id), token) == []
            assert [hit.page_id for hit in await content_keyword_search(scope, "胡桃")] == [page.page_id]
            assert [hit.page_id for hit in await keyword_search(scope, "胡桃")] == [page.page_id]
            assert [item.page_id for item in await find_page_by_name(scope, "alias")] == [page.page_id]
            assert await batch_read_pages(Scope(user_id=scope.user_id, kb_id="other"), [page.page_id]) == {}
            await upsert_page(scope, page.model_copy(update={"content": "new evidence", "version": 2}))
            assert await content_keyword_search(scope, token) == []
            assert await content_keyword_search(scope, "胡桃") == []
            assert any(hit.page_id == page.page_id for hit in await keyword_search(scope, token))
        finally:
            await delete_page(scope, page.page_id)

    try:
        asyncio.run(check())
    finally:
        close_client()
