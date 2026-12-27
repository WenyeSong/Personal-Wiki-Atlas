"""用现有夹具测试真实模型的抽取和 Wiki 聚合。显式开启后会发送原文。"""

import asyncio
import json
import os

import pytest

from app.config import get_settings
from app.ingest.extractor import extract_knowledge, prepare_context
from app.models import Scope
from app.wiki_config import get_wiki_config
from mock_service.repository import list_documents


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_LLM") != "1",
    reason="设置 RUN_LIVE_LLM=1 后才调用配置的真实模型",
)
SCOPE = Scope(user_id="user001", kb_id="kb001")
DOCUMENT_IDS = ("doc001", "doc002", "doc004", "doc005", "doc006")
RELATED_DOCS = ({"doc001", "doc002"}, {"doc004", "doc005"}, {"doc006"})


def _require_model() -> None:
    settings = get_settings()
    assert settings.llm_base_url and settings.llm_model, "请在 .env 配置可供后端调用的 LLM 地址和模型"


def test_live_llm_extracts_knowledge_from_fixtures():
    """使用真实抽取 Prompt 读原文，并输出模型自己识别出的对象、事实和引用。"""
    _require_model()
    documents = {document.doc_id: document for document in list_documents(SCOPE)}
    config = get_wiki_config()

    async def check():
        missing_results = []
        for doc_id in DOCUMENT_IDS:
            document = documents[doc_id]
            evidence = {chunk.source_ref for chunk in document.chunks}
            objects = []
            for batch in prepare_context(document.chunks, config):
                objects.extend(await extract_knowledge(batch, config))
            for obj in objects:
                assert set(obj.sources) <= evidence
            print(json.dumps({
                "doc_id": doc_id,
                "document": document.doc_name,
                "objects": [obj.model_dump(mode="json") for obj in objects],
            }, ensure_ascii=False, indent=2), flush=True)
            if not objects:
                missing_results.append(doc_id)
        assert not missing_results, f"模型没有抽取到知识对象的文档：{missing_results}"

    asyncio.run(check())


def test_live_llm_aggregates_wiki_pages(monkeypatch, tmp_path):
    """让实际 Ingest 逐份编译，打印写入 Milvus 的正文、页面版本和原文来源。"""
    from app.clients.milvus_client import close_client
    from app.ingest.pipeline import ingest
    from app.storage import state_store
    from app.storage.schema import init_wiki_collection
    from app.storage.wiki_store import list_pages

    _require_model()
    settings = get_settings()
    assert settings.wiki_collection.startswith("wiki_test_"), "请为真实测试指定独立的 wiki_test_ Collection"
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)

    async def check():
        await asyncio.to_thread(init_wiki_collection)
        assert not await list_pages(SCOPE), "请使用新的测试 Collection，避免沿用上次导入的页面"
        for doc_id in DOCUMENT_IDS:
            result = await ingest(SCOPE.user_id, SCOPE.kb_id, doc_id)
            print(json.dumps({
                "doc_id": doc_id, "status": result.status, "page_ids": result.page_ids,
            }, ensure_ascii=False), flush=True)
            assert result.status == "completed"

        pages = await list_pages(SCOPE)
        assert pages, "真实模型没有生成任何 Wiki 页面"
        unrelated_pages = []
        merged_groups = set()
        for page in sorted(pages, key=lambda item: item.title):
            doc_ids = {ref.doc_id for ref in page.sources}
            print(json.dumps({
                "page_id": page.page_id, "title": page.title, "version": page.version,
                "content": page.content, "source_doc_ids": sorted(doc_ids),
            }, ensure_ascii=False, indent=2), flush=True)
            if doc_ids and not any(doc_ids <= group for group in RELATED_DOCS):
                unrelated_pages.append(page.page_id)
            merged_groups.update(index for index, group in enumerate(RELATED_DOCS)
                                 if len(group) > 1 and group <= doc_ids)
        assert not unrelated_pages, f"不相关的文档被合并到了同一页面：{unrelated_pages}"
        assert 0 in merged_groups, "模型没有将角色介绍和料理介绍的关联事实聚合到同一页面"

    try:
        asyncio.run(check())
    finally:
        close_client()
