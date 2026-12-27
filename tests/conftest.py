"""自动化测试使用独立的上传及状态、性能记录存储目录。"""

import pytest

from mock_service import source_index, uploads
from app.documents import profile as document_profile
from app.storage import state_store


@pytest.fixture(autouse=True)
def isolate_test_storage(monkeypatch, tmp_path):
    monkeypatch.setattr(source_index, "enabled", lambda: False)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path / "uploads")
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path / "state")

    async def test_profile_model(system, sample, **kwargs):
        return {"summary": "测试文档摘要", "gist": "测试摘要", "topics": [], "doc_type": "文档",
                "typical_question": "文档内容是什么？", "sections": []}

    monkeypatch.setattr(document_profile, "call_llm", test_profile_model)
