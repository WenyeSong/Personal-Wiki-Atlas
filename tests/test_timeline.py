"""验证页面事实如何展示为时间线，以及缺少事件时页面如何显示。"""

import pytest

from app.ingest.timeline import build_timeline
from app.models import Fact, Scope, SourceRef, WikiPage
from app.page_browser.browser import render_page

SCOPE = Scope(user_id="u", kb_id="kb")
REF = SourceRef(kb_id="kb", doc_id="d", chunk_id="1")


def detail(facts):
    page = WikiPage(**SCOPE.model_dump(), page_id="p", title="新能源公司", normalized_name="新能源公司",
                    page_type="entity", content="公司业务概览", sources=[REF], facts=facts)
    return render_page(SCOPE, page, source_titles={REF: "公司公告"}).body.decode()


@pytest.mark.parametrize("text", ["主要经营电池业务", "2023年2月29日成立", "预计2027年上市",
                                  "2022年成立，2024年上市", "截至2024年公司已上市", "公司发布2024年年报", "公司发布2024年度业绩"])
def test_no_event_tab(text):
    fact = Fact(statement=text, sources=[REF])
    assert "event" not in fact.model_dump()
    assert 'id="timeline-tab"' not in detail([fact])


def test_timeline():
    recent = Fact(statement="公司宣布建设海外生产基地。", sources=[REF], event=dict(
        date="2025-06-18", title="启动海外扩建", status="planned", kind="投资扩张", important=True))
    older = Fact(statement="2024年第三季度，公司完成融资。", sources=[REF])
    clone = older.model_copy(update={"sources": [REF.model_copy(update={"chunk_id": "2"})]})
    rows = build_timeline([older, recent, clone])
    assert [f.event.date for f in rows] == ["2025-06-18", "2024-Q3"]
    assert len(rows[1].sources) == 2 and len(older.sources) == 1
    assert Fact.model_validate_json(recent.model_dump_json()) == recent
    html = detail([recent, older, clone])
    assert '时间线 · 2' in html and '投资扩张 · 计划 · 重大' in html
    assert '/wiki/documents/d/chunks/1?' in html and '/wiki/documents/d/chunks/2?' not in html
    assert 'id="overview"' in html
