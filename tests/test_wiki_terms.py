"""验证正文中的术语能否正确链接到对应页面，并生成反向引用。"""

from bs4 import BeautifulSoup
from app.models import Scope, WikiPage
from app.page_browser.browser import page_references, render_page, render_page_list


def test_term_links_and_references():
    scope = Scope(user_id="u", kb_id="k")

    def make(pid, title, content, aliases):
        return WikiPage(**scope.model_dump(), page_id=pid, title=title, normalized_name=title,
                        page_type="concept", content=content, aliases=aliases, summary='摘要 "安全" <img>')

    roe = make("roe", "净资产收益率（ROE）", "ROE", ["Return on Equity", "同名"])
    source = make("report", "报告", "ROE 和净资产收益率。\n\n[引用](/wiki/pages/roe?userId=u&kbId=k)\n\n"
                  "同名 PROE `ROE` [ROE](https://example.com)\n\n[跨库](/wiki/pages/roe?kbId=x)", ["同名"])
    pages = [roe, source]
    terms = {p.page_id: p.model_dump() for p in pages}
    doc = BeautifulSoup(render_page(scope, source, terms=terms).body, "html.parser")
    assert [a.text for a in doc.select("article .wiki-term")] == ["ROE", "净资产收益率", "引用"]
    assert not doc.select("article img")
    foreign = source.model_copy(update={"user_id": "other", "page_id": "private"})
    refs = page_references(scope, roe, [*terms.values(), foreign.model_dump()])
    for kind in ("links", "mentions"):
        row, = refs[kind]
        assert row["title"] == "报告"
        assert doc.find(id=row["url"].split("#")[1])
    source = source.model_copy(update={"content": "段落" * 200 + "[[ROE]]"})
    refs = page_references(scope, roe, [roe.model_dump(), source.model_dump()])
    assert not refs["mentions"]
    assert refs["links"][0]["excerpt"].endswith("[[ROE]]")
    doc = BeautifulSoup(render_page(scope, source, terms=terms).body, "html.parser")
    assert doc.select_one("article .wiki-term").text == "ROE"
    listing = BeautifulSoup(render_page_list(scope, pages).body, "html.parser")
    assert "Return on Equity" in listing.select_one(".term-names").text
    assert not listing.select('[data-favorite], [data-library-view="favorites"], #favorite-folder')
    assert not doc.select("[data-favorite]")
    assert [h.text for h in doc.select("[data-references] h2")] == ["相关词条引用"]
    assert "未链接提及" not in doc.get_text()
