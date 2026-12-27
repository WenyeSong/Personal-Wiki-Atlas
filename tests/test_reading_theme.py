"""验证 Wiki 正文和文档摘要中的标题配色与目录跳转链接是否一致。"""

from bs4 import BeautifulSoup
from app.page_browser.browser import _render_reading, render_profile
from app.models import Scope
from app.documents.profile import DocumentProfile


def test_numbered_headings_share_tones():
    env = {}
    html = _render_reading("## 一、行业\n### 1.1 供给\n## 二、企业\n### 2.1需求", env)
    soup = BeautifulSoup(html, "html.parser")
    assert [h["data-tone"] for h in soup.select("h2,h3")] == ["blue", "teal"] * 2
    assert "topics" not in env


def test_wiki_and_profile_jump_links_match_heading_colors():
    env = {}
    html = _render_reading("## **行业**\n- 供给\n## 风险\n- 需求", env)
    profile = DocumentProfile(summary="摘要", gist="行业研究", topics=["行业"], doc_type="研报", typical_question="有哪些风险？", sections=[
        dict(heading=label, points=["要点"]) for label in ["行业", "风险"]])
    for content in (env["topics"] + html, render_profile(Scope(user_id="u", kb_id="k"), profile, {})):
        soup = BeautifulSoup(content, "html.parser")
        cards = soup.select(".profile-insight-card")
        assert [c["data-tone"] for c in cards] == ["blue", "teal"]
        for card in cards:
            assert soup.select_one(card["href"])["data-tone"] == card["data-tone"]
