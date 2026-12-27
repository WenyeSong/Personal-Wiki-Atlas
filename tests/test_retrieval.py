"""验证编译和问答使用的检索字段、候选页面筛选条件和多路结果排名。"""

import asyncio
from types import SimpleNamespace

from app.models import RetrievalResult, Scope
from app.retrieval import dense, keyword
from app.retrieval.fusion import merge_candidates, rrf_fusion, select_compile_candidates
from app.wiki_config import WikiConfig


# 根据页面、通道、排名和分数构造命中记录。
# 供多路候选合并和融合测试复用。
def hit(page_id, channel, rank, score):
    return RetrievalResult(page_id=page_id, channel=channel, rank=rank, score=score)


# 用不同量级的通道分数构造候选。
# 断言候选保留各路证据，融合结果由名次计算。
def test_fusion_keeps_all_channel_evidence_and_query_uses_rank():
    dense_hits = [hit("a", "title_dense", 1, 0.9), hit("b", "title_dense", 2, 0.4)]
    keyword_hits = [hit("c", "content_bm25", 1, 900), hit("b", "content_bm25", 2, 400),
                    hit("a", "content_bm25", 3, 200)]
    merged = merge_candidates(dense_hits, keyword_hits, limit=2)
    assert list(merged) == ["a", "c"]
    assert merged["a"] == [dense_hits[0], keyword_hits[2]]
    rrf = rrf_fusion(dense_hits, keyword_hits)
    assert rrf[0].page_id == "a"
    assert rrf[0].score == 1 / 61 + 1 / 63


def test_compile_title_floor_applies_before_rrf():
    config = WikiConfig(_env_file=None, match_title_min_score=0.6)
    weak = hit("recipe", "title_dense", 1, 0.4811)
    assert not select_compile_candidates([weak], config=config)
    text = hit("recipe", "content_bm25", 3, 2.5)
    boundary = hit("company", "title_dense", 1, 0.6)
    assert select_compile_candidates([boundary, weak], [text], config=config) == {
        "company": [boundary], "recipe": [text],
    }


def test_compile_candidates_limit_after_rrf_and_only_add_high_title_scores():
    config = WikiConfig(_env_file=None)
    text_hits = [hit(f"b{rank}", "content_bm25", rank, 1000 - rank) for rank in range(1, 6)]
    title_hits = [hit(f"d{rank}", "title_dense", rank, score)
                  for rank, score in enumerate((0.98, 0.96, 0.90, 0.80, 0.79), 1)]
    selected = select_compile_candidates(title_hits, text_hits, config=config)
    assert list(selected) == ["b1", "d1", "b2", "d2", "b3", "d3", "d4"]
    assert selected["d4"] == [title_hits[3]]

    title_hits[-1] = hit("d5", "title_dense", 5, 0.80)
    selected = select_compile_candidates(title_hits, text_hits, config=config)
    assert list(selected)[-2:] == ["d4", "d5"] and len(selected) == config.max_match_candidates

    text_hits[-1] = hit("d5", "content_bm25", 5, 1)
    selected = select_compile_candidates(title_hits, text_hits, config=config)
    assert next(iter(selected)) == "d5" and len(selected["d5"]) == 2


# 通过记录 Milvus 搜索参数验证四个检索入口。
# 检查各入口使用的字段及包含特殊字符的范围过滤。
def test_search_fields(monkeypatch):
    seen = []

    class Client:
        # 记录检索时传给模拟 Milvus 客户端的参数。
        # 返回一个固定命中来驱动结果转换。
        def search(self, **kwargs):
            seen.append(kwargs)
            return [[{"id": "p", "distance": 0.7}]]

    # 确认向量检索使用预期的查询文本。
    # 返回固定向量以便测试检索参数。
    async def mock_embed(text):
        assert text == "胡桃"
        return [0.1, 0.2]

    client = Client()
    monkeypatch.setattr(dense, "get_client", lambda: client)
    monkeypatch.setattr(keyword, "get_client", lambda: client)
    monkeypatch.setattr(dense, "embed", mock_embed)
    scope = Scope(user_id='user"1', kb_id="kb1")

    # 依次调用标题向量、正文 BM25 和两种综合检索。
    # 确认标题向量命中会生成从一开始的名次。
    async def check():
        assert (await dense.title_dense_search(scope, "胡桃"))[0].rank == 1
        await keyword.content_keyword_search(scope, "胡桃")
        await dense.dense_search(scope, "胡桃")
        await keyword.keyword_search(scope, "胡桃")

    asyncio.run(check())
    assert [call["anns_field"] for call in seen] == ["title_vector", "content_bm25_vector", "dense_vector", "bm25_vector"]
    assert seen[1]["data"] == ["胡桃"]
    assert all('kb_id == "kb1"' in call["filter"] and 'user_id == "user\\"1"' in call["filter"] for call in seen)


def test_ingest_bm25_removes_standalone_numeric_terms_only_from_mixed_names(monkeypatch):
    analyzed = []
    searches = []

    class Client:
        def run_analyzer(self, text, **kwargs):
            analyzed.append(text)
            tokens = {"GPT-5.3-Codex": ["gpt-5", "3", "codex"], "2025": ["2025"]}
            return SimpleNamespace(tokens=tokens[text])

        def search(self, *, data, **kwargs):
            searches.append(data[0])
            return [[]]

    monkeypatch.setattr(keyword, "get_client", Client)
    scope = Scope(user_id="u", kb_id="kb")

    async def check():
        await keyword.content_keyword_search(scope, "GPT-5.3-Codex")
        await keyword.content_keyword_search(scope, "2025")
        await keyword.keyword_search(scope, "GPT-5.3-Codex")

    asyncio.run(check())
    assert analyzed == ["GPT-5.3-Codex", "2025"]
    assert searches == ["gpt-5 codex", "2025", "GPT-5.3-Codex"]
