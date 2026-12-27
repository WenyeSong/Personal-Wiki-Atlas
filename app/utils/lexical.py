"""将中英文文本拆成可匹配的词项，并计算各词的重要程度，供本地检索结果排序使用。"""

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator


def lexical_terms(text: str) -> Iterator[str]:
    """英文按词取项，连续中文按相邻两个字滑动取项，例如实习生拆成实习、习生。"""
    yield from re.findall(r"[a-z0-9]+", text.casefold())
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        if len(run) == 1:
            yield run
        else:
            yield from (run[index:index + 2] for index in range(len(run) - 1))


# 根据查询词在各段文本中的分布，返回每个词的逆文档频率权重。
def idf_weights(query_terms: set[str], passages: Iterable[set[str]]) -> dict[str, float]:
    """借用 BM25 的 IDF 公式。每个词在一段正文内最多计一次文档频率。"""
    frequencies: Counter[str] = Counter()
    total = 0
    for terms in passages:
        total += 1
        frequencies.update(query_terms & terms)
    return {term: math.log1p((total - frequencies[term] + 0.5) / (frequencies[term] + 0.5))
            for term in sorted(query_terms)}
