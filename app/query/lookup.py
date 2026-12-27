"""为简单查找请求提供拼写纠正建议，并合并多个实体的检索排名。"""

import re
from itertools import zip_longest


# 按指定键合并多组排名并去重，返回最多 limit 条候选结果。
def merge_rankings(groups, key: str, limit: int):
    """各实体轮流取一项，避免首个实体占满结果。"""
    result = {}
    for row in zip_longest(*groups):
        for item in row:
            if item is not None:
                result.setdefault(getattr(item, key), item)
                if len(result) >= limit:
                    return list(result.values())
    return list(result.values())


def _one_edit(a: str, b: str) -> bool:
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    i = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), len(a))
    if len(a) < len(b):
        return a[i:] == b[i + 1:]
    return a != b and (a[i + 1:] == b[i + 1:] or
                       (a[i:i + 2] == b[i:i + 2][::-1] and a[i + 2:] == b[i + 2:]))


def spelling_candidate(term: str, names: set[str]) -> str | None:
    """仅纠正唯一的一处增删、替换或相邻字母颠倒，避免改写型号数字。"""
    if not re.fullmatch(r"[a-z]{4,}|[\u3400-\u9fff]{4,}", term):
        return None
    candidates = {name for name in names if len(name) >= 4 and name.isalpha()
                  and name.isascii() == term.isascii() and _one_edit(term, name)}
    return next(iter(candidates)) if len(candidates) == 1 else None
