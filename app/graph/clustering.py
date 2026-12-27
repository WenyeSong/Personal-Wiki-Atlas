"""计算 Wiki 页面之间的内容相似度，辅助划分主题、合并相关分组并评估分组效果。

相似度只影响主题分组。即使两个页面内容很相似，图谱也不会因此自动添加一条关系线。
"""

import re
from collections import Counter, defaultdict

import numpy as np

from app.models import GraphPage

MIN_COSINE = 0.75
MAX_BONUS = 0.35
TOP_K = 10
BLOCK = 256


def unit_vectors(pages: dict[str, GraphPage]) -> tuple[list[str], np.ndarray]:
    ids, vectors = [], []
    for pid in sorted(pages):
        vector = getattr(pages[pid], "dense_vector", None)
        if not vector:
            continue
        row = np.asarray(vector, dtype=np.float64)
        norm = np.linalg.norm(row)
        if np.isfinite(norm) and norm > 0:
            ids.append(pid)
            vectors.append(row / norm)
    return ids, np.asarray(vectors)


# 仅为互相进入最近邻列表且超过相似度阈值的页面对计算语义权重。
def semantic_weights(ids: list[str], vectors: np.ndarray) -> dict[tuple[str, str], float]:
    if len(ids) < 2:
        return {}
    # 分块计算，避免保留完整的 N × N 相似度矩阵。
    nearest = []
    for start in range(0, len(ids), BLOCK):
        scores = vectors[start:start + BLOCK] @ vectors.T
        for i, row in enumerate(scores, start):
            row[i] = -1
            top = np.argsort(-row, kind="stable")[:TOP_K]
            nearest.append({int(j): min(1., row[j]) for j in top if row[j] > MIN_COSINE})
    return {
        (ids[i], ids[j]): float(MAX_BONUS * (score - MIN_COSINE) / (1 - MIN_COSINE))
        for i, neighbors in enumerate(nearest)
        for j, score in neighbors.items() if i < j and i in nearest[j]
    }


def neighbor_agreement(ids: list[str], vectors: np.ndarray, topics: dict[str, str]) -> float | None:
    """计算已归类页面的前五语义近邻同主题率，不要求互为近邻，也不筛相似度。"""
    mask = [i for i, pid in enumerate(ids) if topics[pid] != "isolated"]
    labels = np.asarray([topics[ids[i]] for i in mask])
    if len(set(labels)) < 2:
        return None
    rows = vectors[mask]
    k = min(5, len(rows) - 1)
    matches = 0
    for start in range(0, len(rows), BLOCK):
        scores = rows[start:start + BLOCK] @ rows.T
        indices = np.arange(len(scores))
        scores[indices, start + indices] = -np.inf
        # 输入按页面 ID 排序，相似度相同的页面保持稳定次序。
        nearest = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        matches += np.count_nonzero(labels[nearest] == labels[start + indices, None])
    return float(matches / (len(rows) * k))


def silhouette(ids: list[str], vectors: np.ndarray, topics: dict[str, str]) -> tuple[float | None, int]:
    """单位向量与簇均值的点积等于平均余弦相似度。簇内距离需排除自身。"""
    mask = [i for i, pid in enumerate(ids) if topics[pid] != "isolated"]
    labels = [topics[ids[i]] for i in mask]
    _, groups, sizes = np.unique(labels, return_inverse=True, return_counts=True)
    if not 1 < len(sizes) < len(mask):
        return None, len(mask)
    rows = vectors[mask]
    means = np.zeros((len(sizes), rows.shape[1]))
    np.add.at(means, groups, rows)
    means /= sizes[:, None]
    total = 0.
    for start in range(0, len(rows), BLOCK):
        group = groups[start:start + BLOCK]
        distances = (1 - rows[start:start + BLOCK] @ means.T).clip(0, 2)
        own = np.arange(len(group)), group
        count = sizes[group]
        a = distances[own] * count / np.maximum(count - 1, 1)
        distances[own] = np.inf
        b = distances.min(axis=1)
        scale = np.maximum(a, b)
        valid = (count > 1) & (scale > 1e-12)
        total += ((b[valid] - a[valid]) / scale[valid]).sum()
    return float(total / len(rows)), len(rows)


def _terms(text: str) -> set[str]:
    # 标题和摘要按页面计票，避免长摘要中反复出现的词占优势。
    terms = set(re.findall(r"[a-z][a-z0-9]{2,}", text.casefold()))
    for run in re.findall(r"[一-龥]+", text):
        for size in range(2, min(5, len(run)) + 1):
            terms.update(run[i:i + size] for i in range(len(run) - size + 1))
    return terms


# 根据社区成员和页面内容归并主题，逐组产出主题词与对应的社区列表。
def topic_groups(communities: list[list[str]], pages: dict[str, GraphPage]):
    """归并有共同领域词的局部社群。每次归并须共享同一个词，禁止传递合并。"""
    frequency = Counter()
    titles = Counter()
    support = defaultdict(Counter)
    membership = {pid: i for i, group in enumerate(communities) for pid in group}
    for pid, page in pages.items():
        words = _terms(page.title)
        titles.update(words)
        words.update(_terms(page.summary))
        frequency.update(words)
        if pid in membership:
            for word in words:
                support[word][membership[pid]] += 1

    candidates = []
    for word, counts in support.items():
        if titles[word] < 2 or frequency[word] > len(pages) * .35:
            continue
        groups = [i for i, count in counts.items() if count >= 3 and 2 * count >= len(communities[i])]
        covered = sum(counts[i] for i in groups)
        if len(groups) >= 2 and covered >= .6 * frequency[word]:
            candidates.append((-covered, -len(word), word, sorted(groups)))

    taken = set()
    for _, _, word, groups in sorted(candidates):
        if taken.isdisjoint(groups):
            taken.update(groups)
            yield word, [communities[i] for i in groups]
    for i, group in enumerate(communities):
        if i not in taken:
            yield "", [group]
