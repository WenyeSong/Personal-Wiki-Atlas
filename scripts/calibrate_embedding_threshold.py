"""比较页面摘要与本页、其他页面的向量相似度，帮助选择页面匹配的相似度阈值。

运行方式：
  cd wiki-milvus && python scripts/calibrate_embedding_threshold.py

原理：
  对库内每个 Wiki 页面：
    1. 用 embed() 生成页面 summary 的向量
    2. 与页面自身的 dense_vector（search_text 的向量）算余弦相似度（自相似度）
    3. 与其他页面的 dense_vector 算交叉相似度（随机采样）
  自相似度代表"正确匹配"应达到的水平；交叉相似度代表"无关页"的噪声水平。
  阈值的合理区间通常在两者的中位值之间。
"""

import asyncio
import math
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.clients.embedding_client import embed
from app.models import Scope
from app.storage.wiki_store import list_pages, read_title_vectors
from app.utils.vector_math import cosine_of_unit_vectors, unit_vector


SAMPLE_PAIRS = 200  # 随机交叉比较的对数


def percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    def p(pct: int) -> float:
        k = (len(s) - 1) * pct / 100.0
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return s[int(k)]
        return s[f] * (c - k) + s[c] * (k - f)
    return {f"p{pct}": p(pct) for pct in [10, 25, 50, 75, 90, 95, 99]}


# 在指定知识库抽样比较页面向量，打印相似度分布和阈值建议。
async def calibrate(scope: Scope, sample_pairs: int = SAMPLE_PAIRS):
    print(f"正在加载 {scope.user_id}/{scope.kb_id} 下的所有 Wiki 页面 ...")
    pages = await list_pages(scope)
    if len(pages) < 3:
        print("页面数量不足，至少需要 3 个页面。")
        return

    page_ids = [p.page_id for p in pages]
    summaries = [p.summary or p.title for p in pages]

    print(f"共 {len(pages)} 个页面，正在读取 dense vectors ...")
    vectors = await read_title_vectors(scope, page_ids)

    print("正在为 summary 生成 embedding ...")
    summary_vectors = []
    for i, text in enumerate(summaries):
        vec = await embed(text)
        summary_vectors.append(vec)
        if (i + 1) % 20 == 0:
            print(f"  已处理 {i + 1}/{len(summaries)}")

    # 自相似度：页面 summary vs 页面自身的 dense_vector
    self_similarities: list[float] = []
    for page_id, summary_vec in zip(page_ids, summary_vectors):
        dv = vectors.get(page_id)
        if dv:
            self_similarities.append(cosine_of_unit_vectors(unit_vector(summary_vec), unit_vector(dv)))

    print(f"\n自相似度（summary vs 页面自身 title_vector），样本数 {len(self_similarities)}:")
    for k, v in percentiles(self_similarities).items():
        print(f"  {k}: {v:.4f}")
    if self_similarities:
        print(f"  均值: {statistics.mean(self_similarities):.4f}")
        print(f"  最小值: {min(self_similarities):.4f}  最大值: {max(self_similarities):.4f}")

    # 交叉相似度：页面 A 的 summary vs 页面 B 的 dense_vector
    cross_similarities: list[float] = []
    n = len(page_ids)
    pairs = min(sample_pairs, n * (n - 1))
    indices = list(range(n))
    tried = set()
    while len(tried) < pairs:
        a = random.randrange(n)
        b = random.randrange(n)
        if a == b or (a, b) in tried:
            continue
        tried.add((a, b))
        dv = vectors.get(page_ids[b])
        if dv:
            cross_similarities.append(
                cosine_of_unit_vectors(unit_vector(summary_vectors[a]), unit_vector(dv))
            )

    print(f"\n交叉相似度（随机页面 summary vs 其他页面 title_vector），样本数 {len(cross_similarities)}:")
    for k, v in percentiles(cross_similarities).items():
        print(f"  {k}: {v:.4f}")
    if cross_similarities:
        print(f"  均值: {statistics.mean(cross_similarities):.4f}")
        print(f"  最小值: {min(cross_similarities):.4f}  最大值: {max(cross_similarities):.4f}")

    # 建议
    print("\n--- 阈值建议 ---")
    if self_similarities and cross_similarities:
        # 阈值应在交叉 p95 和自相似 p10 之间
        cross_p95 = percentiles(cross_similarities).get("p95", 0)
        self_p10 = percentiles(self_similarities).get("p10", 0)
        # 一个合理的保守起点是交叉 p95 往上一点
        conservative = max(0.4, cross_p95 + 0.05)
        print(f"交叉相似度 p95: {cross_p95:.4f}")
        print(f"自相似度 p10:   {self_p10:.4f}")
        print(f"保守建议阈值（交叉 p95 + 0.05，最少 0.40）: {conservative:.4f}")
        print(f"当前默认阈值: 0.55")
        if conservative > self_p10:
            print("⚠️  保守阈值高于自相似度 p10，可能误杀正确匹配。建议检查数据或手动调整。")
        else:
            gap = self_p10 - cross_p95
            middle = cross_p95 + gap * 0.3
            print(f"交叉 p95 到自相似 p10 的间距: {gap:.4f}")
            print(f"居中偏保守建议（30% 间距处）: {middle:.4f}")
    else:
        print("数据不足，无法计算建议阈值。")


async def main():
    user_id = os.getenv("WIKI_USER_ID", "")
    kb_id = os.getenv("WIKI_KB_ID", "")
    if not user_id or not kb_id:
        print("请设置环境变量 WIKI_USER_ID 和 WIKI_KB_ID，或在下方手动填入：")
        user_id = input("user_id: ").strip() or user_id
        kb_id = input("kb_id: ").strip() or kb_id
    if not user_id or not kb_id:
        print("未提供范围信息，退出。")
        return
    scope = Scope(user_id=user_id, kb_id=kb_id)
    await calibrate(scope)


if __name__ == "__main__":
    asyncio.run(main())
