"""计算向量之间的余弦相似度，供原文检索和文档查重时比较内容重合程度。"""

import math


# 将输入向量归一化后返回，零向量保持原值。
def unit_vector(vector: list[float]) -> list[float]:
    norm = math.hypot(*vector)
    return [value / norm for value in vector] if norm else vector


# 计算两个单位向量的点积，返回余弦相似度。
def cosine_of_unit_vectors(left: list[float], right: list[float]) -> float:
    score = math.fsum(a * b for a, b in zip(left, right, strict=True))
    return max(-1.0, min(1.0, score))
