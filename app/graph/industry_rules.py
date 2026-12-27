"""为产业链视图筛选节点、划分展示类别，并把具体关系归入业务分组。

展示分类保留 Wiki 中原有的页面类型和关系方向。
"""
import re

from app.page_browser.types import cached_page_subtypes

TRADE = {"supplies_to", "purchases"}
STRUCTURE = {"组件", "原料", "集成", "产品依赖", "供货", "采购"}
PEERS = {"competes_with", "same_category", "alternative_to", "cooperates_with"}
GROUPS = {
    "supplies_to": "供货", "purchases": "采购", "has_key_material": "原料",
    "integrated_into": "集成", "manufactures": "生产", "developed": "研发",
    "uses_technology": "技术使用", "applied_in": "应用场景",
    "promotes": "驱动因素", "accelerates": "驱动因素", "advances": "驱动因素",
    "competes_with": "竞争", "same_category": "同类", "alternative_to": "可替代",
    "cooperates_with": "合作", "subsidiary_of": "组织归属",
}


# 根据当前知识库的节点及关系推断展示类型，返回节点的分类结果。
def display_types(scope, nodes, relations):
    types = cached_page_subtypes(scope, nodes)
    for node in nodes:
        title = node.title.strip()
        summary = node.summary[:180]
        if types[node.page_id] in {"基金", "公司", "机构", "指数", "人物", "角色"}:
            continue
        if re.search(r"(产业链|供应链|产业|行业)$", title) or (
            "供应链" in summary and re.search(r"核心环节|涵盖|产业环节", summary)
        ):
            types[node.page_id] = "行业"
        elif re.search(r"(光模块|芯片|服务器|光引擎|算力卡)$", title):
            types[node.page_id] = "产品"
        elif types[node.page_id] in {"其他实体", "其他概念"} and re.search(r"调度系统|分发网络", summary):
            types[node.page_id] = "系统"
    # 显式生产关系优先于泛化的“使用技术”，不依赖边的输入顺序。
    for edge in relations:
        if edge.relation_type == "manufactures":
            a, b = edge.from_page_id, edge.to_page_id
            if types[a] == "其他实体":
                types[a] = "公司"
            if types[b] in {"其他实体", "其他概念"}:
                types[b] = "产品"
    for edge in relations:
        if edge.relation_type == "uses_technology" and types[edge.to_page_id] in {"其他实体", "其他概念"}:
            types[edge.to_page_id] = "技术"
    return types


def relation_group(edge, types):
    a, b = types[edge.from_page_id], types[edge.to_page_id]
    kind = edge.relation_type
    if kind == "part_of":
        if b in {"公司", "机构"} or a == b == "设施":
            return "组织归属"
        if a in {"公司", "机构"} and b in {"行业", "技术"}:
            return "参与企业" if a == "公司" else "参与机构"
        if b == "行业" and a == "产品":
            return "代表产品"
        if a == "技术" and b in {"行业", "技术"}:
            return "技术方向"
        if a == "产品" and b in {"产品", "设施", "系统"} and re.search(
                r"组件|部件|零件|构件|组成部分|模块内", edge.reason):
            return "组件"
        return "分类归属"
    if kind == "depends_on":
        if a == b == "产品":
            return "产品依赖"
        return "技术依赖" if "技术" in (a, b) or "系统" in (a, b) else "依赖"
    if kind == "enables":
        return "产业支撑" if a in {"公司", "机构"} or b == "行业" else "技术支撑"
    return GROUPS.get(kind)
