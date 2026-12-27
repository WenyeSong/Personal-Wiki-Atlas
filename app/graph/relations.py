"""定义 Wiki 页面之间的关系类型，统一关系方向，合并重复关系及其原文证据，并计算关系权重。"""

from app.models import Relation, SourceRef


# 每种语义使用唯一类型。第二项说明 from_page_id 到 to_page_id 的方向。
RELATION_TYPES = {
    "uses_tool": ("使用工具", "使用者或活动 → 工具"),
    "founded": ("创立", "创立者 → 机构"),
    "competes_with": ("竞争对手", "两个有明确竞争证据的对象（双向）"),
    "cooperates_with": ("合作", "两个有明确合作证据的对象（双向）"),
    "supplies_to": ("供货给", "供应方 → 客户，原文明确实际供货或采购双方"),
    "manufactures": ("生产", "生产企业 → 实际生产的产品或材料"),
    "purchases": ("采购", "采购方 → 实际采购的产品或材料"),
    "has_key_material": ("重要原料", "成品 → 重要原料"),
    "developed": ("开发了", "开发者 → 产品、模型或系统"),
    "part_of": ("属于", "组件、子项目或型号 → 整体、系统或系列"),
    "precedes": ("是其前代", "前代版本 → 后继版本"),
    "alternative_to": ("可替代", "明确场景下可互相替代的对象（双向）"),
    "same_category": ("同类", "同一层级的典型同类对象（双向）"),
    "affiliated_with": ("隶属或任职于", "成员或任职者 → 所属机构"),
    "proposed": ("提出", "提出者 → 理论、方案或概念"),
    "responds_to": ("回应", "回应者 → 被回应的对象"),
    "applied_in": ("应用于", "技术或方法 → 应用场景或系统"),
    "accelerates": ("加速", "起加速作用的对象 → 被加速的对象"),
    "promotes": ("促进", "促进者 → 被促进的对象"),
    "advances": ("推动", "推动者 → 被推动的对象"),
    "enables": ("使其成为可能", "提供条件的对象 → 受支持的能力或对象"),
    "subsidiary_of": ("是其子公司", "子公司 → 母公司"),
    "has_special_dish": ("特色料理", "角色 → 特色料理"),
    "supports_compliance": ("支持合规", "工具或措施 → 合规规则或要求"),
    "defined_by": ("由其定义", "概念或规范 → 定义者"),
    "participated_in": ("参与", "参与者 → 具体活动、项目或组织活动；终点不能是职业或岗位概念"),
    "integrated_into": ("集成至", "被集成的组件或软件 → 接收集成的系统"),
    "influenced_by": ("受其影响", "受影响的对象 → 产生影响的对象"),
    "uses_technology": ("使用技术", "使用者或产品 → 技术"),
    "depends_on": ("依赖", "依赖方 → 被依赖方"),
}

SYMMETRIC_TYPES = frozenset({
    "competes_with", "cooperates_with", "alternative_to", "same_category",
})

# 兼容历史关系和旧模型输出。反向类型交换端点后使用标准类型。
INVERSE_TYPES = {
    "tool_for": "uses_tool",
    "founded_by": "founded",
    "key_material_for": "has_key_material",
    "developed_by": "developed",
    "has_component": "part_of",
    "succeeds": "precedes",
    "proposed_by": "proposed",
    "special_dish_of": "has_special_dish",
    "has_subsidiary": "subsidiary_of",
    "integrates_with": "integrated_into",
}

_TYPE_ALIASES = {
    **{label: kind for kind, (label, _) in RELATION_TYPES.items()},
    "由其开发": "developed_by", "创始人": "founded_by", "包含组件": "has_component",
    "拥有子公司": "has_subsidiary", "是其特色料理": "special_dish_of", "由其提出": "proposed_by",
    "隶属于": "affiliated_with", "合作伙伴": "cooperates_with", "集成了": "integrates_with",
}

# 这些类型在同一对象对之间具有明确的单向语义，可以在重新验证同一证据后纠正旧的反向边。
ASYMMETRIC_TYPES = frozenset({"developed", "founded", "part_of", "precedes", "subsidiary_of"})


def relation_catalog() -> str:
    return "\n".join(f"- `{kind}`（{label}）：{direction}" for kind, (label, direction) in RELATION_TYPES.items())


def canonical_relation(relation: Relation) -> Relation:
    kind = _TYPE_ALIASES.get(relation.relation_type, relation.relation_type)
    start, end = relation.from_page_id, relation.to_page_id
    if kind in INVERSE_TYPES:
        start, end = end, start
        kind = INVERSE_TYPES[kind]
    if kind in SYMMETRIC_TYPES:
        start, end = sorted((start, end))
    return relation.model_copy(update={"relation_type": kind, "from_page_id": start, "to_page_id": end})


# 先统一关系方向，再用两个端点和关系类型生成去重键。
def relation_key(relation: Relation) -> tuple[str, str, str]:
    edge = canonical_relation(relation)
    return edge.from_page_id, edge.to_page_id, edge.relation_type


def calculate_weight(refs: list[SourceRef]) -> int:
    return len({(ref.kb_id, ref.doc_id) for ref in refs})


# 合并已有关系与新增关系，返回去重后的关系列表。
def merge_relations(existing: list[Relation], new: list[Relation]) -> list[Relation]:
    """合并同一语义方向的关系，保留全部证据。未知历史类型仍可读取。"""
    merged = {}
    for relation in [*existing, *new]:
        edge = canonical_relation(relation)
        key = relation_key(edge)
        previous = merged.get(key)
        refs = list(dict.fromkeys([*(previous.sources if previous else []), *edge.sources]))
        merged[key] = edge.model_copy(update={"sources": refs, "weight": calculate_weight(refs)})
    return list(merged.values())
