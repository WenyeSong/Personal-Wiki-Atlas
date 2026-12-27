"""合并同一文档中重复提取的知识，判断并列实体、子主题和章节内容分别归属哪个对象。"""

import re
from collections.abc import Sequence

from app.models import GraphPage, KnowledgeObject, WikiPage
from app.storage.wiki_store import coordinated_parts, identity_names, is_constituent_name, normalize_name
from app.utils.logger import log_event


Identity = GraphPage | WikiPage | KnowledgeObject


def _name(item: Identity) -> str:
    return item.name if isinstance(item, KnowledgeObject) else item.title


def _names(item: Identity) -> set[str]:
    return {variant for name in [_name(item), *item.aliases] for variant in identity_names(name)}


def _matching(part: str, candidates: list[Identity]) -> list[Identity]:
    variants = identity_names(part)
    return [item for item in candidates
            if item.page_type == "entity"
            and (not isinstance(item, KnowledgeObject) or item.independent)
            and not is_constituent_name(_name(item), [part])
            and variants & _names(item)]


# 对照已有页面和新抽取对象拆解并列名称，返回能确认身份的实体列表。
def resolve_parallel_entities(
    name: str, published: list[GraphPage | WikiPage], extracted: list[KnowledgeObject] | None = None,
) -> list[Identity]:
    """只有每个并列名称均唯一指向不同的已知实体，才判定为多主体描述。"""
    parts = coordinated_parts(name)
    if len(parts) < 2:
        return []
    targets = []
    for part in parts:
        existing = _matching(part, published)
        if existing:
            candidates = existing
        else:
            candidates = list({
                normalize_name(_name(item)): item for item in _matching(part, extracted or [])
            }.values())
        if len(candidates) != 1:
            return []
        targets.append(candidates[0])
    if len({normalize_name(_name(target)) for target in targets}) != len(targets):
        return []
    return targets


def _mentions(text: str, item: Identity) -> bool:
    normalized = normalize_name(text)
    for name in _names(item):
        start = r"(?<![a-z0-9])" if name[0].isascii() and name[0].isalnum() else ""
        end = r"(?![a-z0-9])" if name[-1].isascii() and name[-1].isalnum() else ""
        if re.search(start + re.escape(name) + end, normalized):
            return True
    return False


def distribute_parallel_entities(
    objects: list[KnowledgeObject], published: list[GraphPage | WikiPage],
) -> list[KnowledgeObject]:
    output: list[KnowledgeObject | None] = list(objects)
    for index, item in enumerate(objects):
        if item.page_type != "entity" or not item.independent:
            continue
        targets = resolve_parallel_entities(item.name, published, objects)
        if not targets:
            continue

        output[index] = None
        fact_owners = [[target for target in targets if _mentions(fact.statement, target)] for fact in item.facts]
        for target in targets:
            name = _name(target)
            facts = [fact for fact, owners in zip(item.facts, fact_owners, strict=True)
                     if not owners or target in owners]
            matching = [i for i, existing in enumerate(output) if existing is not None
                        and _matching(name, [existing])]
            related = output[matching[0]] if matching else None
            if related is not None:
                merged_facts = {(fact.statement, frozenset(fact.sources)): fact
                                for fact in [*related.facts, *facts]}
                summary = "\n".join(dict.fromkeys(filter(None, [related.summary, item.summary])))
                updated = related.model_copy(update={
                    "name": name, "facts": list(merged_facts.values()), "summary": summary,
                    "sources": list(dict.fromkeys([*related.sources, *item.sources])),
                })
                output[matching[0]] = updated
            else:
                output.append(KnowledgeObject(
                    name=name, page_type=target.page_type, summary=item.summary,
                    facts=facts, sources=item.sources, important=False,
                ))
        log_event("ingest.parallel_entities", combined_name=item.name, owners=[_name(target) for target in targets])
    return [item for item in output if item is not None]


# 将重复抽取的知识合并，返回保留各自证据的知识对象列表。
def merge_repeated_knowledge(
    objects: list[KnowledgeObject], published: Sequence[GraphPage | WikiPage] = (),
) -> list[KnowledgeObject]:
    """合并证据或明确别名相互印证的同名独立对象；保留未消歧的对象。"""
    output: list[KnowledgeObject] = []
    groups: dict[tuple[str, str], list[int]] = {}
    for item in objects:
        key = (normalize_name(item.name), item.page_type)
        aliases = {normalize_name(alias) for alias in item.aliases} - {key[0], ""}
        known = [page for page in published if key[0] in _names(page)
                 and not is_constituent_name(page.title, [item.name])]
        # 唯一的已发布同名目标与 compiler 的精确归属规则一致。
        same_target = len(known) == 1 and known[0].page_type == item.page_type
        matches = [
            index for index in groups.get(key, [])
            if same_target or set(output[index].sources).intersection(item.sources)
            or aliases.intersection(normalize_name(alias) for alias in output[index].aliases)
        ] if item.independent and len(known) <= 1 else []
        if len(matches) != 1:
            if item.independent:
                groups.setdefault(key, []).append(len(output))
            output.append(item)
            continue
        index = matches[0]
        previous = output[index]
        facts = {}
        for fact in [*previous.facts, *item.facts]:
            existing = facts.get(fact.statement)
            facts[fact.statement] = fact if existing is None else existing.model_copy(update={
                "sources": list(dict.fromkeys([*existing.sources, *fact.sources])),
            })
        output[index] = previous.model_copy(update={
            "aliases": list(dict.fromkeys([*previous.aliases, *item.aliases])),
            "summary": "\n".join(dict.fromkeys(filter(None, [previous.summary, item.summary]))),
            "facts": list(facts.values()),
            "sources": list(dict.fromkeys([*previous.sources, *item.sources])),
            "important": previous.important or item.important,
            "subtype": previous.subtype or item.subtype,
            "section_hints": list(dict.fromkeys([*previous.section_hints, *item.section_hints])),
        })
    if len(output) != len(objects):
        log_event("ingest.merge_repeated_knowledge", before=len(objects), after=len(output))
    return output


# 仅识别明确的泛化章节名。具有独立正式名称的方法或产品不匹配此规则。
_COMPOSITE_SECTION = re.compile(r"^(.+?)[与和及]([^与和及]+?)(?:深度融合|融合|协同|结合|双向赋能|协同发展|融合发展)$")


def composite_section_owner(name: str) -> str | None:
    match = _COMPOSITE_SECTION.fullmatch(normalize_name(name))
    return match[1].strip() if match and len(match[1].strip()) >= 2 else None


def route_document_topics(objects: list[KnowledgeObject], document_name: str) -> list[KnowledgeObject]:
    """保守识别与源文档标题一致的时段性观点，避免误建独立概念。"""
    title = normalize_name(re.sub(r"\.(pdf|docx?|html?|md|txt|pptx?)$", "", document_name, flags=re.I))
    routed = []
    for item in objects:
        name = normalize_name(item.name)
        if not (item.independent and item.page_type == "concept"
                and (name == title or title.rsplit(":", 1)[-1].strip() == name)
                and re.search(r"(?:19|20)\d{2}年.*(?:展望|回顾|投资建议|市场分析)$", name)):
            routed.append(item)
            continue
        # 署名标题中的人物必须已经从原文独立抽取。无唯一匹配时保留事实待复核。
        prefix = title[:len(title) - len(name)].rstrip(": ").strip()
        authors = {normalize_name(other.name): other for other in objects
                   if other.independent and other.page_type == "entity" and other.subtype == "人物"
                   and any(prefix.endswith(variant) for variant in _names(other))}
        owner = next(iter(authors.values())) if len(authors) == 1 else None
        routed.append(item.model_copy(update={
            "independent": False, "owner_name": owner.name if owner else None,
            "page_type": owner.page_type if owner else item.page_type,
            "aliases": [], "subtype": None,
            "section_hints": list(dict.fromkeys([item.name, *item.section_hints])),
        }))
        log_event("ingest.route_document_topic", name=item.name, owner_name=owner.name if owner else None)
    return routed


# 对照已发布页面整理知识对象的主题归属，返回调整后的知识对象列表。
def route_subject_sections(
    objects: list[KnowledgeObject], published: Sequence[GraphPage | WikiPage],
) -> list[KnowledgeObject]:
    """将有明确主体的通用概念章节归入主体，保留完整事实和章节提示。"""
    routed = []
    for item in objects:
        owner = composite_section_owner(item.name) if item.independent and item.page_type == "concept" else None
        if owner:
            extracted = [other for other in objects if other is not item and other.independent
                         and other.page_type == "concept" and normalize_name(other.name) == owner]
            existing = [page for page in published if page.page_type == "concept" and owner in _names(page)]
            if len(existing) == 1 or (not existing and len(extracted) == 1):
                canonical = existing[0].title if existing else extracted[0].name
                item = item.model_copy(update={
                    "independent": False, "owner_name": canonical, "aliases": [], "subtype": None,
                    "section_hints": list(dict.fromkeys([item.name, *item.section_hints])),
                })
                log_event("ingest.route_subtopic", name=item.name, owner_name=canonical)
            else:
                # 通用章节名称没有唯一可确认的主对象时，保留事实供后续复核。
                item = item.model_copy(update={
                    "independent": False, "owner_name": None, "aliases": [], "subtype": None,
                    "section_hints": list(dict.fromkeys([item.name, *item.section_hints])),
                })
        routed.append(item)

    # 已在同一篇文档中抽取主对象时，直接合并从属事实，再编译一次主体。
    result = []
    consumed = set()
    for item in routed:
        if not item.independent:
            result.append(item)
            continue
        children = [other for other in routed if not other.independent and other.owner_name
                    and normalize_name(other.owner_name) == normalize_name(item.name)
                    and other.page_type == item.page_type]
        owners = [other for other in routed if other.independent
                  and normalize_name(other.name) == normalize_name(item.name) and other.page_type == item.page_type]
        if children and len(owners) == 1:
            combined = [item, *children]
            facts = {}
            for part in combined:
                for fact in part.facts:
                    old = facts.get(fact.statement)
                    facts[fact.statement] = fact if old is None else old.model_copy(update={
                        "sources": list(dict.fromkeys([*old.sources, *fact.sources])),
                    })
            item = item.model_copy(update={
                "facts": list(facts.values()),
                "sources": list(dict.fromkeys(ref for part in combined for ref in part.sources)),
                "summary": "\n".join(dict.fromkeys(part.summary for part in combined if part.summary)),
                "section_hints": list(dict.fromkeys([
                    *item.section_hints, *(hint for child in children for hint in [child.name, *child.section_hints]),
                ])),
                "important": any(part.important for part in combined),
            })
            consumed.update(id(child) for child in children)
        result.append(item)
    return [item for item in result if id(item) not in consumed]
