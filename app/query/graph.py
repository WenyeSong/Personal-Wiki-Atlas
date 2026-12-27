"""沿问题涉及的页面关系逐步查找相关知识，并回查可用于回答的事实和原文。

图谱连线只用于寻找相关页面，回答仍须引用页面、事实或原文。
"""

import re
from collections import defaultdict
from dataclasses import dataclass

from app.models import Chunk, GraphPage, Scope, SourceRef, WikiPage
from app.query.citation import get_sources
from app.graph.relations import RELATION_TYPES, SYMMETRIC_TYPES, canonical_relation
from app.storage.wiki_store import MERGED_PAGE_TYPE, batch_read_pages, list_relation_nodes, normalize_name
from app.utils.lexical import lexical_terms
from app.utils.logger import timed_event
from app.wiki_config import WikiConfig


# 从已知主体出发，负号表示沿标准关系的入边查找。投资方仅从明示角色的 Fact 定位。
_ROUTES = {
    "供应商(?!百强|排名|榜单)|供货商": "-supplies_to",
    "客户|供货给": "supplies_to",
    "母公司": "subsidiary_of",
    "子公司|旗下公司": "-subsidiary_of",
    "创始人|创办人|谁创立|谁创办": "-founded",
    "创办了|创立了": "founded",
    "竞争对手|竞争者|竞品": "competes_with",
    "合作伙伴|合作方|合作公司|与谁合作": "cooperates_with",
    "开发商|研发方|开发者(?:是谁|有谁)|谁开发|谁研发": "-developed",
    "开发的|研发的|开发了|研发了|推出了哪些|发布了哪": "developed",
    "采用的技术|采用了哪些技术|使用的技术|哪些技术路线": "uses_technology",
    "组成部分|核心组件|零部件(?!供应商)": "-part_of",
    "关键原料|主要原料": "has_key_material",
    "生产商|制造商|生产厂家": "-manufactures",
    "生产的|制造的": "manufactures",
    "依赖的|依赖哪些": "depends_on",
    "投资方|参投方|投资机构|股东": "investor",
}
_CUES = re.compile("|".join(f"({pattern})" for pattern in _ROUTES))
_KINDS = tuple(_ROUTES.values())
_BEAM = 6


@dataclass(frozen=True)
class Step:
    kind: str
    cue: str


@dataclass(frozen=True)
class Path:
    ids: tuple[str, ...]
    refs: tuple[SourceRef, ...] = ()
    score: float = 0


# 从问题和已命中页面提取下一步查找目标，返回不超过 depth 步的扩展计划。
def plan(question: str, pages: list[WikiPage], depth: int) -> list[Step]:
    if not pages:
        return []
    steps = [Step(_KINDS[m.lastindex - 1], m[0]) for m in _CUES.finditer(question)]
    if not steps:
        return []
    # 单独的定语通常只是给出已知对象，避免把同一厂商的其他产品带入上下文。
    if len(steps) == 1 and steps[0].cue in {"开发的", "研发的", "制造的", "生产的"}:
        if not re.search(r"哪些|什么产品|哪款|哪种", question):
            return []
    text = normalize_name(question)
    if not any(len(name) >= 2 and normalize_name(name) in text
               for page in pages for name in [page.title, *page.aliases]) and not _implicit(question):
        return []
    return steps[:depth]


def _implicit(question: str) -> bool:
    return bool(re.search("其参投|其投资|其供应|其母公司|其子公司|该公司|这家|那家|该企业", question))


def _index(scope: Scope, nodes: list[GraphPage]):
    active = {}
    owners = defaultdict(set)
    neighbors = defaultdict(list)
    for node in nodes:
        if (node.user_id, node.kb_id) != (scope.user_id, scope.kb_id):
            raise PermissionError("图谱页面超出当前知识库")
        if node.page_type == MERGED_PAGE_TYPE:
            continue
        active[node.page_id] = node
        for title in [node.title, *node.aliases]:
            name = normalize_name(title)
            if len(name) >= 2:
                owners[name].add(node.page_id)
    for node in active.values():
        for raw in node.relations:
            edge = canonical_relation(raw)
            a, b, kind = edge.from_page_id, edge.to_page_id, edge.relation_type
            if node.page_id not in (a, b) or a == b or a not in active or b not in active:
                continue
            if kind not in RELATION_TYPES or not edge.sources or any(s.kb_id != scope.kb_id for s in edge.sources):
                continue
            neighbors[a, kind].append((b, edge.sources))
            reverse = kind if kind in SYMMETRIC_TYPES else "-" + kind
            neighbors[b, reverse].append((a, edge.sources))
    return active, {n: next(iter(ids)) for n, ids in owners.items() if len(ids) == 1}, neighbors


def _fact_links(page: WikiPage, step: Step, names: dict[str, str]):
    # 仅把明示角色后的完整名称当作线索，绝不将同句共现或歧义别名写成图边。
    role = "投资方|参投方|投资机构|股东" if step.kind == "investor" else re.escape(step.cue)
    pattern = re.compile(rf"(?:{role})(?:包括|分别为|为|是|有|：|:)\s*([^。；\n]+)")
    for fact in page.facts:
        if not fact.sources or any(s.kb_id != page.kb_id for s in fact.sources):
            continue
        for group in pattern.findall(fact.statement):
            for token in re.split("[、，,]", group.removesuffix("等")):
                pid = names.get(normalize_name(token))
                if pid:
                    yield pid, fact.sources


def _seeds(question: str, pages: list[WikiPage], names: dict[str, str]) -> list[Path]:
    text = normalize_name(question)
    seeds = [p for p in pages if any(names.get(normalize_name(n)) == p.page_id and normalize_name(n) in text
                                     for n in [p.title, *p.aliases])]
    if not seeds and _implicit(question):
        seeds = pages[:1]
    return [Path((p.page_id,)) for p in seeds[:2]]


# 从初始页面和原文片段出发，按问题和步数沿关系扩展，返回补充后的页面与片段。
async def expand(scope: Scope, question: str, pages: list[WikiPage], chunks: list[Chunk],
                 steps: list[Step], config: WikiConfig) -> tuple[list[WikiPage], list[Chunk]]:
    """逐层限定宽度，最多选两条路径。只回读命中的中间页和目标页。"""
    with timed_event("query.graph", hops=len(steps)) as event:
        nodes, names, edges = _index(scope, await list_relation_nodes(scope))
        known = {p.page_id: p for p in pages if p.page_id in nodes}
        frontier = _seeds(question, list(known.values()), names)
        terms = set(lexical_terms(question))
        for step in steps:
            choices = {}
            for path in frontier:
                src = path.ids[-1]
                links = [*edges[src, step.kind], *_fact_links(known[src], step, names)]
                for target, refs in links:
                    if target in path.ids:
                        continue
                    value = path.score + len(terms.intersection(lexical_terms(nodes[target].title)))
                    value += min(len(set(refs)), 3) / 10
                    candidate = Path((*path.ids, target), (*path.refs, refs[0]), value)
                    if target not in choices or value > choices[target].score:
                        choices[target] = candidate
            if not choices:
                return [], []
            best = sorted(choices.values(), key=lambda p: (-p.score, p.ids))[:_BEAM]
            ids = [p.ids[-1] for p in best if p.ids[-1] not in known]
            if ids:
                fresh = await batch_read_pages(scope, ids)
                for pid in ids:
                    page = fresh.get(pid)
                    if page is None or page.page_type == MERGED_PAGE_TYPE:
                        continue
                    if (page.user_id, page.kb_id, page.page_id) != (scope.user_id, scope.kb_id, pid):
                        raise PermissionError("图谱回查超出当前知识库")
                    known[pid] = page
            frontier = []
            for path in best:
                page = known.get(path.ids[-1])
                if page is None:
                    continue
                relevance = max((len(terms.intersection(lexical_terms(f.statement))) for f in page.facts
                                 if f.sources and all(s.kb_id == scope.kb_id for s in f.sources)), default=0)
                frontier.append(Path(path.ids, path.refs, path.score + relevance))
        paths = sorted(frontier, key=lambda p: (-p.score, p.ids))[:2]
        event.update(paths=[p.ids for p in paths], kinds=[s.kind for s in steps])
        # 排在后面的桥接页面也要参与合并，否则添加终点时可能把桥接页面挤出。
        extra = dict.fromkeys(pid for path in paths for pid in reversed(path.ids[1:]))
        present = {c.source_ref for c in chunks}
        refs = list(dict.fromkeys(ref for path in paths for ref in path.refs if ref not in present))
        raw = []
        if config.enable_source_retrieval and refs:
            found = await get_sources(scope, refs)
            raw = [found[ref] for ref in refs if ref in found and found[ref].source_ref == ref]
        return [known[pid] for pid in extra], raw
