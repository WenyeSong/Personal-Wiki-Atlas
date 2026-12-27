"""从知识图谱中筛选与指定页面相关的企业、产品和技术，展示它们在产业链中的上下游关系。

只有主干关系用于计算上下游层级。
"""
from collections import Counter, defaultdict, deque

from app.graph.snapshot import GraphSnapshot
from app.models import Scope
from app.graph.industry_rules import PEERS, STRUCTURE, TRADE, display_types, relation_group


def _walk(centers, adjacency, depth):
    paths = {pid: [pid] for pid in sorted(centers)}
    queue = deque(paths)
    while queue:
        pid = queue.popleft()
        if len(paths[pid]) > depth:
            continue
        for other in sorted(adjacency[pid]):
            if other not in paths:
                paths[other] = [*paths[pid], other]
                queue.append(other)
    return paths


# 从知识库图谱出发，按根节点、深度和主题等条件筛选，返回行业视图所需的数据。
# 从图谱快照中按主题、中心节点和展开深度选取产业链子图。
def industry_data(scope: Scope, graph: GraphSnapshot, root: str | None, depth: int, topic: str = "",
                  include_clues: bool = True):
    nodes = {node.page_id: node for node in graph.nodes}
    if root is not None and root not in nodes:
        raise KeyError(root)
    relations, mentions = [], []
    for edge in graph.edges:
        a, b = edge.from_page_id, edge.to_page_id
        if a not in nodes or b not in nodes or a == b:
            continue
        refs = [ref for ref in edge.sources if ref.kb_id == scope.kb_id]
        if edge.sources and not refs:
            continue
        if edge.kind == "mention":
            mentions.append(edge.model_copy(update={"sources": refs}))
        elif edge.kind == "relation" and refs:
            relations.append(edge.model_copy(update={"sources": refs}))

    types = display_types(scope, graph.nodes, relations)
    incoming, outgoing, attached = defaultdict(set), defaultdict(set), defaultdict(set)
    groups, docs, neighbors = defaultdict(set), defaultdict(set), defaultdict(set)
    edges = []
    for edge in relations:
        group = relation_group(edge, types)
        if not group:
            continue
        a, b = edge.from_page_id, edge.to_page_id
        if edge.relation_type in {"has_key_material", "depends_on", "purchases"}:
            a, b = b, a
        if group in STRUCTURE:
            outgoing[a].add(b)
            incoming[b].add(a)
        elif edge.relation_type not in PEERS:
            attached[a].add(b)
            attached[b].add(a)
        if edge.relation_type not in PEERS:
            for pid, other in ((a, b), (b, a)):
                groups[pid].add(group)
                docs[pid].update(r.doc_id for r in edge.sources)
                neighbors[pid].add(other)
        edges.append((a, b, edge, group))

    def rank(pid):
        counts = Counter(types[n] for n in neighbors[pid])
        score = (3 * len(groups[pid]) + 2 * counts["公司"] + counts["产品"] +
                 len(neighbors[pid]) + min(5, len(docs[pid])) + 4 * (types[pid] == "行业"))
        return (-score, nodes[pid].title, pid)

    # 推荐与全景图共用有来源的主干关系，优先覆盖上下游两侧及更多直接环节。
    def core_rank(pid):
        up, down = incoming[pid], outgoing[pid]
        return (-int(bool(up and down)), -len(up | down), *rank(pid))

    cores = sorted((pid for pid in incoming.keys() | outgoing.keys()
                    if not topic or nodes[pid].topic_id == topic), key=core_rank)
    recommended = cores[:8]
    if root is None:
        root = recommended[0] if recommended else None
    result = dict(root=root, cores=cores, recommended=recommended, nodes=[], edges=[], paths=[], clues=[], trade_paths=[])
    if not root:
        return result

    upstream = _walk({root}, incoming, depth)
    downstream = _walk({root}, outgoing, depth)
    spine = set(upstream) | set(downstream)
    visible = spine.union(*(attached[pid] for pid in spine))
    # 扩展参与方与产品的明示关系，但不把组织归属、技术或同类边串成供需。
    # 只沿有业务含义的组合继续查找。驱动方的其他业务不属于本专题。
    expandable = {"参与企业", "参与机构", "代表产品", "技术依赖", "技术使用", "生产", "研发", "组织归属"}
    frontier = set()
    for a, b, _, group in edges:
        if group in expandable:
            if a == root:
                frontier.add(b)
            if b == root:
                frontier.add(a)
    for _ in range(1, depth):
        if not frontier:
            break
        following = set()
        for a, b, _, group in edges:
            if group not in STRUCTURE | {"研发", "生产", "组织归属", "技术使用", "应用场景"}:
                continue
            if a in frontier and b not in visible:
                following.add(b)
            if b in frontier and a not in visible and group not in {"组织归属", "应用场景"}:
                following.add(a)
        visible.update(following)
        frontier = following
    peers = {b if a == root else a for a, b, edge, _ in edges
             if root in (a, b) and edge.relation_type in PEERS}
    visible.update(peers)
    for pid in sorted(visible, key=rank):
        level = None
        if pid == root:
            level = 0
        elif pid in upstream and pid in downstream:
            level = "cycle"
        elif pid in upstream:
            level = 1 - len(upstream[pid])
        elif pid in downstream:
            level = len(downstream[pid]) - 1
        result["nodes"].append(dict(id=pid, subtype=types[pid], level=level))

    def describe(edge):
        return dict(source=edge.from_page_id, target=edge.to_page_id, kind=edge.relation_type,
                    label=edge.label, symmetric=edge.symmetric, reason=edge.reason,
                    refs=[[r.doc_id, r.chunk_id] for r in edge.sources])

    if include_clues:
        result["clues"] = [describe(edge) for edge in mentions if root in (edge.from_page_id, edge.to_page_id)]
    for paths, reverse in ((upstream, True), (downstream, False)):
        for path in paths.values():
            if len(path) > 1:
                result["paths"].append(path[::-1] if reverse else path)
    covered = {(a, b) for path in result["paths"] for a, b in zip(path, path[1:])}
    trade_pairs = set()
    for a, b, edge, group in edges:
        if a not in visible or b not in visible:
            continue
        if group in STRUCTURE and (a, b) not in covered:
            result["paths"].append([a, b])
            covered.add((a, b))
        if edge.relation_type in TRADE:
            trade_pairs.add((a, b))
        result["edges"].append(dict(**describe(edge), start=a, end=b, group=group,
                                    flow=group in STRUCTURE, trade=edge.relation_type in TRADE))
    result["trade_paths"] = [path for path in result["paths"]
                             if all(pair in trade_pairs for pair in zip(path, path[1:]))]
    shown = {pair for path in result["trade_paths"] for pair in zip(path, path[1:])}
    result["trade_paths"].extend([a, b] for a, b in sorted(trade_pairs - shown))
    return result
