import { anchorCommunities, spreadNodes, topicLabelBox, untangleTopic } from "./graph-spacing.mjs";
import Sigma from "sigma";
import { MultiGraph } from "graphology";
import forceAtlas2 from "graphology-layout-forceatlas2";
import { EdgeArrowProgram, EdgeRectangleProgram } from "sigma/rendering";

const workspace = document.getElementById("graph-workspace");
const byId = id => document.getElementById(id);
const palette = [
  "#68b4c8", "#d5af63", "#a0a9df", "#d68ca1", "#91bd79", "#75a9db",
  "#d5a375", "#ba98d7", "#67b8ac", "#c5bd70", "#d094bb", "#8fbba1",
  "#e0ad70", "#83bccc", "#db91b0", "#a3c981", "#a4a6e0", "#d5a298",
  "#79bba7", "#bfa7e1", "#d1ba72", "#83b4d8", "#d19aa6", "#a6c297",
];
const colors = {
  background: "#101c29", label: "#e6edf4",
  hoverBackground: "#203244", hoverBorder: "#81c9db",
  edge: "#3c526c", mention: "#766341", edgeMuted: "#2c4052", mentionMuted: "#493e2e",
  edgeActive: "#81c9db", mentionActive: "#e1b768",
};

// 保留主题色相，选中时仅降低背景节点亮度。
function mutedTopicColor(color) {
  const base = colors.background.slice(1).match(/../g).map(value => parseInt(value, 16));
  const rgb = color.slice(1).match(/../g).map(value => parseInt(value, 16));
  return "#" + rgb.map((value, index) => Math.round(base[index] + (value - base[index]) * .46)
    .toString(16).padStart(2, "0")).join("");
}
const scope = new URLSearchParams(workspace.dataset.scope);
const canvas = byId("graph-canvas");
const inspector = byId("graph-inspector");
const status = byId("graph-status");
const search = byId("graph-search");
const searchResults = byId("graph-search-results");
const relationSelect = byId("graph-relation");
const isolatedCheckbox = byId("graph-isolated");
const focusButton = byId("graph-focus");
const overviewButton = byId("graph-overview");
const modeSelect = byId("graph-mode");
let graph, renderer, snapshot;
const modePositions = new Map();
let nodes = new Map(), topics = new Map(), edges = new Map(), incident = new Map();
let selectedNode = null, selectedEdge = null, selectedTopic = "", focused = false;
let visibleNodes = new Set(), matchingEdges = new Set();
let hoveredEdge = null;
let modeDegrees = new Map();
let selectedRelationNodes = new Set();

function element(tag, text, className) {
  const item = document.createElement(tag);
  if (text !== undefined) item.textContent = text;
  if (className) item.className = className;
  return item;
}

function button(text, click, className) {
  const item = element("button", text, className);
  item.type = "button";
  item.addEventListener("click", click);
  return item;
}

function link(text, url) {
  const item = element("a", text);
  item.href = url;
  item.target = "_blank";
  item.rel = "noopener";
  return item;
}

function wikiUrl(id) {
  return "/wiki/pages/" + encodeURIComponent(id) + "?" + scope;
}

function topicColor(topic) {
  return topic?.color || "#91a7b8";
}

function showStatus(text) {
  status.textContent = text;
  status.hidden = !text;
}

// 将图谱快照中的节点和边转换为渲染器使用的图对象并返回。
function buildNetwork(data) {
  const network = new MultiGraph();
  nodes = new Map(data.nodes.map(node => [node.page_id, node]));
  edges = new Map(data.edges.map(edge => [edge.edge_id, edge]));
  incident = new Map(data.nodes.map(node => [node.page_id, []]));
  topics = new Map(data.topics.map((topic, index) => [
    topic.topic_id, { ...topic, color: topic.topic_id === "isolated" ? "#8296a8" : palette[index % palette.length] },
  ]));
  const groups = new Map(data.topics.map(topic => [topic.topic_id, []]));
  data.nodes.forEach(node => groups.get(node.topic_id).push(node));

  // 每个主题先在自己的局部坐标系内分布。
  groups.forEach((members, topicId) => {
    members.forEach((node, index) => {
      const spiral = index * 2.399963;
      const distance = Math.sqrt(index) * 4;
      network.addNode(node.page_id, {
        x: distance * Math.cos(spiral),
        y: distance * Math.sin(spiral),
        label: node.title, size: nodeSize(node.degree),
        color: topicColor(topics.get(topicId)),
      });
    });
  });
  data.edges.forEach(edge => {
    const mention = edge.kind === "mention";
    const attributes = {
      label: edge.label, size: mention ? .65 : Math.min(1.55, .5 + Math.log1p(edge.weight) * .36),
      weight: mention ? .2 : Math.log1p(Math.max(1, edge.weight)), mention,
      color: mention ? colors.mention : colors.edge, type: edge.symmetric ? "line" : "arrow",
    };
    if (edge.symmetric) network.addUndirectedEdgeWithKey(edge.edge_id, edge.from_page_id, edge.to_page_id, attributes);
    else network.addDirectedEdgeWithKey(edge.edge_id, edge.from_page_id, edge.to_page_id, attributes);
    incident.get(edge.from_page_id).push(edge);
    incident.get(edge.to_page_id).push(edge);
  });
  return network;
}

async function relaxNetwork(network) {
  if (network.order < 2 || !network.size) return;
  const settings = { ...forceAtlas2.inferSettings(network), linLogMode: true, gravity: .35, scalingRatio: 3 };
  if (network.order < 1000) {
    forceAtlas2.assign(network, { iterations: 80, settings });
  } else {
    const rounds = network.order > 5000 ? 4 : 8;
    // 小批迭代并让出浏览器主线程，保持布局过程中的页面响应。
    for (let index = 0; index < rounds; index++) {
      await new Promise(resolve => setTimeout(resolve, 0));
      forceAtlas2.assign(network, { iterations: 10, settings });
    }
  }
}

// 保持局部布局的形状，将其平移、缩放至指定半径。
function normalizePositions(network, radius) {
  let x = 0, y = 0, extent = 0;
  network.forEachNode((id, position) => {
    x += position.x / network.order;
    y += position.y / network.order;
  });
  network.forEachNode((id, position) => {
    extent = Math.max(extent, Math.hypot(position.x - x, position.y - y));
  });
  const scale = extent ? radius / extent : 1;
  network.forEachNode((id, position) => {
    network.mergeNodeAttributes(id, { x: (position.x - x) * scale, y: (position.y - y) * scale });
  });
}

async function layout(network, mode = modeSelect.value) {
  const groups = new Map();
  const overview = new MultiGraph();
  network.forEachNode((id, attributes) => {
    const topicId = nodes.get(id).topic_id;
    if (!groups.has(topicId)) {
      groups.set(topicId, new MultiGraph());
      const index = overview.order;
      const angle = index * 2.399963;
      overview.addNode(topicId, { x: Math.sqrt(index) * Math.cos(angle), y: Math.sqrt(index) * Math.sin(angle) });
    }
    groups.get(topicId).addNode(id, { ...attributes });
  });
  network.forEachEdge((id, attributes, from, to) => {
    if (mode === "basic" && attributes.mention) return;
    const left = nodes.get(from).topic_id, right = nodes.get(to).topic_id;
    if (left === right) {
      groups.get(left).addUndirectedEdgeWithKey(id, from, to, { weight: attributes.weight });
    } else {
      overview.addUndirectedEdgeWithKey(id, left, right, { weight: attributes.weight });
    }
  });

  // 主题内部由真实关系决定形状，主题之间由跨主题关系决定大致位置。
  const gap = 12;
  const blocks = [];
  for (const [id, local] of groups) {
    if (mode === "detailed") anchorCommunities(local, topics.get(id));
    await relaxNetwork(local);
    const radius = local.order > 1 ? 6.5 * Math.sqrt(local.order) : 3;
    normalizePositions(local, radius);
    untangleTopic(local);
    blocks.push({ id, local, radius });
    if (blocks.length % 20 === 0) await new Promise(resolve => setTimeout(resolve, 0));
  }
  await relaxNetwork(overview);
  const areaRadius = Math.sqrt(blocks.reduce((sum, block) => sum + (block.radius + gap / 2) ** 2, 0));
  normalizePositions(overview, areaRadius);

  // 将每个主题视为有边界的圆形区域，给不同主题留出固定间距。
  // 有冲突时沿目标位置向外寻找最近的可用空间，保证主题区域不会相交。
  const placed = [];
  for (const block of blocks.sort((a, b) => b.radius - a.radius)) {
    const preferred = overview.getNodeAttributes(block.id);
    let x = preferred.x, y = preferred.y;
    const fits = (x, y) => placed.every(other =>
      Math.hypot(x - other.x, y - other.y) >= block.radius + other.radius + gap);
    const step = Math.max(gap / 2, block.radius / 2);
    for (let ring = step; !fits(x, y); ring += step) {
      const samples = Math.ceil(2 * Math.PI * ring / step);
      for (let index = 0; index < samples; index++) {
        const angle = index * Math.PI * 2 / samples;
        x = preferred.x + ring * Math.cos(angle);
        y = preferred.y + ring * Math.sin(angle);
        if (fits(x, y)) break;
      }
    }
    placed.push({ x, y, radius: block.radius });
    block.local.forEachNode((id, position) => {
      network.mergeNodeAttributes(id, { x: position.x + x, y: position.y + y });
    });
  }
  spreadNodes(network, mode === "detailed");
}

function otherEnd(edge, id) {
  return edge.from_page_id === id ? edge.to_page_id : edge.from_page_id;
}

function nodeSize(degree) {
  return Math.min(10, 3.1 + 1.75 * Math.log1p(degree));
}

function edgeInMode(edge) {
  return modeSelect.value === "detailed" || edge.kind !== "mention";
}

function edgeAllowed(edge) {
  return edgeInMode(edge) && (!relationSelect.value || edge.relation_type === relationSelect.value);
}

function updateRelationOptions() {
  const previous = relationSelect.value;
  relationSelect.replaceChildren(new Option("全部关系", ""));
  const types = new Map(snapshot.edges.filter(edgeInMode).map(edge => [
    edge.relation_type, edge.kind === "mention" ? "Wiki 引用线索" : edge.label,
  ]));
  for (const [value, label] of [...types].sort((a, b) => a[1].localeCompare(b[1]))) {
    relationSelect.add(new Option(label, value));
  }
  if (types.has(previous)) relationSelect.value = previous;
}

// 只在静止帧建立屏幕空间占位表，用实际字宽避开节点和已绘制的文字。
let obstacles, navigating = false;
const labelWidths = new Map();
function visitCells(box, visit) {
  for (let y = Math.floor(box.top / 48); y <= Math.floor(box.bottom / 48); y++) {
    for (let x = Math.floor(box.left / 48); x <= Math.floor(box.right / 48); x++) {
      if (visit(x + y * 65536)) return true;
    }
  }
  return false;
}

function reserve(box) {
  visitCells(box, key => {
    if (!obstacles.has(key)) obstacles.set(key, []);
    obstacles.get(key).push(box);
  });
}

function occupied(box) {
  return visitCells(box, key => obstacles.get(key)?.some(other =>
    box.left < other.right && box.right > other.left && box.top < other.bottom && box.bottom > other.top));
}

function indexNodes(width, height) {
  obstacles = new Map();
  const bounds = new Map();
  for (const id of visibleNodes) {
    const node = renderer.getNodeDisplayData(id);
    if (!node) continue;
    const { x, y } = renderer.framedGraphToViewport(node);
    const r = renderer.scaleSize(node.size) + 2;
    if (x + r < 0 || y + r < 0 || x - r > width || y - r > height) continue;
    reserve({ left: x-r, right: x+r, top: y-r, bottom: y+r });
    const topicId = nodes.get(id).topic_id;
    if (focused || (selectedTopic && topicId !== selectedTopic)) continue;
    const group = bounds.get(topicId) || {left:Infinity, right:-Infinity, top:Infinity, bottom:-Infinity};
    group.left = Math.min(group.left, x-r);
    group.right = Math.max(group.right, x+r);
    group.top = Math.min(group.top, y-r);
    group.bottom = Math.max(group.bottom, y+r);
    bounds.set(topicId, group);
  }
  if (!bounds.size) return;

  // 与节点名共用占位表。优先排布大主题，画在 Sigma 的文字层，不参与拾取。
  const context = renderer.getCanvases().labels.getContext("2d");
  context.save();
  context.font = `700 14px ${renderer.getSetting("labelFont")}`;
  context.textBaseline = "middle";
  context.textAlign = "center";
  for (const topic of topics.values()) {
    const group = bounds.get(topic.topic_id);
    if (!group) continue;
    const box = topicLabelBox(group, context.measureText(topic.title).width, width, height, occupied);
    if (!box) continue;
    reserve(box);
    const {left,top,right,bottom} = box;
    context.beginPath();
    context.roundRect(left+1, top+1, right-left-2, bottom-top-2, 6);
    context.fillStyle = "rgba(9,18,39,.94)";
    context.fill();
    context.strokeStyle = topic.color + "80";
    context.lineWidth = 1;
    context.stroke();
    context.fillStyle = topic.color;
    context.fillText(topic.title, (left+right)/2, (top+bottom)/2+1);
  }
  context.restore();
}

function drawReadableNodeLabel(context, data, settings) {
  if (navigating || !renderer || !data.label || data.highlighted) return;
  const { width, height } = renderer.getDimensions();
  if (!obstacles) indexNodes(width, height);
  context.font = `${settings.labelWeight} ${settings.labelSize}px ${settings.labelFont}`;
  let w = labelWidths.get(data.label);
  if (!w) {
    w = Math.ceil(context.measureText(data.label).width);
    labelWidths.set(data.label, w);
  }
  const h = settings.labelSize + 4;
  const dx = data.size + 7 + w / 2, dy = data.size + 5 + h / 2;
  const side = data.x < width / 2 ? -1 : 1;
  for (const [ox, oy] of [[side*dx,0], [-side*dx,0], [0,-dy], [0,dy]]) {
    const x = Math.round(data.x + ox), y = Math.round(data.y + oy);
    const box = { left:x-w/2-4, right:x+w/2+4, top:y-h/2-2, bottom:y+h/2+2 };
    if (box.left < 2 || box.right > width-2 || box.top < 2 || box.bottom > height-2 || occupied(box)) continue;
    reserve(box);
    context.save();
    context.fillStyle = "rgba(10,19,41,.88)";
    context.fillRect(box.left, y-h/2, w+8, h);
    context.textAlign = "center";
    context.textBaseline = "middle";
    context.fillStyle = "rgba(225,235,251,.86)";
    context.fillText(data.label, x, y);
    context.restore();
    break;
  }
}

// Pick a free side of the node, preferring gaps between its visible edges.
function focusLabelPosition(data, width, height) {
  const viewport = renderer.getDimensions();
  if (!obstacles) indexNodes(viewport.width, viewport.height);
  const rays = [];
  for (const edge of incident.get(data.key) || []) {
    if (!matchingEdges.has(edge.edge_id)) continue;
    const point = renderer.framedGraphToViewport(renderer.getNodeDisplayData(otherEnd(edge, data.key)));
    rays.push({x: point.x - data.x, y: point.y - data.y});
  }
  const r = data.size + 9;
  let best, cost = Infinity;
  for (const [dx, dy] of [[1,0],[-1,0],[0,-1],[0,1],[.72,-.72],[-.72,-.72],[.72,.72],[-.72,.72]]) {
    const x = data.x + dx * r - (dx < 0 ? width : dx ? 0 : width/2);
    const y = data.y + dy * r - (dy < 0 ? height : dy ? 0 : height/2);
    if (x < 2 || x+width > viewport.width-2 || y < 2 || y+height > viewport.height-2) continue;
    const box = {left:x-2, right:x+width+2, top:y-2, bottom:y+height+2};
    let score = occupied(box) ? rays.length + 1 : 0;
    for (const v of rays) {
      // Intersect the segment with the horizontal and vertical slabs of the label.
      const tx = (x-data.x) / (v.x || 1e-9), ux = (x+width-data.x) / (v.x || 1e-9);
      const ty = (y-data.y) / (v.y || 1e-9), uy = (y+height-data.y) / (v.y || 1e-9);
      if (Math.max(0, Math.min(tx,ux), Math.min(ty,uy)) <= Math.min(1, Math.max(tx,ux), Math.max(ty,uy))) score++;
    }
    if (score < cost) { cost = score; best = {x, y}; }
    if (!score) break;
  }
  return best;
}

function drawFocusedNode(context, data, settings) {
  context.save();
  context.beginPath();
  context.arc(data.x, data.y, data.size + 3, 0, Math.PI * 2);
  context.strokeStyle = colors.hoverBorder;
  context.lineWidth = 2;
  context.stroke();
  if (data.label) {
    context.font = `${settings.labelWeight} ${settings.labelSize}px ${settings.labelFont}`;
    context.textBaseline = "middle";
    const width = Math.min(renderer.getDimensions().width - 8, context.measureText(data.label).width + 16);
    const height = settings.labelSize + 12;
    const position = focusLabelPosition(data, width, height);
    if (!position) { context.restore(); return; }
    const {x, y} = position;
    context.fillStyle = colors.hoverBackground;
    context.strokeStyle = colors.hoverBorder;
    context.lineWidth = 1;
    context.beginPath();
    context.roundRect(x, y, width, height, 5);
    context.fill();
    context.stroke();
    context.fillStyle = colors.label;
    context.fillText(data.label, x + 8, y + height / 2, width - 16);
  }
  context.restore();
}

function drawHoveredRelationLabel(context, edge, source, target, settings) {
  if (!edge.forceLabel || !edge.label) return;
  const dx = target.x - source.x;
  const dy = target.y - source.y;
  const distance = Math.hypot(dx, dy);
  if (!distance) return;
  const sign = dx > 0 ? -1 : 1;
  const offset = 12 + edge.size / 2;
  const x = (source.x + target.x) / 2 - sign * dy / distance * offset;
  const y = (source.y + target.y) / 2 + sign * dx / distance * offset;
  const height = settings.edgeLabelSize + 10;
  context.save();
  context.font = `${settings.edgeLabelWeight} ${settings.edgeLabelSize}px ${settings.edgeLabelFont}`;
  const width = context.measureText(edge.label).width + 14;
  context.fillStyle = colors.hoverBackground;
  context.strokeStyle = colors.hoverBorder;
  context.lineWidth = 1;
  context.beginPath();
  context.roundRect(x - width / 2, y - height / 2, width, height, 5);
  context.fill();
  context.stroke();
  context.fillStyle = colors.label;
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillText(edge.label, x, y);
  context.restore();
}

function updateVisibility() {
  if (!graph) return;
  modeDegrees = new Map([...incident].map(([id, relations]) => [
    id, new Set(relations.filter(edgeInMode).map(edge => otherEnd(edge, id))).size,
  ]));
  const connected = id => modeDegrees.get(id) > 0;
  const eligible = id => {
    const node = nodes.get(id);
    return (isolatedCheckbox.checked || connected(id)) && (!selectedTopic || node.topic_id === selectedTopic);
  };
  const allowed = new Set([...nodes.keys()].filter(eligible));
  // 主题是浏览筛选条件，选中对象时仍展示它跨主题的直接邻居。
  if (selectedTopic && selectedNode && (isolatedCheckbox.checked || connected(selectedNode))) {
    allowed.add(selectedNode);
    for (const edge of incident.get(selectedNode)) {
      if (edgeAllowed(edge)) allowed.add(otherEnd(edge, selectedNode));
    }
  }
  if (focused && selectedNode) {
    const reached = new Set([selectedNode]);
    for (const edge of incident.get(selectedNode)) {
      const other = otherEnd(edge, selectedNode);
      if (edgeAllowed(edge) && allowed.has(other)) reached.add(other);
    }
    visibleNodes = new Set([...reached].filter(id => allowed.has(id)));
  } else {
    visibleNodes = allowed;
  }
  matchingEdges = new Set(snapshot.edges.filter(edge =>
    visibleNodes.has(edge.from_page_id) && visibleNodes.has(edge.to_page_id) &&
    edgeAllowed(edge)
  ).map(edge => edge.edge_id));
  if (!visibleNodes.has(selectedNode)) selectedNode = null;
  if (!matchingEdges.has(selectedEdge)) selectedEdge = null;
  if (!matchingEdges.has(hoveredEdge)) hoveredEdge = null;
  selectedRelationNodes = new Set((incident.get(selectedNode) || [])
    .filter(edge => matchingEdges.has(edge.edge_id)).map(edge => otherEnd(edge, selectedNode)));
  if (selectedEdge) {
    const edge = edges.get(selectedEdge);
    selectedRelationNodes = new Set([edge.from_page_id, edge.to_page_id]);
  }
  if (!selectedNode) focused = false;
  focusButton.disabled = !selectedNode;
  focusButton.setAttribute("aria-pressed", String(focused && !!selectedNode));
  overviewButton.setAttribute("aria-pressed", String(!focused));
  const mentionCount = snapshot.edges.filter(edge => edge.kind === "mention").length;
  const detailed = modeSelect.value === "detailed";
  const isolatedCount = [...modeDegrees.values()].filter(degree => degree === 0).length;
  byId("graph-mention-legend").hidden = !detailed;
  byId("graph-statistics").textContent =
    `${snapshot.nodes.length} 个知识对象 · ${snapshot.edges.length - mentionCount} 条关系` +
    (detailed ? ` · ${mentionCount} 条引用线索` : "") +
    ` · ${snapshot.topics.filter(t => t.topic_id !== "isolated").length} 个主题` +
    (isolatedCount ? ` · ${isolatedCount} 个未关联` : "");
  showStatus(!snapshot.nodes.length ? "知识库暂无 Wiki 页面" : !visibleNodes.size ? "当前筛选条件下没有知识对象" : "");
  renderer?.refresh();
}

// 让触控板每帧只更新一次相机。滚轮缩放以光标为中心，不为每次滚轮事件做 GPU 拾取。
let wheelFrame = 0, wheelDelta = 0, anchor, settle;
function startNavigation() {
  navigating = true;
  canvas.classList.add("navigating");
  clearTimeout(settle);
  settle = setTimeout(() => {
    navigating = false;
    canvas.classList.remove("navigating");
    renderer?.scheduleRender();
  }, 100);
}

canvas.addEventListener("wheel", event => {
  if (!renderer || !event.deltaY) return;
  event.preventDefault();
  event.stopPropagation();
  const rect = canvas.getBoundingClientRect();
  anchor = { x: event.clientX - rect.left, y: event.clientY - rect.top };
  const scale = event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? rect.height : 1;
  wheelDelta += event.deltaY * scale * (event.ctrlKey ? .009 : .002);
  if (wheelFrame) return;
  wheelFrame = requestAnimationFrame(() => {
    wheelFrame = 0;
    const delta = Math.max(-.35, Math.min(.35, wheelDelta));
    wheelDelta = 0;
    if (!renderer) return;
    const camera = renderer.getCamera();
    const ratio = camera.getBoundedRatio(camera.ratio * Math.exp(delta));
    camera.setState(renderer.getViewportZoomedState(anchor, ratio));
  });
}, { capture: true, passive: false });

function installRenderer() {
  labelWidths.clear();
  renderer?.kill();
  renderer = new Sigma(graph, canvas, {
    allowInvalidContainer: true,
    hideLabelsOnMove: true, stagePadding: 24,
    minCameraRatio: .035, maxCameraRatio: 4, inertiaDuration: 100, inertiaRatio: 1.4,
    enableEdgeEvents: true,
    renderEdgeLabels: true,
    edgeProgramClasses: { line: EdgeRectangleProgram, arrow: EdgeArrowProgram },
    labelColor: { color: colors.label },
    defaultDrawNodeLabel: drawReadableNodeLabel,
    defaultDrawNodeHover: drawFocusedNode,
    edgeLabelFont: getComputedStyle(document.body).fontFamily, edgeLabelSize: 12, edgeLabelWeight: "600",
    defaultDrawEdgeLabel: drawHoveredRelationLabel,
    labelFont: getComputedStyle(document.body).fontFamily, labelSize: 13, labelWeight: "500",
    labelRenderedSizeThreshold: 4, labelDensity: .32, labelGridCellSize: 86, zIndex: true,
    nodeReducer: (id, data) => {
      if (!visibleNodes.has(id)) return { ...data, hidden: true };
      data = { ...data, size: nodeSize(modeDegrees.get(id)) };
      if (id === selectedNode) return { ...data, size: data.size + 3, forceLabel: true, highlighted: true, zIndex: 3 };
      if (selectedRelationNodes.has(id)) return { ...data, forceLabel: true, zIndex: 2 };
      if ((selectedNode || selectedEdge) && !focused) {
        return { ...data, color: mutedTopicColor(data.color), label: "", forceLabel: false, zIndex: 0 };
      }
      return { ...data, color: data.color + "d5" };
    },
    edgeReducer: (id, data) => {
      if (!matchingEdges.has(id)) return { ...data, hidden: true };
      const edge = edges.get(id);
      const hovered = id === hoveredEdge;
      if (hovered) {
        return { ...data, color: edge.kind === "mention" ? colors.mentionActive : colors.edgeActive,
          size: data.size + 1, label: edge.label, forceLabel: true, zIndex: 4 };
      }
      if (id === selectedEdge || (selectedNode && (edge.from_page_id === selectedNode || edge.to_page_id === selectedNode))) {
        return { ...data, color: edge.kind === "mention" ? colors.mentionActive : colors.edgeActive,
          size: data.size + .4, label: "", forceLabel: false, zIndex: 3 };
      }
      if ((selectedNode || selectedEdge) && !focused) return { ...data, color: edge.kind === "mention" ? colors.mentionMuted : colors.edgeMuted, label: "", forceLabel: false, zIndex: 0 };
      return { ...data, label: "", forceLabel: false };
    },
  });
  renderer.on("beforeRender", () => { obstacles = null; });
  // 缩小后 Sigma 可能跳过所有节点名，仍需为可见社群绘制标题。
  renderer.on("afterRender", () => {
    if (!obstacles && visibleNodes.size) {
      const {width, height} = renderer.getDimensions();
      indexNodes(width, height);
    }
  });
  renderer.getCamera().on("updated", startNavigation);
  renderer.on("clickNode", ({ node }) => selectNode(node));
  renderer.on("clickEdge", ({ edge }) => selectEdge(edge));
  renderer.on("enterEdge", ({ edge }) => {
    if (navigating || !matchingEdges.has(edge)) return;
    hoveredEdge = edge;
    renderer.scheduleRefresh({ partialGraph: { edges: [edge] } });
  });
  const clearHover = () => {
    if (hoveredEdge === null) return;
    const previous = hoveredEdge;
    hoveredEdge = null;
    renderer.scheduleRefresh({ partialGraph: { edges: [previous] } });
  };
  renderer.getCamera().on("updated", clearHover);
  renderer.on("leaveEdge", clearHover);
  renderer.on("enterNode", clearHover);
  renderer.on("leaveStage", clearHover);
  renderer.on("clickStage", () => {
    if (focused) return;
    selectedNode = selectedEdge = null;
    renderInspector();
    updateVisibility();
  });
}

function renderTopics() {
  const target = byId("graph-topics");
  target.replaceChildren();
  for (const topic of topics.values()) {
    const item = button("", () => {
      selectedTopic = topic.topic_id === selectedTopic ? "" : topic.topic_id;
      if (selectedTopic && snapshot.nodes.some(node =>
        node.topic_id === selectedTopic && !modeDegrees.get(node.page_id))) isolatedCheckbox.checked = true;
      focused = false;
      selectedNode = selectedEdge = null;
      renderTopics();
      renderInspector();
      updateVisibility();
      fitVisibleNodes();
    }, "graph-topic");
    item.setAttribute("aria-pressed", String(selectedTopic === topic.topic_id));
    const dot = element("span", "", "graph-dot");
    dot.style.background = topic.color;
    item.append(dot, element("span", topic.title), element("span", String(topic.count), "graph-topic-count"));
    target.append(item);
  }
}

function renderSearch() {
  const term = search.value.trim().toLocaleLowerCase();
  searchResults.replaceChildren();
  searchResults.hidden = !term;
  if (!term) return;
  const found = snapshot.nodes.filter(node =>
    [node.title, ...node.aliases].some(value => value.toLocaleLowerCase().includes(term))
  ).sort((a, b) => Number(b.title.toLocaleLowerCase() === term) - Number(a.title.toLocaleLowerCase() === term)
    || b.degree - a.degree || a.title.localeCompare(b.title));
  for (const node of found.slice(0, 20)) {
    searchResults.append(button(node.title, () => {
      selectedTopic = "";
      isolatedCheckbox.checked = true;
      focused = false;
      search.value = node.title;
      searchResults.hidden = true;
      renderTopics();
      selectNode(node.page_id, true);
    }));
  }
  if (!found.length) searchResults.append(element("p", "没有匹配的知识对象"));
}

function selectNode(id, center = false) {
  if (!nodes.has(id)) return;
  selectedNode = id;
  selectedEdge = null;
  updateVisibility();
  renderInspector();
  if (selectedTopic) {
    fitVisibleNodes();
  } else if (center) {
    const position = renderer?.getNodeDisplayData(id);
    if (position) renderer.getCamera().animate({ x: position.x, y: position.y, ratio: Math.min(.7, renderer.getCamera().ratio) });
  }
}

function fitVisibleNodes() {
  if (!renderer || !visibleNodes.size) return;
  const positions = [...visibleNodes].map(id => renderer.getNodeDisplayData(id)).filter(Boolean);
  if (!positions.length) return;
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const { x, y } of positions) {
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  }
  const ratio = Math.max(.18, Math.max(maxX - minX, maxY - minY) * 1.12);
  renderer.getCamera().animate({ x: (minX + maxX) / 2, y: (minY + maxY) / 2, ratio });
}

function selectEdge(id) {
  selectedNode = null;
  selectedEdge = id;
  focused = false;
  updateVisibility();
  renderInspector();
}

function evidenceList(edge) {
  const evidence = element("div", undefined, "graph-evidence");
  for (const ref of edge.sources) {
    const item = link(`查看原文片段 · Chunk ${ref.chunk_id}`,
      "/wiki/documents/" + encodeURIComponent(ref.doc_id) + "/chunks/" + encodeURIComponent(ref.chunk_id) + "?" + scope);
    item.title = ref.doc_id;
    evidence.append(item);
  }
  if (edge.kind === "mention") evidence.append(link("查看提及该对象的 Wiki ↗", wikiUrl(edge.from_page_id)));
  return evidence;
}

function relationCard(edge, nodeId = null) {
  const row = element("div", undefined, "graph-connection");
  const from = nodes.get(edge.from_page_id), to = nodes.get(edge.to_page_id);
  const arrow = edge.symmetric ? " ↔ " : " → ";
  row.append(element("strong", from.title + arrow + edge.label + arrow + to.title));
  row.append(element("p", edge.reason));
  row.append(element("p", edge.kind === "mention"
    ? (edge.sources.length ? `Wiki 事实引用线索 · ${edge.weight} 份来源文档` : "Wiki 摘要引用线索")
    : `${edge.weight} 份来源文档`));
  if (nodeId) {
    const other = otherEnd(edge, nodeId);
    row.append(button("探索 " + nodes.get(other).title, () => {
      if (selectedTopic && nodes.get(other).topic_id !== selectedTopic) selectedTopic = "";
      renderTopics();
      selectNode(other, true);
    }));
  }
  row.append(evidenceList(edge));
  return row;
}

function renderInspector() {
  inspector.replaceChildren(element("h2", "知识详情"));
  if (selectedEdge) {
    const edge = edges.get(selectedEdge);
    inspector.append(element("h3", "关系证据"));
    // 同一对对象可能具有多种关系，即使线条重叠也可逐条查阅。
    const pair = new Set([edge.from_page_id, edge.to_page_id]);
    for (const candidate of incident.get(edge.from_page_id)) {
      if (pair.has(candidate.from_page_id) && pair.has(candidate.to_page_id) && edgeAllowed(candidate)) {
        inspector.append(relationCard(candidate));
      }
    }
    inspector.append(button("探索 " + nodes.get(edge.from_page_id).title, () => selectNode(edge.from_page_id, true)));
    inspector.append(button("探索 " + nodes.get(edge.to_page_id).title, () => selectNode(edge.to_page_id, true)));
    return;
  }
  const node = nodes.get(selectedNode);
  if (!node) {
    inspector.append(element("p", "选择图中的知识对象或关系，查看摘要和原文依据。"));
    return;
  }
  inspector.append(element("h2", node.title, "graph-detail-title"));
  const meta = element("div", undefined, "graph-detail-meta");
  const relations = incident.get(node.page_id).filter(edgeAllowed);
  const neighbors = new Set(relations.map(edge => otherEnd(edge, node.page_id)));
  meta.append(element("span", neighbors.size + " 个关联对象"), element("span", node.document_count + " 份来源文档"));
  inspector.append(meta, element("p", topics.get(node.topic_id).title), element("p", node.summary || "暂无页面摘要。"),
    link("打开 Wiki 页面 ↗", wikiUrl(node.page_id)));
  inspector.append(element("h3", "关联知识对象"));
  for (const edge of relations) inspector.append(relationCard(edge, node.page_id));
  if (!relations.length) inspector.append(element("p", "当前关系范围内暂无关联对象。"));
}

function resetFilters() {
  selectedTopic = "";
  selectedNode = selectedEdge = hoveredEdge = null;
  focused = false;
  search.value = "";
  searchResults.hidden = true;
  relationSelect.value = "";
  isolatedCheckbox.checked = !snapshot.edges.some(edgeInMode);
  renderTopics();
  updateVisibility();
  renderInspector();
}

// 两种关系模式从相同的初始位置独立布局。切换回来时恢复坐标，避免重复计算。
async function applyModeLayout() {
  const mode = modeSelect.value;
  if (!modePositions.has(mode)) {
    const working = graph.copy();
    working.updateEachNodeAttributes((id, attrs) => ({ ...attrs, ...modePositions.get("initial").get(id) }));
    await layout(working, mode);
    modePositions.set(mode, new Map(working.mapNodes((id, {x,y}) => [id, {x,y}])));
  }
  const positions = modePositions.get(mode);
  graph.updateEachNodeAttributes((id, attrs) => ({ ...attrs, ...positions.get(id) }));
}

// 按当前知识库请求图谱快照，加载成功后更新图形和交互面板。
async function loadGraph() {
  const refresh = byId("graph-refresh");
  modeSelect.disabled = refresh.disabled = true;
  showStatus("正在读取知识关系并计算主题…");
  try {
    const response = await fetch(workspace.dataset.url, { cache: "no-store" });
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw Error(typeof error.detail === "string" ? error.detail : "图谱读取失败");
    }
    snapshot = await response.json();
    const score = value => Number.isFinite(value) ? value.toFixed(3) : "—";
    const quality = byId("graph-quality");
    const agreement = snapshot.neighbor_agreement;
    const percent = Number.isFinite(agreement) ? (agreement * 100).toFixed(1) + "%" : "—";
    quality.textContent = `模块度 ${score(snapshot.modularity)} · 近邻同主题率 ${percent}`;
    quality.title = `模块度衡量全库混合图的社群结构。近邻同主题率统计 ${snapshot.silhouette_samples} 个已归类且有向量的页面中，每页按余弦相似度取最近的 5 个其他页面（不足则取全部），计算同主题占比的平均值。— 表示无法计算。`;
    renderer?.kill();
    renderer = null;
    graph = buildNetwork(snapshot);
    updateRelationOptions();
    resetFilters();
    if (!graph.order) return;
    showStatus("正在布局知识图谱…");
    modePositions.clear();
    modePositions.set("initial", new Map(graph.mapNodes((id, {x,y}) => [id, {x,y}])));
    await applyModeLayout();
    installRenderer();
    updateVisibility();
    fitVisibleNodes();
    const initial = new URLSearchParams(window.location.search).get("pageId");
    if (initial && nodes.has(initial)) {
      if (!modeDegrees.get(initial)) isolatedCheckbox.checked = true;
      selectNode(initial);
      focused = true;
      updateVisibility();
      fitVisibleNodes();
    }
  } catch (error) {
    showStatus(error.message || "图谱加载失败，请刷新重试。");
  } finally {
    modeSelect.disabled = refresh.disabled = false;
  }
}

search.addEventListener("input", () => { if (snapshot) renderSearch(); });
search.addEventListener("keydown", event => {
  if (event.key === "Enter") searchResults.querySelector("button")?.click();
  if (event.key === "Escape") searchResults.hidden = true;
});
byId("graph-all-topics").addEventListener("click", () => { if (graph) resetFilters(); });
relationSelect.addEventListener("change", () => { updateVisibility(); renderInspector(); });
isolatedCheckbox.addEventListener("change", () => { updateVisibility(); renderInspector(); fitVisibleNodes(); });
modeSelect.addEventListener("change", async () => {
  if (!graph?.order) return;
  const refresh = byId("graph-refresh");
  modeSelect.disabled = refresh.disabled = true;
  try {
    await applyModeLayout();
  } catch (error) {
    showStatus(error.message || "切换布局失败，请刷新重试。");
    return;
  } finally {
    modeSelect.disabled = refresh.disabled = false;
  }
  hoveredEdge = null;
  updateRelationOptions();
  if (!snapshot.edges.some(edgeInMode) ||
      (selectedNode && !incident.get(selectedNode).some(edgeInMode))) {
    isolatedCheckbox.checked = true;
  }
  updateVisibility();
  renderInspector();
  fitVisibleNodes();
});
overviewButton.addEventListener("click", () => {
  if (!graph) return;
  resetFilters();
  fitVisibleNodes();
});
focusButton.addEventListener("click", () => {
  if (!selectedNode) return;
  focused = true;
  selectedTopic = "";
  renderTopics();
  updateVisibility();
  fitVisibleNodes();
});
byId("graph-reset").addEventListener("click", fitVisibleNodes);
byId("graph-refresh").addEventListener("click", loadGraph);
loadGraph();
