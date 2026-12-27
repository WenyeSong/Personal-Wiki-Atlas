// Work in layout coordinates once, before Sigma starts drawing. Grid queries keep
// short edges local even when the knowledge base contains many unrelated topics.
// 根据网络中的节点和可选的提及关系调整间距，直接更新节点坐标。
export function spreadNodes(network, includeMentions = true) {
  const points = network.mapNodes((id, {x, y, size}) => ({
    id, x, y, radius: 3.4 + .2 * size, seen: 0,
  }));
  const byId = new Map(points.map(p => [p.id, p]));
  const links = [];
  const pairs = new Map();
  network.forEachEdge((id, attrs, from, to) => {
    if (!includeMentions && attrs.mention) return;
    const pair = JSON.stringify(from < to ? [from, to] : [to, from]);
    const primary = !attrs.mention;
    if (pairs.has(pair)) {
      if (primary) pairs.get(pair).primary = true;
      return;
    }
    const link = {a:byId.get(from), b:byId.get(to), primary};
    pairs.set(pair, link);
    links.push(link);
  });

  const cell = 14;
  let stamp = 0;
  const grid = new Map();
  function nearby(x, y, visit) {
    const key = Math.floor(x / cell) + 65536 * Math.floor(y / cell);
    for (let row = -1; row <= 1; row++) {
      for (let col = -1; col <= 1; col++) {
        const bucket = grid.get(key + row * 65536 + col);
        if (bucket) for (const point of bucket) visit(point);
      }
    }
  }

  const rounds = points.length > 1000 ? 12 : 32;
  for (let pass = 0; pass < rounds; pass++) {
    grid.clear();
    for (const p of points) {
      const key = Math.floor(p.x / cell) + 65536 * Math.floor(p.y / cell);
      if (!grid.has(key)) grid.set(key, []);
      grid.get(key).push(p);
    }

    // Push unrelated nodes off the interior of a segment. Let both endpoints
    // share a small part of the correction, especially in tightly packed fans.
    if (pass < rounds - 4) for (const {a, b, primary} of links) {
      if (!primary && pass >= rounds / 2) continue;
      const vx = b.x - a.x, vy = b.y - a.y;
      const length = Math.hypot(vx, vy);
      if (length < 10) continue;
      const nx = -vy / length, ny = vx / length;
      stamp++;
      const avoid = p => {
        if (p === a || p === b || p.seen === stamp) return;
        p.seen = stamp;
        const dx = p.x - a.x, dy = p.y - a.y;
        const distance = dx * nx + dy * ny;
        const clearance = p.radius * (primary ? 1.05 : .8);
        if (Math.abs(distance) >= clearance) return;
        const t = (vx * dx + vy * dy) / (length * length);
        if (t <= 0 || t >= 1) return;
        const offset = ((distance < 0 ? -clearance : clearance) - distance) * .42;
        p.x += nx * offset;
        p.y += ny * offset;
        a.x -= nx * offset * (1-t) * .35;
        a.y -= ny * offset * (1-t) * .35;
        b.x -= nx * offset * t * .35;
        b.y -= ny * offset * t * .35;
      };
      const steps = Math.ceil(length / cell);
      for (let i = 0; i <= steps; i++) nearby(a.x + vx*i/steps, a.y + vy*i/steps, avoid);
    }

    // Finish with node separation so edge avoidance cannot leave circles stacked.
    for (const a of points) nearby(a.x, a.y, b => {
      if (a.id >= b.id) return;
      let dx = b.x - a.x, dy = b.y - a.y;
      if (!dx && !dy) dx = .001;
      const minimum = a.radius + b.radius;
      if (dx*dx + dy*dy >= minimum*minimum) return;
      const shift = (minimum / Math.hypot(dx, dy) - 1) * .5;
      a.x -= dx * shift;
      a.y -= dy * shift;
      b.x += dx * shift;
      b.y += dy * shift;
    });
  }
  for (const {id, x, y} of points) network.mergeNodeAttributes(id, {x, y});
}

// Only the disposable layout graph receives these springs. The renderer and
// inspector read the original evidence graph, including its original degrees.
// 根据主题词和社区中心给局部布局图添加辅助边。
export function anchorCommunities(local, topic) {
  const heads = topic?.community_heads || [];
  if (heads.length < 2) return;
  const term = topic.shared_term.toLowerCase();
  const root = local.findNode((id, attrs) => attrs.label.toLowerCase() === term) || heads[0];
  const targets = new Set(heads);
  local.forEachNode((id, attrs) => {
    if (attrs.label.toLowerCase().startsWith(term)) targets.add(id);
  });
  for (const id of targets) {
    if (id !== root && !local.hasEdge(root, id)) local.addUndirectedEdge(root, id, { weight: .8 });
  }
}

// Keep the topic footprint and node spacing intact. Swapping two positions
// only changes the segments incident to those two vertices.
// 在局部图中交换节点位置以减少连线交叉，直接修改布局。
export function untangleTopic(local) {
  if (local.order < 3 || local.order > 120 || !local.size || local.size > 240) return;
  const points = local.mapNodes((id, {x, y}) => ({id, x, y, links: []}));
  const byId = new Map(points.map(p => [p.id, p]));
  const lines = [];
  local.forEachEdge((id, attrs, from, to) => {
    const a = byId.get(from), b = byId.get(to);
    if (a.links.some(line => line.a === b || line.b === b)) return;
    const line = {a, b};
    lines.push(line);
    a.links.push(line);
    b.links.push(line);
  });

  const side = (a, b, c) => (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
  function cost(changed, first, second) {
    let score = 0;
    for (const {a,b} of changed) {
      const dx = b.x-a.x, dy = b.y-a.y;
      const length = Math.sqrt(dx*dx + dy*dy);
      score += length;
      for (const p of points) {
        if (p === a || p === b) continue;
        const projection = dx*(p.x-a.x) + dy*(p.y-a.y);
        if (projection <= 0 || projection >= length*length) continue;
        const distance = Math.abs(side(a,b,p)) / length;
        if (distance < 5) score += (5-distance)*16;
      }
      for (const {a:c,b:d} of lines) {
        if (side(a,b,c)*side(a,b,d) < 0 && side(c,d,a)*side(c,d,b) < 0) {
          // 两条线都移动时，另一次遍历也会计入这次交叉。
          score += (c === first || d === first || c === second || d === second) ? 22.5 : 45;
        }
      }
    }
    return score;
  }
  function swap(a,b) {
    const x = a.x, y = a.y;
    a.x = b.x; a.y = b.y;
    b.x = x; b.y = y;
  }
  // Bound work on dense topics.
  const rounds = Math.min(5, Math.ceil(1200000 / (points.length * lines.length ** 2)));
  for (let pass = 0; pass < rounds; pass++) {
    let improved = false;
    for (let i = 0; i < points.length; i++) {
      const a = points[i];
      for (const b of points.slice(i+1)) {
        if (!a.links.length && !b.links.length) continue;
        const changed = a.links.concat(b.links.filter(line => line.a !== a && line.b !== a));
        const before = cost(changed, a, b);
        swap(a,b);
        if (cost(changed, a, b) + .01 < before) improved = true;
        else swap(a,b);
      }
    }
    if (!improved) break;
  }
  for (const {id,x,y} of points) local.mergeNodeAttributes(id, {x,y});
}

// Try above the group first, then below and on either side. Keep the label
// close to its own group even when the viewport clips part of the cluster.
// 根据主题范围、文字宽度和画布占用情况返回标签框，无可用位置时返回 null。
export function topicLabelBox(bounds, textWidth, width, height, occupied) {
  const w = Math.ceil(textWidth) + 20, h = 26;
  if (w > width - 8 || h > height - 8) return null;
  const {left, right, top, bottom} = bounds;
  const center = (left + right - w) / 2, middle = (top + bottom - h) / 2;
  for (const gap of [5, 17]) {
    for (const [x,y] of [
      [center, top-h-gap], [center, bottom+gap],
      [left-w-gap, middle], [right+gap, middle],
      [center-w*.35, top-h-gap], [center+w*.35, top-h-gap],
      [center-w*.35, bottom+gap], [center+w*.35, bottom+gap],
    ]) {
      const l = Math.round(Math.max(4, Math.min(width-w-4, x)));
      const t = Math.round(Math.max(4, Math.min(height-h-4, y)));
      const box = {left:l, top:t, right:l+w, bottom:t+h};
      if (!occupied(box)) return box;
    }
  }
  return null;
}
