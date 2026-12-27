// Included only in the Wiki library, under the page's CSP nonce.
const updateChain = (() => {
  const el = id => document.getElementById('chain' + id);
  const panel = el(''), picker = el('-root'), depth = el('-depth'), tabs = el('-tabs');
  const result = el('-result'), evidence = el('-evidence'), status = el('-count');
  if (!panel) return () => {};
  const catalog = new Map(initialCards.map(card => [card.dataset.pageId, card.querySelector('.page-title')]));
  const name = id => catalog.get(id)?.textContent || id;
  const scope = new URL(homeLink.href).searchParams;
  const params = new URLSearchParams(location.search);
  let root = params.get('root') || '', mode = params.get('panel') || 'map';
  if (!Array.from(tabs.children).some(b => b.dataset.mode === mode)) mode = 'map';
  if (['1','2','3','4'].includes(params.get('depth'))) depth.value = params.get('depth');
  let data, nodes, currentTopic, request, lastKey, lastQuery;
  const element = (tag, text, cls) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (cls) node.className = cls;
    return node;
  };
  function action(text, click, cls) {
    const b = element('button', text, cls);
    b.type = 'button';
    b.onclick = click;
    return b;
  }
  function pageLink(id) {
    const link = element('a', name(id));
    link.href = catalog.get(id)?.href || '/wiki/pages/' + encodeURIComponent(id) + '?' + scope;
    return link;
  }
  function sync() {
    const url = new URL(location.href);
    if (root) url.searchParams.set('root', root);
    else url.searchParams.delete('root');
    url.searchParams.set('depth', depth.value);
    url.searchParams.set('panel', mode);
    history.replaceState(null, '', url);
  }
  function explore(id) {
    root = id;
    search.value = '';
    sync();
    updateLibrary();
  }
  picker.onchange = () => explore(picker.value);
  depth.onchange = () => { sync(); load(); };
  for (const button of tabs.children) button.onclick = () => {
    mode = button.dataset.mode;
    sync();
    if (data) render();
  };
  function choices(query, refresh = false) {
    if (!refresh && query === lastQuery) return;
    lastQuery = query;
    picker.replaceChildren();
    if (!data) {
      picker.disabled = true;
      return;
    }
    if (!query && data.root && !data.cores.includes(data.root)) {
      const current = new Option(name(data.root), data.root);
      current.disabled = true;
      picker.add(current);
    }
    for (const id of data.cores) {
      const link = catalog.get(id);
      if (!query || (link?.closest('li')?.textContent || name(id)).toLocaleLowerCase().includes(query)) {
        picker.add(new Option(name(id), id));
      }
    }
    picker.disabled = !picker.length || !data.cores.length;
    if (!picker.length) picker.add(new Option('没有匹配的词条', ''));
    else if (query) picker.add(new Option('选择搜索结果 · ' + picker.length, '', true, true), 0);
    else picker.value = data.root || '';
  }
  function incident(id) {
    return data.edges.filter(e => e.start === id || e.end === id);
  }
  function inspect(id, edges = incident(id)) {
    evidence.replaceChildren();
    const head = element('div', undefined, 'chain-heading');
    if (id) {
      head.append(pageLink(id));
      if (id !== data.root) head.append(action('以此为核心', () => explore(id)));
    } else head.append(element('strong', '路径证据'));
    evidence.append(head);
    if (id && mode === 'map') {
      const summary = catalog.get(id)?.closest('li').querySelector('.wiki-intro')?.textContent;
      if (summary) evidence.append(element('p', summary, 'directory-intro'));
      evidence.append(element('h3', '关系证据 · ' + edges.length));
    }
    if (!edges.length) evidence.append(element('p', '暂无可追溯的产业关系。'));
    for (const edge of edges) {
      const row = element('div', undefined, 'chain-fact');
      row.append(pageLink(edge.source), ' · ' + edge.label + (edge.symmetric ? ' ↔ ' : ' → '), pageLink(edge.target),
        element('p', edge.reason));
      for (const [doc, chunk] of edge.refs) {
        const link = element('a', doc + ' · 原文 ' + chunk + ' ↗');
        link.href = '/wiki/documents/' + encodeURIComponent(doc) + '/chunks/' + encodeURIComponent(chunk) + '?' + scope;
        link.target = '_blank';
        link.rel = 'noopener';
        row.append(link, ' ');
      }
      evidence.append(row);
    }
  }
  function reveal(id, edges) {
    inspect(id, edges);
    evidence.scrollIntoView({block:'nearest'});
  }
  const nodeButton = id => action(name(id), () => reveal(id), 'chain-link');
  let observer;
  function directory() {
    // Assign each edge once, nearest the root first. Shared and cyclic nodes
    // remain clickable leaves after their first expansion.
    const adjacent = new Map(data.nodes.map(n => [n.id, []]));
    for (const edge of data.edges) {
      adjacent.get(edge.source).push(edge);
      adjacent.get(edge.target).push(edge);
    }
    const tree = {id:data.root, children:[]};
    const queue = [tree], visited = new Set([tree.id]), used = new Set();
    for (const branch of queue) {
      for (const edge of adjacent.get(branch.id)) {
        if (used.has(edge)) continue;
        used.add(edge);
        const id = edge.source === branch.id ? edge.target : edge.source;
        const child = {id, edge, children:[]};
        branch.children.push(child);
        if (!visited.has(id)) {
          visited.add(id);
          queue.push(child);
        }
      }
    }

    const section = element('section', undefined, 'chain-directory');
    const header = element('div', undefined, 'directory-tools');
    const stages = ['上游 · 供应与投入', '核心 · 企业与产品', '下游 · 客户与应用', '其他关联'];
    const groups = stages.map(() => []);
    function place(child, via = '') {
      const {edge, id} = child;
      const input = edge.start === id;
      let stage = 3, role = edge.group;
      if (edge.flow) {
        stage = input ? 0 : 2;
        if (edge.kind === 'supplies_to') role = input ? '供应商' : '供货客户';
        if (edge.kind === 'purchases') role = input ? '采购品' : '采购方';
        if (edge.kind === 'integrated_into') role = input ? '集成组件' : '集成系统';
        if (edge.kind === 'depends_on') role = input ? '依赖项' : '依赖方';
      } else if (['enables','depends_on','applied_in','uses_technology'].includes(edge.kind)) {
        const upstream = edge.kind === 'uses_technology' ? !input : input;
        stage = upstream ? 0 : 2;
        if (edge.kind === 'uses_technology') role = upstream ? '所用技术' : '技术使用方';
        if (edge.kind === 'applied_in' && upstream) role = '应用技术';
        if (edge.kind === 'enables' && !upstream) role = '支撑对象';
        if (edge.kind === 'depends_on' && !upstream) role = '依赖方';
      } else if (['生产','研发','参与企业','参与机构','代表产品','技术方向'].includes(role)) {
        stage = 1;
        if (edge.kind === 'part_of' && !input) role = '所属领域';
        if (role === '生产') role = input ? '生产商' : '生产产品';
        if (role === '研发') role = input ? '研发方' : '研发成果';
      }
      groups[stage].push({...child, role, via});
    }
    for (const child of tree.children) {
      // Keep the actual counterparty visible when showing a sector member's trades.
      if (['参与企业','代表产品'].includes(child.edge.group)) {
        child.children = child.children.filter(next => {
          if (!next.edge.trade) return true;
          place(next, child.id);
          return false;
        });
      }
      place(child);
    }
    const toggle = action('全部收起', () => {
      const expand = !section.querySelector('details[open]');
      for (const item of section.querySelectorAll('details')) item.open = expand;
      if (expand) for (const opener of section.querySelectorAll('[aria-expanded=false]')) opener.click();
      updateToggle();
    });
    function updateToggle() {
      toggle.textContent = section.querySelector('details[open]') ? '全部收起' : '全部展开';
    }
    header.append(element('h3', '产业链目录'), toggle);
    section.append(header);
    function entry(branch, nested = false) {
      const {id, edge, children} = branch;
      const row = element('div', undefined, 'directory-row');
      const item = action(name(id), () => {
        section.querySelector('[aria-current]')?.removeAttribute('aria-current');
        item.setAttribute('aria-current', 'true');
        inspect(id, edge ? [edge] : incident(id));
        evidence.scrollTop = 0;
        if (window.matchMedia?.('(max-width: 850px)').matches) evidence.scrollIntoView({block:'start'});
      }, 'directory-item');
      if (!edge) item.setAttribute('aria-current', 'true');
      if (edge) item.title = edge.reason;
      if (children.length && edge) {
        const opener = action('', () => {
          const open = opener.getAttribute('aria-expanded') === 'true';
          opener.setAttribute('aria-expanded', String(!open));
          list.hidden = open;
        }, 'directory-toggle');
        opener.setAttribute('aria-label', name(id) + '的关联词条');
        opener.setAttribute('aria-expanded', 'true');
        row.append(opener);
      }
      if (nested) {
        const direction = edge.symmetric ? '↔' : edge.target === id ? '→' : '←';
        row.append(element('small', direction + ' ' + edge.label));
      }
      if (branch.role) row.append(element('small', branch.role, edge.trade ? 'directory-trade' : ''));
      row.append(item, element('small', nodes.get(id).subtype));
      const list = element('ul');
      if (!edge) return row;
      const li = element('li');
      li.append(row);
      if (branch.via) li.append(element('small', name(edge.source) + ' ' + edge.label + ' ' + name(edge.target), 'directory-via'));
      if (children.length) {
        for (const child of children) list.append(entry(child, true));
        li.append(list);
      }
      return li;
    }
    section.append(entry(tree));
    section.append(element('p', '仅供货和采购计入供需。技术支撑、组件和应用只说明产业位置。', 'chain-note'));
    for (const [index, rows] of groups.entries()) {
      if (!rows.length && index === 3) continue;
      const group = stages[index];
      rows.sort((a,b) => Number(b.edge.trade) - Number(a.edge.trade) || a.role.localeCompare(b.role, 'zh'));
      const branch = element('details', undefined, 'chain-group');
      branch.open = true;
      const title = element('summary', group);
      title.append(element('small', rows.length));
      const list = element('ul');
      for (const row of rows) list.append(entry(row));
      branch.append(title, list);
      if (!rows.length) branch.append(element('small', [
        '暂无上游供应或投入证据', '暂无其他核心企业或产品', '暂无下游客户或应用证据'
      ][index], 'directory-via'));
      branch.ontoggle = updateToggle;
      section.append(branch);
    }
    result.append(section);
  }
  function panorama() {
    if (data.nodes.filter(n => n.level !== null).length === 1) {
      result.append(element('p', '当前词条缺少上下游证据，无法绘制全景图。下方目录列出已知关联。', 'chain-note'));
      directory();
      return;
    }
    const layers = new Map();
    for (const n of data.nodes) {
      if (n.level === null) continue;
      if (!layers.has(n.level)) layers.set(n.level, []);
      layers.get(n.level).push(n.id);
    }
    const scroller = element('div', undefined, 'chain-scroll');
    const board = element('div', undefined, 'chain-board');
    const boxes = new Map();
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    svg.setAttribute('aria-hidden', 'true');
    board.append(svg);
    const levels = [...layers.keys()].sort((a,b) => (a === 'cycle' ? 99 : a) - (b === 'cycle' ? 99 : b));
    for (const level of levels) {
      const col = element('div', undefined, 'chain-col');
      const title = level === 'cycle' ? '双向可达' : !level ? '核心环节' :
        (level < 0 ? '上游' : '下游') + ' · ' + Math.abs(level) + ' 跳';
      col.append(element('h3', title));
      for (const id of layers.get(level)) {
        const box = element('div', undefined, 'chain-box');
        if (id === data.root) box.classList.add('chain-core');
        box.append(element('small', nodes.get(id).subtype), nodeButton(id));
        col.append(box);
        boxes.set(id, box);
      }
      board.append(col);
    }
    scroller.append(board);
    result.append(scroller, element('p', '箭头表示投入或组成方向。产品依赖、组件和集成关系不能证明实际供货。', 'chain-note'));
    directory();
    function draw() {
      svg.replaceChildren();
      const bounds = board.getBoundingClientRect();
      for (const edge of data.edges.filter(e => e.flow)) {
        if (!boxes.has(edge.start) || !boxes.has(edge.end)) continue;
        const a = boxes.get(edge.start).getBoundingClientRect(), b = boxes.get(edge.end).getBoundingClientRect();
        if (a.left === b.left) continue;
        const sign = a.left < b.left ? 1 : -1;
        const x = (sign > 0 ? a.right : a.left) - bounds.left, y = a.top + a.height/2 - bounds.top;
        const u = (sign > 0 ? b.left : b.right) - bounds.left, v = b.top + b.height/2 - bounds.top;
        const path = document.createElementNS(ns, 'path');
        const mid = (x+u)/2;
        path.setAttribute('d', 'M'+x+' '+y+' C'+mid+' '+y+' '+mid+' '+v+' '+u+' '+v+
          ' m'+(-6*sign)+' -4 l'+(6*sign)+' 4 l'+(-6*sign)+' 4');
        svg.append(path);
      }
    }
    observer = new ResizeObserver(draw);
    observer.observe(board);
    const core = boxes.get(data.root);
    scroller.scrollLeft = core.parentElement.offsetLeft + core.offsetWidth/2 - scroller.clientWidth/2;
  }
  function matrix(tech) {
    const ids = new Set(data.nodes.filter(n => n.subtype === (tech ? '技术' : '公司')).map(n => n.id));
    if (tech) for (const edge of data.edges) {
      if (edge.kind === 'uses_technology' && nodes.get(edge.target).subtype !== '公司') ids.add(edge.target);
      if (['技术支撑','组件'].includes(edge.group)) ids.add(edge.source);
    }
    const table = element('table');
    const header = table.insertRow();
    const fields = tech ? ['技术或组件','使用方 / 产品','应用场景','其他关联'] : ['企业','参与 / 支撑','生产 / 开发','供货客户','采购 / 技术','其他关联'];
    for (const field of fields) header.append(element('th', field));
    for (const id of ids) {
      const row = table.insertRow();
      row.insertCell().append(nodeButton(id));
      const cells = fields.slice(1).map(() => row.insertCell());
      for (const edge of incident(id)) {
        const from = edge.source === id;
        const index = tech ? ((!from && edge.kind === 'uses_technology') || (from && ['技术支撑','组件'].includes(edge.group)) ? 0 : from && edge.kind === 'applied_in' ? 1 : 2)
          : !from ? 4 : ['参与企业','产业支撑'].includes(edge.group) ? 0 :
            ['manufactures','developed'].includes(edge.kind) ? 1 :
            edge.kind === 'supplies_to' ? 2 : ['purchases','uses_technology'].includes(edge.kind) ? 3 : 4;
        cells[index].append(action((from ? '' : '← ') + edge.label + ' · ' + name(from ? edge.target : edge.source),
          () => reveal(id, [edge]), 'chain-link'));
      }
      for (const cell of cells) if (!cell.children.length) cell.textContent = '—';
    }
    const scroll = element('div', undefined, 'chain-scroll');
    scroll.append(table);
    result.append(ids.size ? scroll : element('p', '当前范围暂无已识别的' + fields[0] + '，可增加探索深度或切换核心词条。'));
  }
  // 读取当前视图和筛选条件，将已加载的产业链数据绘制到面板。
  function render() {
    observer?.disconnect();
    result.replaceChildren();
    evidence.replaceChildren();
    for (const button of tabs.children) button.setAttribute('aria-pressed', String(mode === button.dataset.mode));
    tabs.querySelector('[data-mode="clues"]').textContent = '待确认线索 · ' + data.clues.length;
    if (!data.root) {
      status.textContent = '暂无产业链';
      result.append(element('p', '当前范围内暂无上下游证据。可切换主题，或在全部 Wiki 中查看词条。'));
      return;
    }
    status.textContent = name(data.root) + ' · ' + data.nodes.length + ' 个词条 · ' + data.edges.length + ' 条关系 · ' + data.edges.filter(e => e.trade).length + ' 条供需';
    if (mode === 'map') panorama();
    else if (mode === 'clues') {
      result.append(element('p', data.clues.length ? '这些词条在事实或摘要中互相提及，尚未确认为产业关系，不参与供需计算。' : '未发现与核心词条直接相关的待确认提及。', 'chain-note'));
      if (data.clues.length) inspect(data.root, data.clues);
      return;
    } else if (mode === 'paths') {
      if (!data.trade_paths.length) {
        result.append(element('p', '当前范围没有明确的供货或采购记录。归属、技术支撑和应用关系可在全景图查看。'));
        return;
      }
      for (const path of data.trade_paths) {
        const edges = path.slice(1).flatMap((id,i) => data.edges.filter(e => e.trade && e.start === path[i] && e.end === id));
        const button = action('', () => reveal(null, edges), 'chain-path');
        path.forEach((id,i) => {
          if (i) {
            const edge = edges.find(e => e.start === path[i-1] && e.end === id);
            const label = edge.kind === 'purchases' ? '采购方' : edge.label;
            button.append(element('small', ' — ' + label + ' → '));
          }
          button.append(name(id));
        });
        result.append(button);
      }
      inspect(null, data.edges.filter(e => e.trade));
      return;
    } else matrix(mode === 'tech');
    if (mode === 'map') inspect(data.root);
  }
  // 根据当前根节点、主题和深度请求产业链数据，刷新结果区域。
  async function load() {
    const url = new URL('/wiki/industry/data', location.href);
    url.search = scope.toString();
    if (root) url.searchParams.set('root', root);
    if (currentTopic) url.searchParams.set('topic', currentTopic);
    url.searchParams.set('depth', depth.value);
    if (lastKey === url.href) return;
    lastKey = url.href;
    request?.abort();
    request = new AbortController();
    const signal = request.signal;
    data = null;
    picker.disabled = true;
    observer?.disconnect();
    result.replaceChildren();
    evidence.replaceChildren();
    el('-suggestions').replaceChildren();
    status.textContent = '正在读取产业关系…';
    try {
      const response = await fetch(url, {signal});
      if (!response.ok) throw Error();
      const next = await response.json();
      if (signal.aborted) return;
      data = next;
      nodes = new Map(data.nodes.map(n => [n.id,n]));
      choices(lastQuery, true);
      for (const id of data.recommended) {
        if (id !== data.root) el('-suggestions').append(action(name(id), () => explore(id)));
      }
      if (el('-suggestions').children.length) {
        el('-suggestions').prepend('推荐核心 ');
        el('-suggestions').append(element('span', '优先展示上下游两侧都有证据、直接连接环节更多的词条。', 'chain-note'));
      }
      render();
    } catch (error) {
      if (signal.aborted) return;
      lastKey = null;
      status.textContent = '无法读取产业链';
      result.replaceChildren(action('重新加载推荐词条', () => explore('')));
    }
  }
  return (active, query, topic) => {
    panel.hidden = !active;
    document.body.classList.toggle('chain-active', active);
    search.placeholder = active ? '搜索有上下游关系的词条…' : '搜索 Wiki…';
    if (!active) {
      if (currentTopic !== undefined) { root = ''; lastKey = lastQuery = null; request?.abort(); }
      return;
    }
    if (currentTopic !== undefined && currentTopic !== topic) { root = ''; sync(); }
    currentTopic = topic;
    choices(query);
    load();
  };
})();
