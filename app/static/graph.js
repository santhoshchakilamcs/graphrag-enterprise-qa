/* Layered SVG renderer for traversal subgraphs.
 *
 * Input is the `subgraph` shape the API returns:
 *   { nodes: [{id, label, type, layer, seed, highlight}],
 *     edges: [{source, target, relation}],
 *     hidden: [{layer, type, shown, total}] }
 * Each layer is a column (seed on the left); edges are curves between
 * columns. Every label is set with textContent, never innerHTML.
 */
(function () {
  var SVG_NS = 'http://www.w3.org/2000/svg';
  var TYPE_COLORS = {
    Customer: '#2563eb', Order: '#64748b', Product: '#059669', Supplier: '#d97706',
    Category: '#7c3aed', Employee: '#db2777', Shipper: '#0891b2',
    Document: '#0f172a', Chunk: '#0d9488', Entity: '#c2410c'
  };
  var NODE_W = 210, NODE_H = 28, ROW = 36, TOP = 34, PAD_X = 20;

  function el(name, attrs, parent) {
    var node = document.createElementNS(SVG_NS, name);
    Object.keys(attrs || {}).forEach(function (k) { node.setAttribute(k, attrs[k]); });
    if (parent) parent.appendChild(node);
    return node;
  }

  function truncate(text, max) {
    return text.length > max ? text.slice(0, max - 1) + '…' : text;
  }

  function render(container, graph, opts) {
    opts = opts || {};
    container.textContent = '';
    if (!graph || !graph.nodes || !graph.nodes.length) return;

    var layers = [];
    graph.nodes.forEach(function (n) { (layers[n.layer] = layers[n.layer] || []).push(n); });
    var hiddenBy = {};
    (graph.hidden || []).forEach(function (h) { hiddenBy[h.layer] = h; });

    var cols = layers.length;
    var width = Math.max(cols * (NODE_W + 120), 680);
    var tallest = Math.max.apply(null, layers.map(function (l) { return l.length; }));
    var bodyH = tallest * ROW;
    var height = TOP + bodyH + 34;
    var gap = cols > 1 ? (width - PAD_X * 2 - NODE_W) / (cols - 1) : 0;

    var svg = el('svg', {
      viewBox: '0 0 ' + width + ' ' + height, class: 'graph-svg', role: 'img',
      'aria-label': opts.ariaLabel || 'Knowledge graph traversal'
    });

    var pos = {};
    layers.forEach(function (layer, li) {
      var x = cols > 1 ? PAD_X + li * gap : (width - NODE_W) / 2;
      var offset = TOP + (bodyH - layer.length * ROW) / 2;
      layer.forEach(function (n, i) {
        pos[n.id] = { x: x, y: offset + i * ROW + (ROW - NODE_H) / 2, node: n };
      });
    });

    // Column headers: the relation walked to reach each layer.
    var relByLayer = {};
    graph.edges.forEach(function (e) {
      var a = pos[e.source], b = pos[e.target];
      if (!a || !b) return;
      var layer = Math.max(a.node.layer, b.node.layer);
      var arrow = a.node.layer < b.node.layer ? e.relation + ' →' : '← ' + e.relation;
      relByLayer[layer] = relByLayer[layer] || {};
      relByLayer[layer][arrow] = true;
    });
    layers.forEach(function (layer, li) {
      var x = cols > 1 ? PAD_X + li * gap : (width - NODE_W) / 2;
      var rels = Object.keys(relByLayer[li] || {});
      var label = li === 0 ? (opts.seedLabel || 'start') : (rels.length > 1 ? 'neighbors (' + rels.length + ' relations)' : rels[0] || '');
      var t = el('text', { x: x + 2, y: 18, class: 'col-label' }, svg);
      t.textContent = label;
    });

    var edgeGroup = el('g', {}, svg);
    graph.edges.forEach(function (e) {
      var a = pos[e.source], b = pos[e.target];
      if (!a || !b) return;
      var left = a.x <= b.x ? a : b, right = a.x <= b.x ? b : a;
      var x1 = left.x + NODE_W, y1 = left.y + NODE_H / 2, x2 = right.x, y2 = right.y + NODE_H / 2;
      var mid = (x1 + x2) / 2;
      var hot = a.node.highlight || b.node.highlight;
      el('path', {
        d: 'M' + x1 + ',' + y1 + ' C' + mid + ',' + y1 + ' ' + mid + ',' + y2 + ' ' + x2 + ',' + y2,
        class: 'edge' + (hot ? ' hot' : '')
      }, edgeGroup);
    });

    Object.keys(pos).forEach(function (id) {
      var p = pos[id], n = p.node;
      var cls = 'node' + (n.seed ? ' seed' : '') + (n.highlight ? ' highlight' : '');
      var g = el('g', { class: cls, transform: 'translate(' + p.x + ',' + p.y + ')', tabindex: '0', role: 'link' }, svg);
      var title = el('title', {}, g);
      title.textContent = n.type + ': ' + n.label + (opts.onNodeClick ? ' (click to explore)' : '');
      el('rect', { width: NODE_W, height: NODE_H, rx: 7 }, g);
      el('circle', { cx: 13, cy: NODE_H / 2, r: 5, fill: TYPE_COLORS[n.type] || '#94a3b8' }, g);
      var text = el('text', { x: 25, y: NODE_H / 2 + 4.5 }, g);
      text.textContent = truncate(n.label, 26);
      if (opts.onNodeClick) {
        g.addEventListener('click', function () { opts.onNodeClick(n); });
        g.addEventListener('keydown', function (ev) { if (ev.key === 'Enter') opts.onNodeClick(n); });
      }
    });

    Object.keys(hiddenBy).forEach(function (li) {
      var h = hiddenBy[li];
      var layer = layers[li];
      if (!layer || !layer.length) return;
      var last = pos[layer[layer.length - 1].id];
      var t = el('text', { x: last.x + 4, y: last.y + NODE_H + 22, class: 'more' }, svg);
      t.textContent = '+ ' + (h.total - h.shown) + ' more ' + h.type + ' nodes (' + h.total + ' total)';
    });

    var scroll = document.createElement('div');
    scroll.className = 'graph-scroll';
    scroll.appendChild(svg);
    container.appendChild(scroll);
  }

  function legend(container, types) {
    container.textContent = '';
    types.forEach(function (t) {
      var span = document.createElement('span');
      var dot = document.createElement('span');
      dot.className = 'type-dot';
      dot.style.background = TYPE_COLORS[t] || '#94a3b8';
      span.appendChild(dot);
      span.appendChild(document.createTextNode(t));
      container.appendChild(span);
    });
  }

  function typesIn(graph) {
    var seen = [];
    (graph.nodes || []).forEach(function (n) { if (seen.indexOf(n.type) === -1) seen.push(n.type); });
    return seen;
  }

  window.GraphView = { render: render, legend: legend, typesIn: typesIn, colors: TYPE_COLORS };
})();
