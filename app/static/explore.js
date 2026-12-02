(function () {
  var searchEl = document.getElementById('search');
  var resultsEl = document.getElementById('search-results');
  var root = document.getElementById('entity');
  var typeEl = document.getElementById('e-type');
  var nameEl = document.getElementById('e-name');
  var attrsEl = document.getElementById('e-attrs');
  var graphEl = document.getElementById('graph');
  var legendEl = document.getElementById('legend');
  var relEl = document.getElementById('relations');

  var ATTR_LABELS = { unit_price: 'Unit price', discontinued: 'Discontinued', freight: 'Freight', year: 'Year', country: 'Country', city: 'City', title: 'Title' };
  var REL_TEXT = {
    'PLACED:out': 'placed', 'PLACED:in': 'placed by',
    'CONTAINS:out': 'contains', 'CONTAINS:in': 'appears in',
    'SUPPLIED_BY:out': 'supplied by', 'SUPPLIED_BY:in': 'supplies',
    'MANAGED_BY:out': 'handled by', 'MANAGED_BY:in': 'handled',
    'IN_CATEGORY:out': 'in category', 'IN_CATEGORY:in': 'contains products',
    'SHIPPED_BY:out': 'shipped by', 'SHIPPED_BY:in': 'shipped'
  };

  function fmt(key, value) {
    if (key === 'unit_price' || key === 'freight') return '$' + Number(value).toFixed(2);
    if (typeof value === 'boolean') return value ? 'Yes' : 'No';
    return String(value);
  }

  function dot(type) {
    var d = document.createElement('span');
    d.className = 'type-dot';
    d.style.background = GraphView.colors[type] || '#94a3b8';
    return d;
  }

  async function load(id, push) {
    try {
      var res = await fetch('/api/entity/' + encodeURIComponent(id));
      if (!res.ok) throw new Error(res.status === 404 ? 'No entity with id ' + id : 'HTTP ' + res.status);
      var data = await res.json();
      render(data);
      var url = '/explore?id=' + encodeURIComponent(data.id);
      if (push) history.pushState({ id: data.id }, '', url); else history.replaceState({ id: data.id }, '', url);
      document.title = data.label + ' · Explore · GraphRAG Enterprise QA';
    } catch (e) {
      typeEl.textContent = '';
      nameEl.textContent = e.message;
      nameEl.className = 'error';
      attrsEl.textContent = ''; graphEl.textContent = ''; relEl.textContent = ''; legendEl.textContent = '';
    }
  }

  function render(data) {
    nameEl.className = '';
    typeEl.textContent = '';
    typeEl.appendChild(dot(data.type));
    typeEl.appendChild(document.createTextNode(data.type));
    nameEl.textContent = data.label;

    attrsEl.textContent = '';
    Object.keys(data.attributes).forEach(function (k) {
      var box = document.createElement('div'); box.className = 'attr';
      var kk = document.createElement('div'); kk.className = 'k'; kk.textContent = ATTR_LABELS[k] || k;
      var vv = document.createElement('div'); vv.className = 'v'; vv.textContent = fmt(k, data.attributes[k]);
      box.appendChild(kk); box.appendChild(vv); attrsEl.appendChild(box);
    });
    data.neighborhood.relations.forEach(function (r) {
      var box = document.createElement('div'); box.className = 'attr';
      var kk = document.createElement('div'); kk.className = 'k'; kk.textContent = (REL_TEXT[r.relation + ':' + r.direction] || r.relation) + ' (' + r.type + ')';
      var vv = document.createElement('div'); vv.className = 'v'; vv.textContent = r.total.toLocaleString();
      box.appendChild(kk); box.appendChild(vv); attrsEl.appendChild(box);
    });

    GraphView.render(graphEl, data.neighborhood, {
      seedLabel: data.type,
      ariaLabel: 'Neighborhood of ' + data.label,
      onNodeClick: function (n) { if (!n.seed) load(n.id, true); }
    });
    GraphView.legend(legendEl, GraphView.typesIn(data.neighborhood));

    relEl.textContent = '';
    data.neighborhood.relations.forEach(function (r) {
      var block = document.createElement('div'); block.className = 'rel';
      var h = document.createElement('h4');
      h.appendChild(document.createTextNode((REL_TEXT[r.relation + ':' + r.direction] || r.relation)));
      var p = document.createElement('span'); p.className = 'pill mono'; p.textContent = r.relation; h.appendChild(p);
      var c = document.createElement('span'); c.className = 'pill'; c.textContent = r.total.toLocaleString() + ' ' + r.type + (r.total === 1 ? '' : 's'); h.appendChild(c);
      block.appendChild(h);
      var links = document.createElement('div'); links.className = 'links';
      r.items.forEach(function (item) {
        var a = document.createElement('a');
        a.href = '/explore?id=' + encodeURIComponent(item.id);
        a.textContent = item.label;
        a.addEventListener('click', function (e) { e.preventDefault(); load(item.id, true); window.scrollTo({ top: 0, behavior: 'smooth' }); });
        links.appendChild(a);
      });
      block.appendChild(links);
      if (r.total > r.items.length) {
        var more = document.createElement('div'); more.className = 'more-note';
        more.textContent = 'Showing ' + r.items.length + ' of ' + r.total.toLocaleString() + '.';
        block.appendChild(more);
      }
      relEl.appendChild(block);
    });
  }

  // --- search ---
  var timer = null, hits = [], active = -1;
  function closeResults() { resultsEl.classList.remove('show'); active = -1; }
  function paint() {
    resultsEl.textContent = '';
    if (!hits.length) {
      var none = document.createElement('div'); none.className = 'none'; none.textContent = 'No matches.';
      resultsEl.appendChild(none);
    }
    hits.forEach(function (hit, i) {
      var b = document.createElement('button');
      b.type = 'button';
      b.setAttribute('role', 'option');
      if (i === active) b.className = 'active';
      var name = document.createElement('span'); name.appendChild(dot(hit.type)); name.appendChild(document.createTextNode(hit.label));
      var t = document.createElement('span'); t.className = 't'; t.textContent = hit.type;
      b.appendChild(name); b.appendChild(t);
      b.addEventListener('mousedown', function (e) { e.preventDefault(); pick(hit); });
      resultsEl.appendChild(b);
    });
    resultsEl.classList.add('show');
  }
  function pick(hit) { searchEl.value = ''; closeResults(); load(hit.id, true); }

  searchEl.addEventListener('input', function () {
    clearTimeout(timer);
    var q = searchEl.value.trim();
    if (!q) { closeResults(); return; }
    timer = setTimeout(async function () {
      try {
        var res = await fetch('/api/search?q=' + encodeURIComponent(q));
        hits = res.ok ? await res.json() : [];
      } catch (e) { hits = []; }
      active = hits.length ? 0 : -1;
      paint();
    }, 120);
  });
  searchEl.addEventListener('keydown', function (e) {
    if (!resultsEl.classList.contains('show')) return;
    if (e.key === 'ArrowDown') { e.preventDefault(); active = Math.min(active + 1, hits.length - 1); paint(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); active = Math.max(active - 1, 0); paint(); }
    else if (e.key === 'Enter') { e.preventDefault(); if (hits[active]) pick(hits[active]); }
    else if (e.key === 'Escape') { closeResults(); }
  });
  searchEl.addEventListener('blur', function () { setTimeout(closeResults, 100); });

  window.addEventListener('popstate', function (e) { if (e.state && e.state.id) load(e.state.id, false); });

  load(root.getAttribute('data-initial'), false);
})();
