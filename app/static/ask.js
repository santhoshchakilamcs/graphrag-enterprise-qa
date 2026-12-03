(function () {
  var form = document.getElementById('ask-form');
  var input = document.getElementById('q');
  var btn = document.getElementById('ask-btn');
  var result = document.getElementById('result');
  var answerEl = document.getElementById('answer');
  var metaEl = document.getElementById('meta');
  var evidenceEl = document.getElementById('evidence');
  var graphEl = document.getElementById('graph');
  var legendEl = document.getElementById('legend');
  var noteEl = document.getElementById('graph-note');
  var shareEl = document.getElementById('share');

  function pill(text, cls) {
    var span = document.createElement('span');
    span.className = 'pill' + (cls ? ' ' + cls : '');
    span.textContent = text;
    metaEl.appendChild(span);
  }

  function li(parent, text) {
    var item = document.createElement('li');
    item.textContent = text;
    parent.appendChild(item);
  }

  function show(data) {
    result.classList.add('show');
    answerEl.textContent = data.answer;
    answerEl.className = 'answer-text' + (data.known ? '' : ' unknown') + (data.answer.length > 60 ? ' long' : '');

    metaEl.textContent = '';
    pill(data.known ? 'answered from the graph' : 'outside covered intents', data.known ? 'good' : 'warn');
    if (data.intent) pill('intent: ' + data.intent, 'mono');
    Object.keys(data.entities || {}).forEach(function (type) {
      data.entities[type].forEach(function (name) { pill(type + ': ' + name); });
    });
    (data.years || []).forEach(function (y) { pill('year: ' + y); });
    (data.countries || []).forEach(function (c) { pill('country: ' + c); });
    pill(data.latency_ms + ' ms', 'mono');

    evidenceEl.textContent = '';
    if (data.evidence && data.evidence.length) {
      data.evidence.forEach(function (line) { li(evidenceEl, line); });
    } else {
      li(evidenceEl, 'No evidence: the parser could not map this question to a supported intent, so the system declines instead of guessing. Try rephrasing it like one of the examples.');
    }

    noteEl.textContent = '';
    if (data.subgraph && data.subgraph.nodes.length) {
      GraphView.render(graphEl, data.subgraph, {
        seedLabel: 'start: ' + data.subgraph.nodes[0].type,
        ariaLabel: 'Graph traversal for: ' + data.question,
        onNodeClick: function (n) { window.location.href = '/explore?id=' + encodeURIComponent(n.id); }
      });
      GraphView.legend(legendEl, GraphView.typesIn(data.subgraph));
      noteEl.textContent = 'Dark node: where the walk starts. Blue outline: the answer. Click any node to explore it.';
    } else {
      graphEl.textContent = '';
      legendEl.textContent = '';
      var empty = document.createElement('div');
      empty.className = 'graph-empty';
      empty.textContent = data.known
        ? 'This answer aggregates over every node of one type (a whole-graph scan), so there is no single neighborhood to draw. The evidence above shows the computation.'
        : 'Nothing to draw: no traversal ran for this question.';
      graphEl.appendChild(empty);
    }
  }

  async function ask(question) {
    btn.disabled = true;
    btn.textContent = 'Asking…';
    try {
      var res = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question })
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      show(await res.json());
      var url = '/ask?q=' + encodeURIComponent(question);
      history.replaceState(null, '', url);
      shareEl.href = url;
    } catch (e) {
      result.classList.add('show');
      answerEl.textContent = 'Something went wrong. Please try again.';
      answerEl.className = 'answer-text unknown';
      metaEl.textContent = '';
      evidenceEl.textContent = '';
      graphEl.textContent = '';
    } finally {
      btn.disabled = false;
      btn.textContent = 'Ask';
    }
  }

  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var q = input.value.trim();
    if (q) ask(q);
  });

  document.querySelectorAll('.chip[data-q]').forEach(function (chip) {
    chip.addEventListener('click', function () {
      input.value = chip.getAttribute('data-q');
      ask(input.value);
      result.scrollIntoView({ behavior: 'smooth', block: 'start' });
    });
  });

  shareEl.addEventListener('click', function (e) {
    e.preventDefault();
    var link = window.location.origin + shareEl.getAttribute('href');
    if (navigator.clipboard) {
      navigator.clipboard.writeText(link).then(function () {
        shareEl.textContent = 'Copied';
        setTimeout(function () { shareEl.textContent = 'Copy link'; }, 1500);
      });
    }
  });

  if (input.value.trim()) ask(input.value.trim());
})();
