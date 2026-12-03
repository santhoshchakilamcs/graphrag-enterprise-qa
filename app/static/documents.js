(function () {
  var form = document.getElementById('ask-form');
  var input = document.getElementById('q');
  var btn = document.getElementById('ask-btn');
  var result = document.getElementById('result');
  var answerEl = document.getElementById('answer');
  var metaEl = document.getElementById('meta');
  var chunksEl = document.getElementById('chunks');
  var graphEl = document.getElementById('graph');
  var legendEl = document.getElementById('legend');
  var shareEl = document.getElementById('share');
  var sourceEl = document.getElementById('source-link');

  function pill(text, cls) {
    var span = document.createElement('span');
    span.className = 'pill' + (cls ? ' ' + cls : '');
    span.textContent = text;
    metaEl.appendChild(span);
  }

  // Append `text` to `parent`, wrapping case-insensitive matches of `needle` in <mark>.
  function highlightInto(parent, text, needle) {
    if (!needle) { parent.appendChild(document.createTextNode(text)); return; }
    var lower = text.toLowerCase(), n = needle.toLowerCase(), pos = 0, hit;
    while ((hit = lower.indexOf(n, pos)) !== -1) {
      parent.appendChild(document.createTextNode(text.slice(pos, hit)));
      var mark = document.createElement('mark');
      mark.textContent = text.slice(hit, hit + needle.length);
      parent.appendChild(mark);
      pos = hit + needle.length;
    }
    parent.appendChild(document.createTextNode(text.slice(pos)));
  }

  // "123 million" appears in text as "123 million"; "41 million" may appear as "41 million".
  // For numbers, highlight the leading number so "632,702" matches "632,702 km2".
  function needleFor(answer) {
    var m = answer.match(/^[\d.,]+/);
    return m ? m[0] : answer;
  }

  function wikiUrl(title) {
    return 'https://en.wikipedia.org/wiki/' + encodeURIComponent(title.replace(/ /g, '_'));
  }

  function renderChunks(data) {
    chunksEl.textContent = '';
    if (!data.evidence.length) {
      var empty = document.createElement('div');
      empty.className = 'graph-empty';
      empty.textContent = data.doc
        ? 'No passages: the question names ' + data.doc + ' but not one of the six supported facts (capital, largest city, population, language, currency, area).'
        : 'No passages: the question does not name one of the 60 countries in the corpus, so the system declines instead of guessing.';
      chunksEl.appendChild(empty);
      return;
    }
    data.evidence.forEach(function (c, i) {
      var box = document.createElement('div');
      box.className = 'chunk' + (c.cited ? ' cited' : '');
      box.id = 'chunk-' + c.chunk_id.replace(/[^A-Za-z0-9_-]/g, '_');
      var head = document.createElement('div'); head.className = 'chunk-head';
      var rank = document.createElement('span'); rank.className = 'rank'; rank.textContent = '#' + (i + 1);
      head.appendChild(rank);
      var id = document.createElement('span'); id.className = 'pill mono'; id.textContent = c.chunk_id; head.appendChild(id);
      if (c.cited) { var cp = document.createElement('span'); cp.className = 'pill good'; cp.textContent = 'cited'; head.appendChild(cp); }
      if (c.index <= 2) { var lp = document.createElement('span'); lp.className = 'pill'; lp.textContent = 'lead section'; head.appendChild(lp); }
      box.appendChild(head);
      var p = document.createElement('p');
      p.className = 'chunk-text' + (c.cited ? '' : ' clamped');
      highlightInto(p, c.text, c.cited && data.known ? needleFor(data.answer) : null);
      box.appendChild(p);
      if (!c.cited) {
        var more = document.createElement('button');
        more.type = 'button'; more.className = 'linkish'; more.textContent = 'Show full passage';
        more.addEventListener('click', function () {
          var clamped = p.classList.toggle('clamped');
          more.textContent = clamped ? 'Show full passage' : 'Show less';
        });
        box.appendChild(more);
      }
      chunksEl.appendChild(box);
    });
  }

  function show(data) {
    result.classList.add('show');
    answerEl.textContent = data.answer;
    answerEl.className = 'answer-text' + (data.known ? '' : ' unknown');

    metaEl.textContent = '';
    pill(data.known ? 'extracted from the text' : 'no supported answer', data.known ? 'good' : 'warn');
    if (data.citation) pill('cites ' + data.citation, 'mono');
    if (data.intent) pill('intent: ' + data.intent, 'mono');
    if (data.doc) pill('article: ' + data.doc);
    pill(data.latency_ms + ' ms', 'mono');

    renderChunks(data);

    sourceEl.textContent = '';
    if (data.doc) {
      var a = document.createElement('a');
      a.href = wikiUrl(data.doc); a.rel = 'noopener'; a.target = '_blank';
      a.textContent = 'Read the ' + data.doc + ' article on Wikipedia ↗';
      sourceEl.appendChild(a);
    }

    if (data.subgraph && data.subgraph.nodes.length) {
      GraphView.render(graphEl, data.subgraph, {
        seedLabel: 'article',
        ariaLabel: 'Passages and entities for: ' + data.question,
        onNodeClick: function (n) {
          if (n.type === 'Chunk') {
            var target = document.getElementById('chunk-' + n.label.replace(/[^A-Za-z0-9_-]/g, '_'));
            if (target) target.scrollIntoView({ behavior: 'smooth', block: 'center' });
          } else if (n.type === 'Document') {
            window.open(wikiUrl(n.label), '_blank', 'noopener');
          }
        }
      });
      GraphView.legend(legendEl, GraphView.typesIn(data.subgraph));
    } else {
      graphEl.textContent = '';
      legendEl.textContent = '';
      var empty = document.createElement('div');
      empty.className = 'graph-empty';
      empty.textContent = 'Nothing to draw: no passages were retrieved for this question.';
      graphEl.appendChild(empty);
    }
  }

  async function ask(question) {
    btn.disabled = true;
    btn.textContent = 'Asking…';
    try {
      var res = await fetch('/api/documents/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: question })
      });
      if (!res.ok) throw new Error('HTTP ' + res.status);
      show(await res.json());
      var url = '/documents?q=' + encodeURIComponent(question);
      history.replaceState(null, '', url);
      shareEl.href = url;
    } catch (e) {
      result.classList.add('show');
      answerEl.textContent = 'Something went wrong. Please try again.';
      answerEl.className = 'answer-text unknown';
      metaEl.textContent = ''; chunksEl.textContent = ''; graphEl.textContent = '';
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
