(function () {
  var form = document.querySelector('.search-form');
  if (!form || !window.fetch || !window.ReadableStream) return;
  var out = document.getElementById('resultado');
  var spinner = document.getElementById('spinner');
  var busy = false;

  function esc(t) {
    return t.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }
  function safeUrl(u) {
    return /^https?:\/\//i.test(String(u || '')) ? esc(String(u)) : '#';
  }
  function fmt(text, cites) {
    var map = {};
    (cites || []).forEach(function (c) { map[c.index] = c; });
    var h = esc(text).replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    h = h.replace(/\[(\d+)\]/g, function (m, n) {
      var c = map[+n];
      if (!c) return m;
      if (c.kind === 'tax_rate') {
        return '<a class="cite" href="' + safeUrl(c.official_url) + '" target="_blank" rel="noopener noreferrer" title="' + esc(c.citation_path) + '">[' + n + ']</a>';
      }
      return '<button type="button" class="cite" data-cite="' + n + '" hx-get="/dispositivo/' + c.id +
        '" hx-target="#drawer-body" hx-swap="innerHTML" onclick="document.getElementById(\'drawer\').showModal()" title="' +
        esc(c.citation_path) + '">[' + n + ']</button>';
    });
    var out = [], para = [], list = [], tbl = [];
    function flushP() { if (para.length) { out.push('<p>' + para.join('<br>') + '</p>'); para = []; } }
    function flushT() {
      if (!tbl.length) return;
      var rows = tbl.filter(function (r) { return !/^\|?\s*:?-{2,}/.test(r); }).map(function (r) {
        return r.replace(/^\|/, '').replace(/\|$/, '').split('|').map(function (c) { return c.trim(); });
      });
      var html = '<div class="table-wrap"><table class="answer-table">';
      rows.forEach(function (cells, i) {
        var tag = i === 0 ? 'th' : 'td';
        html += (i === 0 ? '<thead>' : (i === 1 ? '<tbody>' : '')) + '<tr>' +
          cells.map(function (c) { return '<' + tag + '>' + c + '</' + tag + '>'; }).join('') + '</tr>' +
          (i === 0 ? '</thead>' : '');
      });
      out.push(html + (rows.length > 1 ? '</tbody>' : '') + '</table></div>');
      tbl = [];
    }
    function flushL() { if (list.length) { out.push('<ul>' + list.map(function (x) { return '<li>' + x + '</li>'; }).join('') + '</ul>'); list = []; } }
    h.split('\n').forEach(function (line) {
      var t = line.trim();
      var m = t.match(/^(?:[-•*]\s+)(.*)$/);
      if (t.charAt(0) === '|') { flushP(); flushL(); tbl.push(t); return; }
      flushT();
      var hm = t.match(/^#{1,4}\s+(.*)$/);
      if (hm) { flushP(); flushL(); out.push('<h3>' + hm[1] + '</h3>'); return; }
      if (!t) { flushP(); flushL(); }
      else if (m) { flushP(); list.push(m[1]); }
      else { flushL(); para.push(t); }
    });
    flushP(); flushL(); flushT();
    return out.join('');
  }
  function citesHtml(cites) {
    var li = cites.map(function (c) {
      var inner = '<span class="cite-index">[' + c.index + ']</span><span><strong>' + esc(c.citation_path) +
        '</strong><small>' + esc(c.excerpt) + '</small></span>';
      if (c.kind === 'tax_rate') {
        return '<li><a class="cite-row" href="' + safeUrl(c.official_url) + '" target="_blank" rel="noopener noreferrer">' + inner + '</a></li>';
      }
      return '<li><button type="button" class="cite-row" hx-get="/dispositivo/' + c.id +
        '" hx-target="#drawer-body" hx-swap="innerHTML" onclick="document.getElementById(\'drawer\').showModal()">' + inner + '</button></li>';
    }).join('');
    return '<section class="citations"><h2>Fontes recuperadas</h2><ol>' + li + '</ol></section>';
  }

  form.addEventListener('submit', function (ev) {
    ev.preventDefault();
    ev.stopImmediatePropagation();
    if (busy) return;
    var question = form.querySelector('[name=question]').value.trim();
    var checked = form.querySelector('[name=source]:checked');
    if (question.length < 3) return;
    busy = true;
    if (spinner) { spinner.textContent = 'Consultando o corpus…'; spinner.style.display = 'inline'; }
    out.innerHTML = '<article class="answer-panel"><div class="answer-body" id="live"></div>' +
      '<div id="live-cites"></div><p class="mode-note" id="live-note"></p></article>';
    var live = document.getElementById('live');
    var liveCites = document.getElementById('live-cites');
    var note = document.getElementById('live-note');
    var text = '', cites = [], meta = null;

    function handle(event, data) {
      if (event === 'citations') {
        cites = data.citations || []; meta = data;
        if (spinner) spinner.textContent = 'Gerando resposta…';
      } else if (event === 'token') {
        text += data.text;
        if (spinner) spinner.style.display = 'none';
        live.innerHTML = fmt(text, cites);
      } else if (event === 'done') {
        if (data.refused) {
          out.innerHTML = '<article class="answer-panel"><p class="refusal">' + esc(data.answer) + '</p></article>';
          return;
        }
        live.innerHTML = fmt(text, cites);
        liveCites.innerHTML = citesHtml(cites);
        if (meta) note.textContent = 'Modo de busca: ' + (meta.mode === 'hybrid' ? 'híbrido (FTS + vetorial)' : 'somente FTS') +
          ' · confiança ' + Math.round(meta.confidence * 100) + '%';
        if (window.htmx) window.htmx.process(out);
      } else if (event === 'error') {
        live.innerHTML += '<p class="refusal">' + esc(data.message) + '</p>';
      }
    }

    fetch('/api/query/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: question, source: checked ? checked.value : 'all' })
    }).then(function (resp) {
      if (!resp.ok) {
        return resp.json().catch(function () { return {}; }).then(function (j) {
          var e = new Error(typeof j.detail === 'string' ? j.detail : 'Não foi possível consultar agora (HTTP ' + resp.status + ').');
          e.friendly = true;
          throw e;
        });
      }
      var reader = resp.body.getReader();
      var dec = new TextDecoder();
      var buf = '';
      function pump() {
        return reader.read().then(function (r) {
          if (r.done) return;
          buf += dec.decode(r.value, { stream: true });
          var chunks = buf.split('\n\n');
          buf = chunks.pop();
          chunks.forEach(function (chunk) {
            var ev = 'message', d = '';
            chunk.split('\n').forEach(function (l) {
              if (l.indexOf('event:') === 0) ev = l.slice(6).trim();
              else if (l.indexOf('data:') === 0) d += l.slice(5).trim();
            });
            if (d) handle(ev, JSON.parse(d));
          });
          return pump();
        });
      }
      return pump();
    }).catch(function (e) {
      var msg = String(e.message || e);
      live.innerHTML = '<p class="refusal" role="alert">' + (e.friendly ? '' : 'Erro ao consultar: ') + esc(msg) + '</p>';
    }).finally(function () {
      busy = false;
      if (spinner) spinner.style.display = 'none';
    });
  }, true);
})();
