// The Anomalies tab: spans of generated tokens whose internal processing is unusual, ranked by B (deviation given the
// token) or C (depth-profile oddity), with the text signals as columns. A row opens a depth curve of B's z per layer
// with the break layer marked, and the last token's lens top-1 per layer. Model and user text is set with textContent.
//
// createAnomalies(ctx) -> {shown(), layerChanged(), experimentOpened(), jobStatus(status)}. ctx carries S and helpers from app.js:
// api, el, svg, layerName, selectRun, saveLabels, pollJob, sourcesButton(body, cls), show(name), setLayer(k).

const $ = (s) => document.querySelector(s);
const NOTE = 'How to read this: B: how far a token\'s state is from other uses of the same token, in robust z-scores ' +
  '(median absolute deviation). C: how unusual its path through the layers is. A count marked b borrowed statistics ' +
  'from similar tokens; "· C" gives the count behind C, of the token that produced the span\'s token. A ranking ' +
  'always has a top: trust a span more when it recurs in other samples and the agreement figure is high.';
const CAUTION = 'The ranking depends heavily on which runs are used; treat individual spans with caution.';
const WHY = {
  missing: 'Not computed yet. B scores every generated token against other uses of the same token; it needs no model.',
  stale: 'Out of date: the experiment changed since these scores were computed.',
};
const COLORS = ['--c1', '--c2', '--c3', '--c4', '--c5', '--c6', '--c7', '--c8'];
const WS = { ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '' };
const vis = (t) => {
  const s = String(t);
  if (s && !s.trim()) return [...s].map((c) => WS[c] ?? '␣').join('') || '␣';
  return s.replace(/\r?\n/g, '↵').replace(/\t/g, '⇥');
};
const num = (x) => (x == null || !Number.isFinite(x) ? '–' : Math.abs(x) >= 100 ? x.toFixed(0) : x.toFixed(1));

export function createAnomalies(ctx) {
  const { S, api, el, svg, layerName } = ctx;
  const enc = (eid) => encodeURIComponent(eid);
  const R = { data: null, sel: null, detail: null, saved: null, running: null, cError: '', bError: '', msg: '' };
  let seq = 0, detSeq = 0;

  const opts = () => `percentile=${encodeURIComponent($('#an-percentile').value)}`;

  function experimentOpened() {
    const done = S.detail?.meta?.status === 'done';
    $('#tab-anomalies').hidden = !done;
    ++seq; ++detSeq;
    const keepRun = R.running && R.running.eid === S.eid ? R.running : null;
    Object.assign(R, { data: null, sel: null, detail: null, saved: null, running: keepRun, cError: '', bError: '', msg: '' });
    render();
  }

  function layerChanged() {} // the break layer comes from the span, not the slider

  function shown() {
    if (S.detail?.meta?.status === 'done') load();
  }

  async function load() {
    const eid = S.eid, my = ++seq;
    if (!eid) return;
    let d;
    try {
      d = await api(`api/experiments/${enc(eid)}/anomalies?${opts()}&sort=${$('#an-sort').value}&limit=100`);
    } catch (e) {
      if (my !== seq || eid !== S.eid) return;
      R.data = null;
      R.msg = e.message;
      render();
      return;
    }
    if (my !== seq || eid !== S.eid) return;
    R.msg = '';
    R.data = d;
    // keep the selection only if the span is still listed
    if (R.sel && !d.spans?.some((s) => same(s, R.sel))) { R.sel = null; R.detail = null; }
    render();
  }

  const same = (a, b) => a.run === b.run && a.start === b.start && a.end === b.end;

  $('#an-percentile').addEventListener('change', () => { load(); if (R.sel) loadDetail(R.sel); });
  $('#an-sort').addEventListener('change', load);

  // ---- computing ---------------------------------------------------------------------------------------------------

  async function compute(what) {
    const eid = S.eid;
    R.msg = '';
    if (what === 'c') R.cError = '';
    else R.bError = '';
    try {
      await api(`api/experiments/${enc(eid)}/anomalies`, { method: 'POST', body: { what } });
    } catch (e) {
      if (eid === S.eid) { R.msg = e.message; render(); }
      return;
    }
    R.running = { eid, what, seen: false, since: Date.now() };
    render();
    ctx.pollJob();
  }

  let seenEid = null;
  async function jobStatus(s) {
    const run = R.running;
    if (s.stage === 'anomaly') {
      seenEid = s.eid;
      if (run && run.eid === s.eid) run.seen = true;
      return;
    }
    const ended = seenEid;
    seenEid = null;
    if (run && !run.seen && Date.now() - run.since < 1500) return; // status read before the job started
    if (!run) {
      if (ended != null && ended === S.eid && S.tab === 'anomalies') await load();
      return;
    }
    R.running = null;
    if (run.eid !== S.eid) return;
    if (run.what === 'c' && s?.error) R.cError = s.error;
    if (run.what === 'b' && s?.error) R.bError = s.error;
    await load();
    render();
  }

  // ---- the detail ----------------------------------------------------------------------------------------------------

  async function select(sp) {
    R.sel = sp;
    R.detail = null;
    R.saved = null;
    render();
    await loadDetail(sp);
  }

  async function loadDetail(sp) {
    const eid = S.eid, my = ++detSeq;
    let d;
    try {
      d = await api(`api/experiments/${enc(eid)}/anomalies/span?run=${sp.run}&start=${sp.start}&end=${sp.end}&${opts()}`);
    } catch (e) {
      if (my !== detSeq || eid !== S.eid) return;
      R.detail = { error: e.message };
      render();
      return;
    }
    if (my !== detSeq || eid !== S.eid) return;
    R.detail = d;
    render();
  }

  async function saveLabel(sp) {
    const name = `anomaly r${sp.run} p${sp.start}–${sp.end}`;
    if (S.labels.some((l) => l.name === name)) {
      R.saved = name;
      renderDetail();
      return;
    }
    const note = $('#an-save-note');
    const ok = await ctx.saveLabels([...S.labels, { name, color: '#d1495b', spans: [[sp.run, sp.start, sp.end]] }], note);
    if (ok && R.sel && same(R.sel, sp)) { R.saved = name; renderDetail(); }
  }

  function drawCurve(d) {
    const W = 600, H = 150, pad = 4;
    const toks = d.tokens.filter((t) => t.z.some((v) => v != null));
    const all = toks.flatMap((t) => t.z).filter((v) => v != null);
    const P = d.tokens[0]?.z.length ?? 0;
    const box = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: 'an-curve', role: 'img', preserveAspectRatio: 'none',
      'aria-label': 'B z-score per layer for each token of the span' });
    if (!all.length || P < 2) return box;
    const lo = Math.min(0, ...all), hi = Math.max(1, ...all);
    const x = (k) => pad + (k / (P - 1)) * (W - 2 * pad);
    const y = (v) => H - pad - ((v - lo) / (hi - lo)) * (H - 2 * pad);
    box.append(svg('line', { x1: pad, x2: W - pad, y1: y(0), y2: y(0), class: 'an-zero' }));
    toks.forEach((t, i) => {
      let run = [];
      const flush = () => {
        if (run.length) box.append(svg('polyline', { points: run.join(' '), class: 'an-line',
          style: `stroke: var(${COLORS[i % COLORS.length]})` }));
        run = [];
      };
      t.z.forEach((v, k) => { if (v == null) flush(); else run.push(`${x(k).toFixed(1)},${y(v).toFixed(1)}`); });
      flush();
    });
    if (d.break != null) {
      box.append(svg('line', { x1: x(d.break), x2: x(d.break), y1: 0, y2: H, class: 'an-break' }));
    }
    return box;
  }

  function renderDetail() {
    const box = $('#an-detail'), sp = R.sel, d = R.detail;
    box.replaceChildren();
    S.anSel = sp; // test hooks: the span shown and its break layer
    S.anBreak = d && !d.error ? d.break : null;
    if (!sp) return;
    box.append(el('h4', null, `Run ${sp.run}, positions ${sp.start}–${sp.end}: ${vis(sp.text)}`));
    if (!d) { box.append(el('p', 'small muted', 'Loading…')); return; }
    if (d.error) { box.append(el('p', 'small', d.error)); return; }
    const P = d.tokens[0]?.z.length ?? 0;
    box.append(el('p', 'small muted', 'B z-score per layer, one line per token'
      + (d.break != null ? `; dashed line: break at ${layerName(d.break)}` : '; no break layer')));
    box.append(drawCurve(d));
    if (P) box.append(el('div', 'an-axis small muted', `${layerName(0)} … ${layerName(P - 1)}`));
    const leg = el('div', 'an-legend small');
    d.tokens.forEach((t, i) => {
      const c = el('span', 'an-key');
      const sw = el('span', 'an-sw');
      sw.style.background = `var(${COLORS[i % COLORS.length]})`;
      c.append(sw, vis(t.text));
      leg.append(c);
    });
    box.append(leg);
    const last = d.tokens[d.tokens.length - 1];
    if (last?.top1) {
      box.append(el('p', 'small muted', `Lens top-1 per layer for the last token${last.settle != null
        ? ` (settles at ${layerName(last.settle)})` : ''}`));
      const strip = el('div', 'an-strip');
      last.top1.forEach((t, k) => {
        const c = el('span', 'an-cell');
        c.append(el('span', 'an-l', String(k)), el('span', 'an-t', vis(t)));
        c.title = `${layerName(k)}: ${vis(t)}`;
        strip.append(c);
      });
      box.append(strip);
    }
    const act = el('div', 'an-act');
    const open = el('button', 'secondary mini', 'Open run');
    open.id = 'an-open';
    open.type = 'button';
    open.addEventListener('click', () => {
      const r = S.runById.get(sp.run);
      ctx.setLayer(d.break ?? S.layer); // first: the text is then loaded at that layer, with the span highlighted
      ctx.selectRun(sp.run, r ? r.first_row + sp.start : null);
    });
    const save = el('button', 'secondary mini', 'Save as label');
    save.id = 'an-save';
    save.type = 'button';
    save.addEventListener('click', () => saveLabel(sp));
    act.append(open, save);
    const note = el('span', 'small');
    note.id = 'an-save-note';
    act.append(note);
    if (R.saved) {
      act.append(el('span', 'small muted', `saved as "${R.saved}"`),
        ctx.sourcesButton({ kind: 'label', name: R.saved, layer: d.break ?? Math.max(1, S.layer) }, 'secondary mini'));
    }
    box.append(act);
  }

  // ---- the table -----------------------------------------------------------------------------------------------------

  const COLS = ['#', 'run', 'span', 'by', 'B', 'break', 'C', 'surpr', 'loop', 'leak', 'count', 'recurs'];

  function renderHead(d) {
    const head = $('#an-head');
    head.replaceChildren();
    if (!d || d.b_status !== 'ok') return;
    const h = d.header;
    const parts = [];
    if (h.agreement_unknown) parts.push('agreement could not be computed');
    else parts.push(`top-100 overlap ${h.overlap == null ? '–' : h.overlap.toFixed(2)}`
      + (h.spearman == null ? '' : ` (rank correlation ${h.spearman.toFixed(2)})`));
    parts.push(`lens: ${h.lens ?? '–'}`);
    if (h.n_spans != null) parts.push(`${h.n_spans} spans`);
    head.append(el('span', null, parts.join(' · ')));
    if (h.caution) head.append(el('p', 'an-caution', CAUTION));
  }

  // B's count of the shown tokens' type; when C drove the span, also C's count of the deciding tokens' type.
  function countCell(s) {
    let out = `${s.count}${s.borrowed ? 'b' : ''}`;
    if (s.by.includes('C') && s.c_count != null) out += ` · C ${s.c_count}${s.c_borrowed ? 'b' : ''}`;
    return out;
  }

  function renderTable(d) {
    const t = $('#an-table');
    t.replaceChildren();
    const show = Boolean(d && d.b_status === 'ok' && !d.reason && d.spans.length);
    t.hidden = !show;
    if (!show) return;
    const cOk = d.c_status === 'ok';
    const tr = el('tr');
    for (const c of COLS) tr.append(el('th', null, c === 'C' && !cOk ? 'C (not computed)' : c));
    const thead = el('thead');
    thead.append(tr);
    t.append(thead);
    const body = el('tbody');
    d.spans.forEach((s, i) => {
      const row = el('tr', R.sel && same(s, R.sel) ? 'sel' : null);
      row.tabIndex = 0;
      const sp = el('td', 'an-span', `"${vis(s.text)}"`);
      sp.title = s.text;
      const cells = [String(i + 1), String(s.run), sp, s.by, num(s.b), s.break == null ? '–' : `L${s.break}`,
        s.c == null ? '–' : `${num(s.c)}${s.c_why ? ` ${s.c_why}` : ''}`, num(s.surprisal),
        s.loop ? s.loop.toFixed(2) : '–', s.leak ? '✓' : '', countCell(s), s.recurs ?? '–'];
      cells.forEach((c, k) => {
        const td = c instanceof Node ? c : el('td', k >= 4 && k !== 5 && k !== 9 && k !== 11 ? 'num' : null, c);
        row.append(td);
      });
      row.addEventListener('click', () => select(s));
      row.addEventListener('keydown', (e) => { if (e.key === 'Enter') select(s); });
      body.append(row);
    });
    t.append(body);
  }

  function render() {
    const d = R.data, status = $('#an-status'), actions = $('#an-actions');
    $('#an-note').textContent = d?.b_status === 'ok' ? NOTE : '';
    status.textContent = '';
    actions.replaceChildren();
    const btn = (id, text, what, running) => {
      const b = el('button', 'secondary', text);
      b.id = id;
      b.type = 'button';
      b.disabled = Boolean(running);
      b.addEventListener('click', () => compute(what));
      return b;
    };
    if (d && d.b_status !== 'ok') {
      status.textContent = WHY[d.b_status] ?? d.b_status;
      actions.append(btn('an-compute-b', R.running?.what === 'b' ? 'Computing…' : 'Compute', 'b', R.running));
      if (R.bError) actions.append(el('span', 'small an-error', `Failed: ${R.bError}`));
    } else if (d) {
      if (d.reason) status.textContent = d.reason;
      else if (!d.spans.length) status.textContent = 'No spans at this threshold.';
      if (d.c_status !== 'ok') {
        actions.append(btn('an-compute-c', R.running?.what === 'c' ? 'Computing…' : 'Compute depth profiles', 'c', R.running));
        if (R.cError) actions.append(el('span', 'small an-error', `Failed: ${R.cError}`));
      }
    }
    if (R.msg) status.textContent = status.textContent ? `${status.textContent} ${R.msg}` : R.msg;
    renderHead(d);
    renderTable(d);
    renderDetail();
    S.anRows = d?.spans?.length ?? 0; // test hook
  }

  return { shown, layerChanged, experimentOpened, jobStatus };
}
