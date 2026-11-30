// The Similarity tab: which findings (sets, hand labels, stable clusters) point the same way in the residual stream at
// the map's layer, optionally against the findings of a second experiment. A grid of direction cosines, the
// surprising pairs, and the two findings of a pair side by side. Model and user text is set with textContent.
//
// createSimilarity(ctx) -> {shown(), layerChanged(), experimentOpened()}. ctx carries S and helpers from app.js, and
// sourcesButton(body, cls).

const $ = (s) => document.querySelector(s);
const NOTE = 'Similar directions mean the residual stream moves the same way for both findings at this layer; it ' +
  'does not mean the same components produce them.';
const NOTHING = 'Nothing to compare at this layer.';
const LAYER0 = 'Pick a layer above 0.';
const MARK = { set: 'S', label: 'L', cluster: 'C' };
const RELIABLE = 0.5; // as similarity.RELIABLE
// a token as shown: line breaks and tabs made visible, a token of spaces only too
const WS = { ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '' };
const vis = (t) => {
  const s = String(t);
  if (s && !s.trim()) return [...s].map((c) => WS[c] ?? '␣').join('') || '␣';
  return s.replace(/\r?\n/g, '↵').replace(/\t/g, '⇥');
};

export function createSimilarity(ctx) {
  const { S, api, el, css, hexRgb, layerName } = ctx;
  const enc = (eid) => encodeURIComponent(eid);
  const R = { status: 'idle', msg: '', data: null, eid: null, other: '', sel: null, geom: null };
  let seq = 0, candSeq = 0;
  let pooledBy = new Map(); // experiment id -> the ids it pools (fetched for the picker)

  $('#sim-note').textContent = NOTE;
  S.simRows = [];

  const expName = (id) => S.experiments.find((e) => e.id === id)?.name ?? id;
  const kindName = (f) => (f.kind === 'set' ? `set ${f.name}` : f.kind === 'label' ? `label ${f.name}`
    : `cluster ${f.cluster} (${f.variant}, k ${f.k})`);
  const label = (f) => (f.exp === S.eid ? kindName(f) : `${kindName(f)} [${expName(f.exp)}]`);
  const rel = (f) => (f.reliability == null ? 'not measurable (under 2 runs)' : f.reliability.toFixed(2));
  const unreliable = (f) => f.reliability == null || f.reliability < RELIABLE;
  const cos2 = (x) => x.toFixed(2);

  // ---- the picker --------------------------------------------------------------------------------------------------

  function renderPicker(candidates) {
    const sel = $('#sim-other'), keep = R.other;
    const first = el('option', null, 'Compare with: none');
    first.value = '';
    sel.replaceChildren(first);
    for (const e of candidates) {
      const o = el('option', null, e.name);
      o.value = e.id;
      sel.append(o);
    }
    if (!candidates.some((e) => e.id === keep)) R.other = '';
    sel.value = R.other;
  }

  // done experiments on the same model, not this one, not ones it pools, not ones that pool it
  async function loadCandidates(fresh = false) {
    const my = ++candSeq, eid = S.eid;
    const pool = S.detail?.spec?.pool ?? [], model = S.detail?.spec?.model;
    let list = S.experiments;
    if (fresh) { // the tab was shown: an experiment that finished since the list was loaded counts
      list = await api('api/experiments').catch(() => S.experiments);
      if (my !== candSeq || eid !== S.eid) return;
    }
    const base = list.filter((e) => e.id !== eid && e.status === 'done' && e.model === model
      && !pool.includes(e.id));
    renderPicker(base);
    const specs = await Promise.all(base.map((e) => api(`api/experiments/${enc(e.id)}`).then((d) => d.spec.pool ?? [])
      .catch(() => [])));
    if (my !== candSeq || eid !== S.eid) return;
    pooledBy = new Map(base.map((e, i) => [e.id, specs[i]]));
    const ok = base.filter((e) => !pooledBy.get(e.id).includes(eid)
      && !pooledBy.get(e.id).some((p) => pool.includes(p)));
    if (ok.length !== base.length) {
      renderPicker(ok);
      if (R.other && !ok.some((e) => e.id === R.other)) fetchNow();
    }
  }

  $('#sim-other').addEventListener('change', (e) => {
    R.other = e.target.value;
    R.sel = null;
    fetchNow();
  });

  // ---- fetching ----------------------------------------------------------------------------------------------------

  function experimentOpened() {
    const done = S.detail?.meta?.status === 'done';
    $('#tab-similarity').hidden = !done;
    ++seq;
    clearTimeout(layerTimer);
    Object.assign(R, { status: 'idle', msg: '', data: null, eid: null, other: '', sel: null, geom: null, key: null });
    S.simRows = [];
    if (done) loadCandidates();
    else renderPicker([]);
    render();
  }

  let layerTimer = null;
  function layerChanged() {
    if (S.tab !== 'similarity') return;
    clearTimeout(layerTimer); // dragging the slider: one request when it settles
    layerTimer = setTimeout(fetchNow, 200);
  }

  function shown() {
    clearTimeout(layerTimer);
    if (S.detail?.meta?.status === 'done') loadCandidates(true); // an experiment that finished since appears now
    fetchNow();
  }

  async function fetchNow() {
    const eid = S.eid, my = ++seq, layer = S.layer;
    if (!eid) return;
    if (layer < 1) {
      Object.assign(R, { status: 'layer0', data: null, msg: LAYER0, sel: null });
      render();
      return;
    }
    const { variant, k } = S.disc;
    const q = `layer=${layer}&variant=${encodeURIComponent(variant)}&k=${k}`
      + (R.other ? `&other=${encodeURIComponent(R.other)}` : '');
    if (!R.data) { Object.assign(R, { status: 'loading', msg: 'Comparing findings…' }); render(); }
    let d;
    try {
      d = await api(`api/experiments/${enc(eid)}/similarity?${q}`);
    } catch (e) {
      if (my !== seq || eid !== S.eid) return;
      Object.assign(R, { status: 'error', msg: e.message, data: null, sel: null });
      render();
      return;
    }
    if (my !== seq || eid !== S.eid) return;
    if (R.key !== `${eid}|${q}`) R.sel = null; // another layer, variant, k or experiment: the pair no longer applies
    R.key = `${eid}|${q}`;
    Object.assign(R, { status: 'ok', msg: '', data: d, eid });
    render();
  }

  // ---- drawing -----------------------------------------------------------------------------------------------------

  // -1..1 as a blend of the page's two series colors over the panel: positive blue, negative orange, 0 the panel
  function cellColor(v) {
    const a = Math.min(1, Math.abs(v)), c = hexRgb(css(v >= 0 ? '--s1' : '--s2')), p = hexRgb(css('--panel'));
    const m = (i) => Math.round(255 * (p[i] + (c[i] - p[i]) * a));
    return `rgb(${m(0)}, ${m(1)}, ${m(2)})`;
  }

  function drawGrid() {
    const canvas = $('#sim-grid'), wrap = $('#sim-wrap'), d = R.data, W = wrap.clientWidth;
    const c2 = canvas.getContext('2d');
    if (!d || d.findings.length < 2 || !W) {
      canvas.width = canvas.height = 0;
      canvas.style.height = '0px';
      R.geom = null;
      S.simGeom = null;
      return;
    }
    const n = d.findings.length, fs = d.findings;
    c2.font = `11px ${css('--font') || 'sans-serif'}`;
    const names = d.order.map((i) => `${MARK[fs[i].kind]} ${label(fs[i])}`);
    const labelW = Math.min(Math.round(W * 0.45), Math.ceil(Math.max(...names.map((s) => c2.measureText(s).width))) + 10);
    const x0 = labelW, y0 = 4, cell = Math.max(4, Math.min(28, Math.floor((W - x0 - 4) / n)));
    const H = y0 + n * cell + 4, dpr = devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    c2.setTransform(dpr, 0, 0, dpr, 0, 0);
    c2.clearRect(0, 0, W, H);
    c2.font = `11px ${css('--font') || 'sans-serif'}`;
    c2.textBaseline = 'middle';
    for (let r = 0; r < n; r++) {
      const fr = fs[d.order[r]];
      c2.globalAlpha = unreliable(fr) ? 0.35 : 1;
      c2.fillStyle = css('--muted');
      c2.textAlign = 'right';
      let s = names[r];
      while (s.length > 3 && c2.measureText(s).width > labelW - 8) s = `${s.slice(0, -2)}…`;
      c2.fillText(s, labelW - 6, y0 + r * cell + cell / 2);
      for (let q = 0; q < n; q++) {
        c2.globalAlpha = unreliable(fr) || unreliable(fs[d.order[q]]) ? 0.35 : 1;
        c2.fillStyle = cellColor(d.cos[d.order[r]][d.order[q]]);
        c2.fillRect(x0 + q * cell, y0 + r * cell, cell - 1, cell - 1);
      }
    }
    c2.globalAlpha = 1;
    if (R.sel) {
      c2.strokeStyle = css('--ink');
      c2.lineWidth = 2;
      for (const [a, b] of [[R.sel.a, R.sel.b], [R.sel.b, R.sel.a]]) {
        const r = d.order.indexOf(a), q = d.order.indexOf(b);
        c2.strokeRect(x0 + q * cell + 1, y0 + r * cell + 1, cell - 3, cell - 3);
      }
    }
    S.simDrawn = (S.simDrawn || 0) + 1; // test hook: grid draws
    R.geom = { x0, y0, cell, n };
    S.simGeom = { x0, y0, cell, n }; // test hook: the cells' box in canvas CSS pixels
  }

  function cellAt(ev) {
    const g = R.geom, d = R.data;
    if (!g || !d) return null;
    const box = $('#sim-grid').getBoundingClientRect();
    const q = Math.floor((ev.clientX - box.left - g.x0) / g.cell), r = Math.floor((ev.clientY - box.top - g.y0) / g.cell);
    if (q < 0 || r < 0 || q >= g.n || r >= g.n) return null;
    return { a: d.order[r], b: d.order[q] };
  }

  $('#sim-grid').addEventListener('mousemove', (ev) => {
    const c = cellAt(ev), d = R.data;
    $('#sim-grid').title = c ? `${label(d.findings[c.a])} ↔ ${label(d.findings[c.b])}: ${cos2(d.cos[c.a][c.b])}` : '';
  });
  $('#sim-grid').addEventListener('click', (ev) => {
    const c = cellAt(ev);
    if (c && c.a !== c.b) select(c.a, c.b);
  });
  new ResizeObserver(() => { if (S.tab === 'similarity') drawGrid(); }).observe($('#sim-wrap'));
  // colors are baked into the canvas: redraw when the theme changes
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { if (S.tab === 'similarity') drawGrid(); });
  new MutationObserver(() => { if (S.tab === 'similarity') drawGrid(); })
    .observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

  function select(a, b) {
    R.sel = { a, b };
    drawGrid();
    renderPair();
  }

  // ---- the lists and the pair ----------------------------------------------------------------------------------------

  function renderPairs() {
    const ul = $('#sim-pairs'), d = R.data;
    ul.replaceChildren();
    const head = $('#sim-pairs-head');
    head.hidden = !d || d.findings.length < 2;
    if (!d) return;
    if (!d.pairs.length && d.findings.length >= 2) {
      ul.append(el('li', 'muted small', 'No reliable, non-overlapping pairs at this layer.'));
    }
    d.pairs.forEach((p) => {
      const li = el('li');
      const b = el('button', 'link', `${label(d.findings[p.a])} ↔ ${label(d.findings[p.b])}: ${cos2(p.cos)}`);
      b.type = 'button';
      b.addEventListener('click', () => select(p.a, p.b));
      li.append(b);
      ul.append(li);
    });
  }

  function card(f) {
    const d = R.data, box = el('div', 'sim-card');
    box.append(el('h4', null, label(f)));
    const facts = [`size ${f.size.toPrecision(3)}`, `${f.n_tokens} tokens in ${f.runs} runs`,
      `reliability ${rel(f)}${unreliable(f) ? ' (unreliable)' : ''}`];
    if (f.tag) facts.push(f.tag);
    box.append(el('p', 'small muted', facts.join(' · ')));
    if (f.top_tokens?.length) {
      const row = el('div', 'sim-tokens');
      for (const [t, lift] of f.top_tokens.slice(0, 8)) {
        const c = el('span', 'chip', vis(t));
        c.title = `${Number(lift).toFixed(1)}x as frequent among the members as overall`;
        row.append(c);
      }
      box.append(row);
    }
    for (const p of (f.passages || []).slice(0, 3)) {
      const div = el('div', 'passage sim-passage'), toks = el('span', 'toks');
      p.tokens.forEach((t, i) => {
        const s = el('span', p.hit[i] ? 'hit' : null, vis(t));
        if (i === p.at) s.classList.add('at');
        toks.append(s);
      });
      div.append(toks);
      box.append(div);
    }
    if (f.exp === S.eid) {
      const body = f.kind === 'cluster'
        ? { kind: 'cluster', variant: f.variant, k: f.k, layer: d.layer, cluster: f.cluster }
        : { kind: f.kind, name: f.name };
      box.append(ctx.sourcesButton(body, 'secondary mini'));
    } else {
      box.append(el('p', 'small muted', 'open the other experiment'));
    }
    return box;
  }

  function renderPair() {
    const box = $('#sim-pair'), d = R.data;
    box.replaceChildren();
    if (!d || !R.sel) return;
    const { a, b } = R.sel;
    box.append(el('p', 'sim-cos', `${label(d.findings[a])} ↔ ${label(d.findings[b])}: ${cos2(d.cos[a][b])}`));
    if (d.overlap?.[a]?.[b] != null) {
      box.append(el('p', 'small muted', `Their tokens overlap: ${Math.round(100 * d.overlap[a][b])}% of the smaller.`));
    }
    const cards = el('div', 'sim-cards');
    cards.append(card(d.findings[a]), card(d.findings[b]));
    box.append(cards);
  }

  function render() {
    const d = R.data, status = $('#sim-status'), notes = $('#sim-notes');
    status.textContent = '';
    if (R.status === 'layer0' || R.status === 'error' || R.status === 'loading') status.textContent = R.msg;
    else if (d && d.findings.length < 2) status.textContent = NOTHING;
    $('#sim-grid-box').hidden = !d || d.findings.length < 2;
    notes.replaceChildren();
    if (d) for (const n of d.notes || []) notes.append(el('li', 'small muted', n));
    S.simRows = d ? d.order.map((i) => label(d.findings[i])) : [];
    renderPairs();
    renderPair();
    if (S.tab === 'similarity' || !d) requestAnimationFrame(drawGrid);
    $('#sim-layer').textContent = d ? `at ${layerName(d.layer)}` : '';
  }

  return { shown, layerChanged, experimentOpened };
}
