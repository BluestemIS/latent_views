// The tabs over the center area: Map, Divergence (2 sets), Discovery and Sources (its pane is sources.js), and the
// clusters behind "color by: cluster".
// Model and user text is set with textContent only.
//
// createTabs(ctx) -> {show(name), experimentOpened(), layerChanged(), labelsChanged(), jobStatus(status),
//   clusterColors()}. ctx carries the page's state S and helpers from app.js (see the call there).

const $ = (s) => document.querySelector(s);
const KS = [8, 16, 32];
const N_COLORS = 8; // --c1..--c8: the first 8 stable clusters of a layer; the rest share --c-more (brown)
// the same slots as fixed hex (light theme), for label colors, which must not depend on the theme
const LABEL_HEX = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#8c564b'];
const PASSAGES_SHOWN = 3;
const TAGS = {
  'word class': 'single tokens scattered over most prompts: a kind of word (articles, pronouns, punctuation)',
  topic: 'stretches of text from a few prompts of one kind: what those prompts were about',
  mode: 'stretches of text that recur across different kinds of prompt: a way of writing',
  mixed: 'none of the above',
};
// a tag as a CSS class suffix ("word class" -> "word-class")
const tagClass = (t) => String(t).replace(/\s+/g, '-');

// a token as shown in a chip or a passage: line breaks and tabs made visible, and a token of spaces only too (it
// would show as an empty chip)
const WS = { ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '' };
const vis = (t) => {
  const s = String(t);
  if (s && !s.trim()) return [...s].map((c) => WS[c] ?? '␣').join('') || '␣';
  return s.replace(/\r?\n/g, '↵').replace(/\t/g, '⇥');
};
const pct = (x) => `${Math.round(100 * x)}%`;

export function createTabs(ctx) {
  const { S, api, el, svg, css, hexRgb, layerName, setName, setColor, promptText, sampleNo } = ctx;
  const enc = () => encodeURIComponent(S.eid);
  // fetched once, kept as {p (promise), v (value once it arrives)}
  const docs = new Map(); // `${eid}:${variant}:${k}` -> the discovery document (no members)
  const members = new Map(); // `${eid}:${variant}:${k}:${layer}` -> {cluster id: [token rows]}
  const D = { status: 'idle', error: '', sel: null, showAll: new Set(), running: false, runEid: null };
  let divergence = null, divEid = null, divCell = null, divSeq = 0, tokSeq = 0;

  // ---- tabs ----------------------------------------------------------------------------------------------------

  const NAMES = ['map', 'divergence', 'discovery', 'sources', 'similarity', 'anomalies', 'models'];
  for (const n of NAMES) $(`#tab-${n}`).addEventListener('click', () => show(n));
  $('#tabs').addEventListener('keydown', (e) => { // arrow keys move between the visible tabs
    if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
    const shown = NAMES.filter((n) => !$(`#tab-${n}`).hidden);
    const i = shown.indexOf(S.tab) + (e.key === 'ArrowRight' ? 1 : -1);
    const next = shown[(i + shown.length) % shown.length];
    show(next);
    $(`#tab-${next}`).focus();
  });

  function show(name) {
    if ($(`#tab-${name}`).hidden) name = 'map';
    S.tab = name;
    for (const n of NAMES) {
      const b = $(`#tab-${n}`);
      b.setAttribute('aria-selected', String(n === name));
      b.tabIndex = n === name ? 0 : -1;
      $(`#pane-${n}`).hidden = n !== name;
    }
    $('#tip').hidden = true;
    if (name === 'map') ctx.showMap();
    if (name === 'divergence') loadDivergence();
    if (name === 'discovery') loadDiscovery();
    if (name === 'sources') ctx.sourcesShown();
    if (name === 'similarity') ctx.similarityShown();
    if (name === 'anomalies') ctx.anomaliesShown();
    if (name === 'models') ctx.modelsShown();
  }

  const done = () => S.detail?.meta?.status === 'done';
  const twoSets = () => (S.detail?.sets || []).length === 2;

  function experimentOpened() {
    $('#tab-divergence').hidden = !twoSets();
    divergence = null;
    divEid = null;
    divCell = null;
    D.sel = null;
    D.showAll.clear();
    $('#div-tokens').replaceChildren();
    drawHeatmap(); // the last experiment's heatmap must not stay on screen (or answer hovers)
    show(S.tab);
  }

  function layerChanged() {
    if (S.colorBy === 'cluster') ctx.draw();
    if (S.tab === 'discovery') renderDiscovery();
  }

  function labelsChanged() {
    if (S.tab === 'discovery') renderDiscovery();
  }

  // ---- divergence ----------------------------------------------------------------------------------------------

  async function loadDivergence() {
    const note = $('#div-note');
    if (!done()) {
      note.textContent = 'This experiment is not done, so it has no divergence.';
      drawHeatmap();
      return;
    }
    if (divEid === S.eid && divergence) { note.textContent = ''; drawHeatmap(); return; }
    const seq = ++divSeq, eid = S.eid;
    note.textContent = 'Computing the divergence…';
    drawHeatmap();
    try {
      const d = await api(`api/experiments/${enc()}/divergence`);
      if (seq !== divSeq || eid !== S.eid) return;
      divergence = d.values;
      divEid = eid;
      note.textContent = '';
    } catch (e) {
      if (seq !== divSeq || eid !== S.eid) return;
      divergence = null;
      note.textContent = e.message;
    }
    S.divergence = divergence;
    drawHeatmap();
  }

  // sequential ramp (one hue, light -> dark on light paper; it recedes toward the dark surface in dark mode)
  const RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
  const dark = () => matchMedia('(prefers-color-scheme: dark)').matches
    && document.documentElement.dataset.theme !== 'light' || document.documentElement.dataset.theme === 'dark';
  const ramp = () => (dark() ? [...RAMP].reverse() : RAMP);
  function rampColor(t) {
    const r = ramp(), x = Math.max(0, Math.min(1, t)) * (r.length - 1), i = Math.min(r.length - 2, Math.floor(x));
    const a = hexRgb(r[i]), b = hexRgb(r[i + 1]), f = x - i;
    return `rgb(${a.map((v, j) => Math.round(255 * (v + (b[j] - v) * f))).join(',')})`;
  }

  function divMax() {
    let m = 0;
    for (const row of divergence || []) for (const v of row) if (v != null && v > m) m = v;
    return m;
  }

  function drawHeatmap() {
    const canvas = $('#div-canvas'), wrap = $('#div-wrap'), legend = $('#div-legend');
    const vals = divEid === S.eid ? divergence : null;
    const W = wrap.clientWidth;
    const ctx2 = canvas.getContext('2d');
    if (!vals || !vals.length || !W) {
      canvas.width = canvas.height = 0;
      canvas.style.height = '0px';
      legend.hidden = !vals;
      S.divGeom = null;
      return;
    }
    const P = vals.length, n = vals[0].length;
    const x0 = 46, y0 = 6, right = 8, bottom = 30;
    const ch = Math.max(6, Math.min(22, Math.floor(420 / P)));
    const cw = Math.max(0.5, (W - x0 - right) / Math.max(1, n));
    const H = y0 + P * ch + bottom, dpr = devicePixelRatio || 1;
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
    canvas.style.width = `${W}px`;
    canvas.style.height = `${H}px`;
    ctx2.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx2.clearRect(0, 0, W, H);
    const max = divMax() || 1;
    for (let k = 0; k < P; k++) {
      const y = y0 + (P - 1 - k) * ch; // the last layer at the top
      for (let p = 0; p < n; p++) {
        const v = vals[k][p];
        if (v == null) continue; // no value: left empty, never drawn as zero
        ctx2.fillStyle = rampColor(v / max);
        ctx2.fillRect(x0 + p * cw, y, Math.ceil(cw), ch);
      }
    }
    if (divCell && divCell.layer < P && divCell.pos < n) {
      ctx2.strokeStyle = css('--ink');
      ctx2.lineWidth = 2;
      ctx2.strokeRect(x0 + divCell.pos * cw + 1, y0 + (P - 1 - divCell.layer) * ch + 1, Math.max(2, cw - 2), ch - 2);
    }
    // axes: layer names on the left, generated positions below
    ctx2.fillStyle = css('--muted');
    ctx2.font = `11px ${css('--font') || 'sans-serif'}`;
    ctx2.textBaseline = 'middle';
    ctx2.textAlign = 'right';
    const lstep = Math.max(1, Math.ceil(14 / ch));
    for (let k = 0; k < P; k++) {
      if (k % lstep && k !== P - 1) continue;
      ctx2.fillText(`L${k}`, x0 - 6, y0 + (P - 1 - k + 0.5) * ch);
    }
    ctx2.textAlign = 'center';
    ctx2.textBaseline = 'top';
    const pstep = Math.max(1, Math.ceil(36 / cw));
    for (let p = 0; p < n; p += pstep) ctx2.fillText(String(p), x0 + (p + 0.5) * cw, y0 + P * ch + 4);
    ctx2.fillText('generated position', x0 + (n * cw) / 2, y0 + P * ch + 16);
    S.divGeom = { x0, y0, cw, ch, P, n };
    legend.hidden = false;
    $('#div-scale').style.background = `linear-gradient(to right, ${ramp().join(', ')})`;
    $('#div-max').textContent = max.toFixed(2);
  }

  function cellAt(e) {
    const g = S.divGeom;
    if (!g) return null;
    const r = $('#div-canvas').getBoundingClientRect();
    const x = e.clientX - r.left - g.x0, y = e.clientY - r.top - g.y0;
    const pos = Math.floor(x / g.cw), row = Math.floor(y / g.ch);
    if (x < 0 || y < 0 || pos >= g.n || row >= g.P) return null;
    return { layer: g.P - 1 - row, pos };
  }

  function tip(text, e) {
    const t = $('#tip');
    t.textContent = text;
    t.hidden = false;
    const w = t.offsetWidth, h = t.offsetHeight;
    t.style.left = `${Math.max(4, Math.min(e.clientX + 12, innerWidth - w - 4))}px`;
    t.style.top = `${Math.max(4, Math.min(e.clientY + 12, innerHeight - h - 4))}px`;
  }

  const canvas = $('#div-canvas');
  canvas.addEventListener('pointermove', (e) => {
    const c = cellAt(e);
    if (!c || !divergence || divEid !== S.eid) { $('#tip').hidden = true; return; }
    const v = divergence[c.layer][c.pos];
    tip(`${layerName(c.layer)} · pos ${c.pos} · ${v == null ? 'no value: fewer than 2 runs of a set reach this ' +
      'position' : `divergence ${v.toFixed(2)}`}`, e);
  });
  canvas.addEventListener('pointerleave', () => { $('#tip').hidden = true; });
  canvas.addEventListener('click', (e) => {
    const c = cellAt(e);
    if (!c || !divergence || divEid !== S.eid) return;
    divCell = c;
    drawHeatmap();
    ctx.setLayer(c.layer); // the map follows; the tab stays here
    listTokensAt(c);
  });
  new ResizeObserver(() => { if (S.tab === 'divergence') drawHeatmap(); }).observe($('#div-wrap'));

  function tokensHead(c) {
    const head = el('div', 'div-at');
    const open = el('button', 'secondary mini', `Open map at ${layerName(c.layer)}`);
    open.type = 'button';
    open.id = 'div-open-map';
    open.addEventListener('click', () => { ctx.setLayer(c.layer); show('map'); });
    head.append(el('b', null, `Tokens at pos ${c.pos}, ${layerName(c.layer)}`), open);
    return head;
  }

  // the token at generated position c.pos of every run, grouped by set
  async function listTokensAt(c) {
    const box = $('#div-tokens'), seq = ++tokSeq, eid = S.eid;
    const runs = S.detail.runs;
    box.replaceChildren(tokensHead(c), el('p', 'muted small', 'Loading the runs…'));
    let at, error = null;
    try {
      at = await api(`api/experiments/${encodeURIComponent(eid)}/tokens-at?pos=${c.pos}`);
    } catch (err) { error = err.message; }
    if (seq !== tokSeq || eid !== S.eid) return;
    const byRun = new Map((at?.runs ?? []).map((x) => [x.run, x]));
    box.replaceChildren(tokensHead(c));
    const sets = [...new Set(runs.map((r) => r.set))].sort((a, b) => a - b);
    for (const si of sets) {
      const h = el('h4');
      const sw = el('i', 'sw');
      sw.style.background = setColor(si);
      h.append(sw, el('span', null, setName(si)));
      const ul = el('ul', 'plain');
      runs.forEach((r) => {
        if (r.set !== si) return;
        const li = el('li');
        li.append(el('span', 'muted small', `${promptText(r)} · sample ${sampleNo(r)} `));
        const d = byRun.get(r.run);
        if (!d) li.append(el('span', 'note small', error ?? 'not loaded'));
        else if (d.ended == null) {
          const t = el('button', 'chip', vis(d.text));
          t.type = 'button';
          t.title = 'Read this run in the text pane';
          t.addEventListener('click', () => ctx.selectRun(r.run, d.row));
          li.append(t);
        } else li.append(el('span', 'muted small', `(ended after ${d.ended} tokens)`));
        ul.appendChild(li);
      });
      box.append(h, ul);
    }
  }

  // ---- discovery: the document, members, colors -------------------------------------------------------------------

  const docKey = () => `${S.eid}:${S.disc.variant}:${S.disc.k}`;
  const have = (variant = S.disc.variant, k = S.disc.k) =>
    Boolean(S.detail?.discovery?.some((d) => d.variant === variant && d.k === k));
  const stableAt = (doc, layer) => (doc?.layers?.[layer] || []).filter((c) => c.stable);

  function cached(cache, key, url, keep) {
    let e = cache.get(key);
    if (!e) {
      e = { p: api(url), v: null };
      e.p.then((v) => { e.v = v; }, () => cache.delete(key));
      cache.set(key, e);
      while (cache.size > keep) cache.delete(cache.keys().next().value);
    }
    return e;
  }
  const docEntry = () => cached(docs, docKey(),
    `api/experiments/${enc()}/discovery?variant=${S.disc.variant}&k=${S.disc.k}`, 4);
  const membersEntry = (layer) => cached(members, `${docKey()}:${layer}`,
    `api/experiments/${enc()}/discovery/members?variant=${S.disc.variant}&k=${S.disc.k}&layer=${layer}`, 8);
  const shownDoc = () => docs.get(docKey())?.v ?? null;

  // a stable cluster's color at its layer: by its order among that layer's stable clusters (ids are by size)
  const clusterSlot = (doc, layer, id) => stableAt(doc, layer).findIndex((c) => c.id === id);
  function clusterHex(doc, layer, id) {
    const i = clusterSlot(doc, layer, id);
    return i < 0 ? null : css(i < N_COLORS ? `--c${i + 1}` : '--c-more');
  }

  // what "color by: cluster" shows beyond the legend: how many stable clusters share the 9th color
  function clusterNote() {
    const n = colorCache?.shared ?? 0;
    return n ? ` The ${n} stable clusters after the 8th share brown.` : '';
  }

  // view row -> rgb for "color by: cluster" at the map's layer, or null until the document and members are here
  // (they are fetched, and the map redrawn, when they arrive). Run mode: a run takes the cluster holding at least
  // half of its generated tokens.
  let colorCache = null, colorWait = null; // colorWait: the key a redraw is already pending for
  function clusterColors() {
    if (!have() || !done()) return null;
    const layer = S.layer, key = `${docKey()}:${layer}:${S.mode}`;
    if (colorCache?.key === key) return colorCache.map;
    const ed = docEntry(), em = membersEntry(layer), doc = ed.v, mem = em.v;
    if (!doc || !mem) {
      if (colorWait !== key) {
        colorWait = key;
        Promise.all([ed.p, em.p]).then(() => {
          if (colorWait === key) colorWait = null;
          if (S.colorBy === 'cluster' && `${docKey()}:${S.layer}:${S.mode}` === key) ctx.draw();
        }, (e) => { if (colorWait === key) colorWait = null; $('#color-note').textContent = e.message; });
      }
      return null;
    }
    const grey = hexRgb(css('--muted')), map = new Map();
    const stable = new Map(stableAt(doc, layer).map((c) => [String(c.id), hexRgb(clusterHex(doc, layer, c.id))]));
    if (S.mode === 'token') {
      for (const [id, rows] of Object.entries(mem)) for (const r of rows) map.set(r, stable.get(id) ?? grey);
    } else {
      const count = new Map(); // run -> Map(cluster id -> member tokens)
      for (const [id, rows] of Object.entries(mem)) {
        for (const r of rows) {
          const run = ctx.runOfTokenRow(r);
          if (run == null) continue;
          if (!count.has(run)) count.set(run, new Map());
          const m = count.get(run);
          m.set(id, (m.get(id) ?? 0) + 1);
        }
      }
      for (const [run, m] of count) {
        const [id, n] = [...m].sort((a, b) => b[1] - a[1])[0];
        map.set(run, n >= 0.5 * S.runById.get(run).n_generated ? (stable.get(id) ?? grey) : grey);
      }
    }
    colorCache = { key, map, shared: Math.max(0, stable.size - N_COLORS) };
    ctx.renderControls(); // the note names the shared color
    return map;
  }

  // ---- discovery tab -----------------------------------------------------------------------------------------------

  for (const b of document.querySelectorAll('#disc-variant button')) {
    b.addEventListener('click', () => setDisc({ variant: b.dataset.variant }));
  }
  for (const b of document.querySelectorAll('#disc-k button')) {
    b.addEventListener('click', () => setDisc({ k: Number(b.dataset.k) }));
  }
  $('#disc-run').addEventListener('click', runDiscovery);

  function setDisc(change) {
    Object.assign(S.disc, change);
    D.sel = null;
    D.showAll.clear();
    colorCache = null;
    ctx.renderControls();
    if (S.colorBy === 'cluster' || !have()) ctx.draw();
    loadDiscovery();
  }

  async function loadDiscovery() {
    for (const b of document.querySelectorAll('#disc-variant button')) {
      b.setAttribute('aria-pressed', String(b.dataset.variant === S.disc.variant));
    }
    for (const b of document.querySelectorAll('#disc-k button')) {
      b.setAttribute('aria-pressed', String(Number(b.dataset.k) === S.disc.k));
      b.title = have(S.disc.variant, Number(b.dataset.k)) ? '' : 'not run yet';
      b.classList.toggle('missing', !have(S.disc.variant, Number(b.dataset.k)));
    }
    if (!done()) {
      D.status = 'error';
      D.error = 'This experiment is not done, so it has no discovery.';
    } else if (D.running && D.runEid === S.eid) {
      D.status = 'running';
    } else if (!have()) {
      D.status = 'missing';
    } else {
      const key = docKey();
      D.status = 'loading';
      renderDiscovery();
      try {
        await docEntry().p;
        if (key !== docKey()) return;
        D.status = 'ok';
      } catch (e) {
        if (key !== docKey()) return;
        D.status = 'error';
        D.error = e.message;
      }
    }
    renderDiscovery();
  }

  async function runDiscovery() {
    const b = $('#disc-run'), ks = KS.filter((k) => !have(S.disc.variant, k));
    b.disabled = true;
    $('#disc-status').textContent = '';
    try {
      await api(`api/experiments/${enc()}/discovery`, { method: 'POST', body: { variant: S.disc.variant, ks } });
      D.running = true;
      D.runEid = S.eid;
      loadDiscovery();
      ctx.pollJob();
    } catch (e) {
      $('#disc-status').textContent = e.message;
    } finally {
      b.disabled = false;
    }
  }

  // each poll: when a discovery job on the shown experiment ends, learn which results exist now and show them
  let seen = null; // the experiment a discovery job was last seen running on
  async function jobStatus(s) {
    if (s.stage === 'discovery') {
      seen = s.eid;
      if (s.eid === S.eid && !D.running) {
        Object.assign(D, { running: true, runEid: s.eid });
        if (S.tab === 'discovery') loadDiscovery();
      }
      return;
    }
    const ended = seen ?? (D.running ? D.runEid : null); // (a job started here may end before a poll sees it)
    seen = null;
    if (ended == null) return;
    Object.assign(D, { running: false, runEid: null });
    if (ended !== S.eid) return;
    const eid = S.eid;
    try {
      const d = await api(`api/experiments/${enc()}`);
      if (eid !== S.eid) return;
      S.detail.discovery = d.discovery;
      S.detail.meta = d.meta;
    } catch { /* keeps the old list */ }
    for (const k of [...docs.keys()]) if (k.startsWith(`${eid}:`)) docs.delete(k); // rewritten files
    for (const k of [...members.keys()]) if (k.startsWith(`${eid}:`)) members.delete(k);
    colorCache = null;
    ctx.renderControls();
    if (S.colorBy === 'cluster') ctx.draw();
    if (S.tab === 'discovery') loadDiscovery();
    if (s.error && S.tab === 'discovery') $('#disc-status').textContent = s.error;
  }

  function renderDiscovery() {
    const status = $('#disc-status'), run = $('#disc-run');
    const { variant, k } = S.disc;
    run.hidden = D.status !== 'missing';
    const missing = KS.filter((x) => !have(variant, x));
    run.textContent = `Run discovery (${variant}, k ${missing.join(', ')})`;
    const flow = $('#flow'), list = $('#clusters'), head = $('#clusters-head');
    flow.replaceChildren();
    list.replaceChildren();
    head.replaceChildren();
    $('#disc-body').hidden = D.status !== 'ok';
    const failed = (S.detail?.meta?.error || '').startsWith('Discovery failed') ? ` ${S.detail.meta.error}` : '';
    status.textContent = {
      missing: `Discovery has not run for ${variant}, k ${k}.${failed}`,
      running: 'Discovery is running; its progress is in the top bar. The result shows here when it is done.',
      loading: 'Loading…',
      error: D.error,
      ok: '',
      idle: '',
    }[D.status] ?? '';
    if (D.status !== 'ok') return;
    const doc = shownDoc();
    if (!doc) return;
    drawFlow(doc);
    renderClusters(doc);
  }

  // ---- the flow diagram ------------------------------------------------------------------------------------------

  function layout(doc) {
    const P = doc.layers.length;
    const W = Math.max(240, $('#flow-box').clientWidth || 240);
    const stable = doc.layers.map((layer) => layer.filter((c) => c.stable));
    const count = Math.max(1, ...stable.map((s) => s.length));
    const H = Math.min(640, Math.max(300, 160 + 10 * count));
    const ml = 8, mr = 8, mt = 22, mb = 8, gap = 4;
    const bw = Math.max(4, Math.min(14, ((W - ml - mr) / Math.max(1, P)) * 0.4));
    const x = (l) => (P > 1 ? ml + (l * (W - ml - mr - bw)) / (P - 1) : (W - bw) / 2);
    const most = Math.max(1, ...stable.map((s) => s.reduce((a, c) => a + c.size, 0)));
    const px = Math.max(0.01, (H - mt - mb - gap * (count - 1)) / most);
    const incoming = new Map(); // "l:id" -> links into it
    for (const ln of doc.links) {
      const key = `${ln.layer + 1}:${ln.to}`;
      if (!incoming.has(key)) incoming.set(key, []);
      incoming.get(key).push(ln);
    }
    const bands = new Map(); // "l:id" -> {l, c, x, y, h}
    stable.forEach((cs, l) => {
      // order: by the mean height of the bands feeding each one (fewer crossings), unfed ones last by size
      const center = (c) => {
        const ins = (incoming.get(`${l}:${c.id}`) || []).map((ln) => [bands.get(`${l - 1}:${ln.from}`), ln]);
        let s = 0, w = 0;
        for (const [b, ln] of ins) if (b) { const wt = ln.share * b.c.size; s += (b.y + b.h / 2) * wt; w += wt; }
        return w ? s / w : Infinity;
      };
      const order = cs.map((c) => [c, center(c)]).sort((a, b) => a[1] - b[1] || b[0].size - a[0].size);
      let y = mt;
      for (const [c] of order) {
        const h = Math.max(2, c.size * px);
        bands.set(`${l}:${c.id}`, { l, c, x: x(l), y, h });
        y += h + gap;
      }
    });
    return { W, H, P, bw, px, bands, x, mt };
  }

  // the bands linked to the selected one through depth (back to its sources and on to where it goes)
  function lineage(doc, sel) {
    const out = new Set([sel]);
    const walk = (dir) => {
      let changed = true;
      while (changed) {
        changed = false;
        for (const ln of doc.links) {
          const a = `${ln.layer}:${ln.from}`, b = `${ln.layer + 1}:${ln.to}`;
          const [src, dst] = dir > 0 ? [a, b] : [b, a];
          if (out.has(src) && !out.has(dst) && (dir > 0 ? bandLayer(src) >= selLayer : bandLayer(src) <= selLayer)) {
            out.add(dst);
            changed = true;
          }
        }
      }
    };
    const bandLayer = (key) => Number(key.split(':')[0]);
    const selLayer = bandLayer(sel);
    walk(1);
    walk(-1);
    return out;
  }

  function drawFlow(doc) {
    const box = $('#flow');
    const L = layout(doc);
    box.setAttribute('viewBox', `0 0 ${L.W} ${L.H}`);
    box.setAttribute('height', String(L.H));
    if (!L.bands.size) {
      const t = svg('text', { x: L.W / 2, y: L.H / 2, 'text-anchor': 'middle', class: 'empty' });
      t.textContent = `No stable clusters at any layer for ${S.disc.variant}, k ${S.disc.k}.`;
      box.appendChild(t);
      return;
    }
    const sel = D.sel != null ? `${S.layer}:${D.sel}` : null;
    const lit = sel && L.bands.has(sel) ? lineage(doc, sel) : null;
    // the selected layer's column, and the layer names (clickable)
    const colW = L.P > 1 ? (L.x(1) - L.x(0)) : L.W;
    box.appendChild(svg('rect', { x: L.x(S.layer) - (colW - L.bw) / 2, y: 0, width: colW, height: L.H,
      class: 'col-at' }));
    const step = Math.max(1, Math.ceil(26 / colW));
    for (let l = 0; l < L.P; l++) {
      if (l % step && l !== S.layer) continue;
      const t = svg('text', { x: L.x(l) + L.bw / 2, y: 14, 'text-anchor': 'middle',
        class: `col-name${l === S.layer ? ' at' : ''}`, 'data-layer': l });
      t.textContent = `L${l}`;
      t.addEventListener('click', () => { D.sel = null; ctx.setLayer(l); renderDiscovery(); });
      box.appendChild(t);
    }
    // links: ribbons from the source band to the target band, thickness = shared tokens
    const outOff = new Map(), inOff = new Map();
    const sorted = [...doc.links].sort((a, b) => {
      const ta = L.bands.get(`${a.layer + 1}:${a.to}`), tb = L.bands.get(`${b.layer + 1}:${b.to}`);
      const sa = L.bands.get(`${a.layer}:${a.from}`), sb = L.bands.get(`${b.layer}:${b.from}`);
      return (sa?.y ?? 0) - (sb?.y ?? 0) || (ta?.y ?? 0) - (tb?.y ?? 0);
    });
    for (const ln of sorted) {
      const ka = `${ln.layer}:${ln.from}`, kb = `${ln.layer + 1}:${ln.to}`;
      const a = L.bands.get(ka), b = L.bands.get(kb);
      if (!a || !b) continue;
      const t = Math.max(1, Math.min(a.h, ln.share * a.c.size * L.px));
      const ya = a.y + (outOff.get(ka) ?? 0), yb = b.y + (inOff.get(kb) ?? 0);
      outOff.set(ka, (outOff.get(ka) ?? 0) + t);
      inOff.set(kb, Math.min(b.h - 1, (inOff.get(kb) ?? 0) + t));
      const x0 = a.x + L.bw, x1 = b.x, xm = (x0 + x1) / 2;
      const path = svg('path', {
        d: `M${x0},${ya}C${xm},${ya} ${xm},${yb} ${x1},${yb}` +
          `L${x1},${yb + t}C${xm},${yb + t} ${xm},${ya + t} ${x0},${ya + t}Z`,
        class: `link tag-${tagClass(a.c.tag)}${lit && !(lit.has(ka) && lit.has(kb)) ? ' dim' : ''}`,
      });
      const title = svg('title', {});
      title.textContent = `${layerName(ln.layer)} cluster ${ln.from} → ${layerName(ln.layer + 1)} cluster ${ln.to}: ` +
        `${pct(ln.share)} of its tokens`;
      path.appendChild(title);
      box.appendChild(path);
    }
    for (const [key, b] of L.bands) {
      const r = svg('rect', { x: b.x, y: b.y, width: L.bw, height: b.h, rx: 2,
        class: `band tag-${tagClass(b.c.tag)}${key === sel ? ' sel' : ''}${lit && !lit.has(key) ? ' dim' : ''}`,
        'data-layer': b.l, 'data-id': b.c.id, tabindex: 0, role: 'button' });
      const title = svg('title', {});
      title.textContent = `${layerName(b.l)} · cluster ${b.c.id} · ${b.c.tag} · ${b.c.size} tokens · stability ` +
        `${b.c.stability.toFixed(2)}`;
      r.appendChild(title);
      const pick = () => selectCluster(b.l, b.c.id);
      r.addEventListener('click', pick);
      r.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } });
      box.appendChild(r);
    }
  }

  function selectCluster(layer, id) {
    D.sel = id;
    ctx.setLayer(layer);
    renderDiscovery();
    document.querySelector(`#clusters li.cluster[data-id="${id}"]`)?.scrollIntoView({ block: 'nearest' });
  }

  new ResizeObserver(() => {
    if (S.tab === 'discovery' && D.status === 'ok') {
      const doc = shownDoc();
      if (doc) { $('#flow').replaceChildren(); drawFlow(doc); }
    }
  }).observe($('#flow-box'));

  // ---- the cluster list ------------------------------------------------------------------------------------------

  function renderClusters(doc) {
    const layer = S.layer, head = $('#clusters-head'), list = $('#clusters');
    const all = doc.layers[layer] || [], stable = all.filter((c) => c.stable);
    const total = all.reduce((a, c) => a + c.size, 0), inStable = stable.reduce((a, c) => a + c.size, 0);
    head.append(el('b', null, layerName(layer)), el('span', 'muted',
      ` · ${stable.length} stable of ${all.length} clusters · ${pct(total ? inStable / total : 0)} of the generated ` +
      'tokens'));
    const anyLabels = S.labels.length || all.some((c) => Object.keys(c.labels || {}).length);
    $('#labels-stale').hidden = !anyLabels;
    if (layer === 0 && stable.length) head.append(el('span', 'muted', ' · At layer 0 the only component is the embedding.'));
    if (!stable.length) {
      list.appendChild(el('li', 'muted small empty', `No stable clusters at ${layerName(layer)}: none was found ` +
        'again with other seeds and in both halves of the runs. Try another layer (a column above) or k.'));
      return;
    }
    for (const c of stable) list.appendChild(clusterItem(doc, layer, c, total));
  }

  function line(label, ...content) {
    const p = el('div', 'c-line');
    p.append(el('span', 'c-key', label), ...content);
    return p;
  }

  function clusterItem(doc, layer, c, total) {
    const li = el('li', `cluster${c.id === D.sel ? ' sel' : ''}`);
    li.dataset.id = c.id;
    const hex = clusterHex(doc, layer, c.id);
    const head = el('div', 'c-head');
    const sw = el('i', 'sw');
    sw.style.background = hex;
    sw.title = 'Its color on the map when coloring by cluster';
    const tag = el('span', `tag tag-${tagClass(c.tag)}`, c.tag);
    tag.title = TAGS[c.tag] ?? '';
    head.append(sw, el('b', null, `Cluster ${c.id}`), tag,
      el('span', 'muted small', `${c.size} tokens · ${pct(total ? c.size / total : 0)} of the layer`));
    head.addEventListener('click', () => { D.sel = c.id; renderDiscovery(); });
    li.appendChild(head);
    const where = c.stretch != null
      ? `spread ${c.spread.toFixed(2)} over ${c.n_prompts} prompt${c.n_prompts === 1 ? '' : 's'} · stretch ` +
        `${c.stretch.toFixed(1)} tokens · ${c.n_sets.toFixed(1)} sets`
      : `over ${c.n_prompts} prompt${c.n_prompts === 1 ? '' : 's'}`;
    const meta = el('div', 'small muted', `stability ${c.stability.toFixed(2)} · ${where}`);
    meta.title = 'spread: effective number of prompts against the whole run\'s (1 = everywhere); stretch: tokens ' +
      'per run of consecutive tokens (1 = single words); sets: effective number of sets the tokens come from';
    li.appendChild(meta);

    const toks = el('div', 'chips');
    for (const [text, lift, n] of c.top_tokens || []) {
      const chip = el('span', 'chip');
      chip.append(el('span', 'tok', vis(text)), el('span', 'muted', ` ×${lift.toFixed(1)} · ${n}`));
      chip.title = `${n} times in the cluster; ${lift.toFixed(2)} times as frequent as in all generated tokens`;
      toks.appendChild(chip);
    }
    if (!(c.top_tokens || []).length) toks.appendChild(el('span', 'muted small', 'no token occurs 3 times or more'));
    li.appendChild(line('top tokens', toks));

    const atlas = (c.nearest_atlas || []).map(([n, d]) => `${n} (${d.toFixed(2)})`).join(' · ');
    li.appendChild(line('nearest atlas', el('span', atlas ? null : 'muted',
      atlas || 'none: there is no done atlas experiment on this model')));

    const sets = el('span');
    for (const [name, f] of Object.entries(c.sets || {})) {
      if (f <= 0) continue;
      const i = (S.detail.sets || []).findIndex((s) => s.name === name);
      const s = el('i', 'sw');
      s.style.background = i >= 0 ? setColor(i) : 'transparent';
      sets.append(s, el('span', 'c-frac', `${name} ${pct(f)}`));
    }
    li.appendChild(line('sets', sets));
    const labs = Object.entries(c.labels || {}).filter(([, f]) => f > 0);
    li.appendChild(line('labels', el('span', labs.length ? null : 'muted',
      labs.length ? labs.map(([n, f]) => `${n} ${pct(f)}`).join(' · ') : 'none')));

    const ps = c.passages || [], all = D.showAll.has(c.id);
    const box = el('div', 'passages');
    for (const p of all ? ps : ps.slice(0, PASSAGES_SHOWN)) box.appendChild(passage(p, hex));
    if (ps.length > PASSAGES_SHOWN) {
      const more = el('button', 'link', all ? 'fewer passages' : `all ${ps.length} passages`);
      more.type = 'button';
      more.addEventListener('click', () => {
        if (all) D.showAll.delete(c.id); else D.showAll.add(c.id);
        renderDiscovery();
      });
      box.appendChild(more);
    }
    li.appendChild(line('passages', box));

    const acts = el('div', 'c-acts');
    const showBtn = el('button', 'secondary mini', 'Show on map');
    showBtn.type = 'button';
    showBtn.addEventListener('click', () => showOnMap(layer, c));
    const save = el('button', 'secondary mini', 'Save as label');
    save.type = 'button';
    const labelHex = LABEL_HEX[Math.min(clusterSlot(doc, layer, c.id), N_COLORS)];
    save.addEventListener('click', () => saveAsLabel(layer, c, labelHex));
    const err = el('span', 'note small');
    acts.append(showBtn, save,
      ctx.sourcesButton({ kind: 'cluster', variant: S.disc.variant, k: S.disc.k, layer, cluster: c.id }), err);
    li.appendChild(acts);
    li._err = err;
    return li;
  }

  // a passage: the tokens around a member (the nearest ones to the cluster's center), members highlighted
  function passage(p, hex) {
    const r = S.runById.get(p.run);
    const div = el('button', 'passage');
    div.type = 'button';
    div.title = r ? `${setName(r.set)} · ${promptText(r)} · sample ${sampleNo(r)}: read the run in the text pane` : '';
    if (r) {
      const sw = el('i', 'sw');
      sw.style.background = setColor(r.set);
      div.appendChild(sw);
    }
    const toks = el('span', 'toks');
    p.tokens.forEach((t, i) => {
      const s = el('span', p.hit[i] ? 'hit' : null, vis(t));
      if (p.hit[i]) s.style.setProperty('--hit', hex);
      if (i === p.at) s.classList.add('at');
      toks.appendChild(s);
    });
    div.appendChild(toks);
    div.addEventListener('click', () => { if (r) ctx.selectRun(p.run, r.first_row + p.pos); });
    return div;
  }

  async function membersOf(layer, c, errBox) {
    try {
      const m = await membersEntry(layer).p;
      return m[String(c.id)] ?? [];
    } catch (e) {
      if (errBox) errBox.textContent = e.message;
      return null;
    }
  }

  async function showOnMap(layer, c) {
    const err = document.querySelector(`#clusters li.cluster[data-id="${c.id}"] .c-acts .note`);
    const rows = await membersOf(layer, c, err);
    if (!rows) return;
    show('map');
    ctx.setLayer(layer);
    ctx.setMarked(rows, `cluster ${c.id} of ${layerName(layer)} (${S.disc.variant}, k ${S.disc.k}), ${rows.length} ` +
      'tokens');
  }

  async function saveAsLabel(layer, c, hex) {
    const err = document.querySelector(`#clusters li.cluster[data-id="${c.id}"] .c-acts .note`);
    const rows = await membersOf(layer, c, err);
    if (!rows) return;
    ctx.openLabelDialog(ctx.spansOfRows(rows, false), {
      name: `${layerName(layer).split(' ')[0]} cluster ${c.id} (${S.disc.variant}, k ${S.disc.k})`, color: hex,
    });
  }

  return { show, experimentOpened, layerChanged, labelsChanged, jobStatus, clusterColors, clusterNote };
}
