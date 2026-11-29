// The map page: state, wiring and the corner readout. Everything shown from the API that is model or user text is
// set with textContent.
import { createMap } from './map.js';
import { renderRun } from './text.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

const METHOD = { diff_means: 'diff. of means', logistic: 'logistic' };
const VIEW_CACHE = 6;

const S = {
  info: null, experiments: [], eid: null, detail: null, runById: new Map(), labels: [],
  layer: 0, mode: 'token', dim: 3, colorBy: 'set', hidden: new Set(),
  view: null, scores: null, selected: null, pinned: null, highlighted: [], drawn: 0,
};
window.__lv = S; // test hook: highlighted, layer, view, mode, dim, drawn

class ApiError extends Error {
  constructor(status, message) { super(message); this.status = status; }
}

async function api(path) {
  const r = await fetch(path);
  if (r.ok) return r.json();
  let msg = `${r.status} ${r.statusText}`;
  try {
    const d = (await r.json()).detail;
    msg = Array.isArray(d) ? d.join(' ') : String(d ?? msg);
  } catch { /* not JSON */ }
  throw new ApiError(r.status, msg);
}

// ---- small helpers ----------------------------------------------------------------------------------------------

function hexRgb(hex) {
  const n = parseInt(String(hex).trim().replace('#', ''), 16);
  return Number.isFinite(n) ? [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255] : [0.5, 0.5, 0.5];
}
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const nPoints = () => S.detail?.meta?.n_points ?? S.info?.n_points ?? 1;
const layerName = (k) => (k === 0 ? 'L0 (embedding)' : `L${k}`);
const setName = (i) => S.detail?.sets?.[i]?.name ?? `set ${i}`;
const setColor = (i) => S.detail?.sets?.[i]?.color ?? '#888888';

function promptText(run) {
  const s = S.detail.sets[run.set];
  const item = s?.items?.[run.prompt];
  return item ?? s?.prompts?.[run.prompt] ?? `prompt ${run.prompt}`;
}

function showMessage(text) {
  const m = $('#message');
  m.textContent = text;
  m.hidden = !text;
}

// ---- experiments ------------------------------------------------------------------------------------------------

async function loadExperiments() {
  S.experiments = await api('api/experiments');
  const sel = $('#experiment');
  sel.replaceChildren();
  for (const e of [...S.experiments].reverse()) {
    const o = el('option', null, `${e.name} · ${e.type ?? '?'}${e.status === 'done' ? '' : ` · ${e.status}`}`);
    o.value = e.id;
    sel.appendChild(o);
  }
  if (!S.experiments.length) {
    sel.appendChild(el('option', null, 'No experiments yet'));
    sel.disabled = true;
  } else {
    sel.disabled = false;
  }
  if (S.eid) sel.value = S.eid;
}

let openSeq = 0;
async function openExperiment(eid) {
  const seq = ++openSeq;
  let detail;
  try {
    detail = await api(`api/experiments/${encodeURIComponent(eid)}`);
  } catch (e) {
    if (seq === openSeq) showMessage(e.message);
    return;
  }
  if (seq !== openSeq) return;
  ++viewSeq; ++textSeq; // loads started for the experiment shown before are dropped when they complete
  Object.assign(S, { eid, detail, view: null, scores: null, selected: null, pinned: null, highlighted: [],
    labels: [], hidden: new Set(), mode: detail.spec.type === 'atlas' ? 'run' : 'token' });
  S.runById = new Map(detail.runs.map((r) => [r.run, r]));
  S.layer = Math.min(S.layer, nPoints() - 1);
  $('#experiment').value = eid;
  const slider = $('#layer');
  slider.max = String(nPoints() - 1);
  slider.value = String(S.layer);
  $('#layer-name').textContent = `${layerName(S.layer)} / ${nPoints() - 1}`;
  renderControls();
  renderSets();
  renderRuns();
  renderText();
  map.highlight([]);
  map.reset();
  if (detail.meta.status !== 'done') {
    const why = detail.meta.error ? ` (${detail.meta.error})` : '';
    map.setPoints({ coords: [], rows: [], regions: null }, [], null);
    S.drawn = 0;
    $('#readout').replaceChildren();
    $('#curve').replaceChildren();
    $('#curve-note').textContent = '';
    showMessage(`Experiment '${detail.spec.name}' is ${detail.meta.status}, not done${why}, so it has no map.`);
    renderLabels();
    return;
  }
  showMessage('');
  loadScores();
  loadView();
  try {
    S.labels = await api(`api/experiments/${encodeURIComponent(eid)}/labels`);
  } catch { S.labels = []; }
  if (seq !== openSeq) return;
  renderLabels();
  if (S.colorBy === 'label') draw();
}

// ---- view -------------------------------------------------------------------------------------------------------

const views = new Map();
// One view request at a time: while one is in flight, slider moves only update S (and the layer label, curve
// marker and readout); when it completes, the loop fetches whatever S asks for then, skipping the layers passed over.
// openExperiment bumps viewSeq so a load started for another experiment is never drawn.
let viewSeq = 0, viewFailed = false, viewBusy = false;
async function loadView() {
  renderReadout();
  if (viewBusy) return;
  viewBusy = true;
  try {
    for (;;) {
      const seq = viewSeq, { eid, mode, layer } = S;
      const key = `${eid}:${mode}:${layer}`;
      let v = views.get(key), err = null;
      if (!v) {
        try {
          v = await api(`api/experiments/${encodeURIComponent(eid)}/view?layer=${layer}&mode=${mode}`);
          prepare(v);
          views.set(key, v);
          while (views.size > VIEW_CACHE) views.delete(views.keys().next().value);
        } catch (e) { err = e; }
      }
      if (seq !== viewSeq || eid !== S.eid || mode !== S.mode || layer !== S.layer) {
        if (S.detail?.meta.status !== 'done') return;  // the experiment now shown has no map
        continue;  // S moved on while this was loading: fetch what it asks for now
      }
      if (err) {
        viewFailed = true;
        S.view = null;
        map.setPoints({ coords: [], rows: [], regions: null }, [], null);
        S.drawn = 0;
        showMessage(err.message);
      } else {
        viewFailed = false;
        S.view = v;
        showMessage(v.rows.length ? '' : 'This layer has no generated tokens to map.');
        draw();
      }
      renderReadout();
      return;
    }
  } finally {
    viewBusy = false;
  }
}

function prepare(v) {
  const c = v.coords, n = v.rows.length, center = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) center[j] += c[3 * i + j] / n;
  let m = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) m = Math.max(m, Math.abs(c[3 * i + j] - center[j]));
  v.center = center;
  v.scale = m > 0 ? 1 / m : 1;
  v.index = new Map(v.rows.map((r, i) => [r, i]));
}

// per point r g b in 0..1
function pointColors(v, keep) {
  const grey = hexRgb(css('--muted'));
  const by = S.colorBy === 'position' && S.mode === 'run' ? 'set' : S.colorBy;
  const out = new Float32Array(3 * keep.length);
  const setRgb = (S.detail.sets || []).map((s) => hexRgb(s.color));
  let label = null, maxGen = 1;
  if (by === 'label') label = labelColors();
  if (by === 'position') for (const r of S.detail.runs) maxGen = Math.max(maxGen, r.n_generated);
  const early = hexRgb(css('--s1')), late = hexRgb(css('--s2'));
  keep.forEach((i, k) => {
    let c;
    if (by === 'label') {
      c = label.get(v.rows[i]) ?? grey;
    } else if (by === 'position') {
      const r = S.runById.get(v.runs[i]);
      const g = v.rows[i] - r.first_row - (r.n_rows - r.n_generated);
      const t = maxGen > 1 ? g / (maxGen - 1) : 0;
      c = early.map((e, j) => e + (late[j] - e) * t);
    } else {
      c = setRgb[v.sets[i]] ?? grey;
    }
    out.set(c, 3 * k);
  });
  return out;
}

// view row -> label color (token rows in token mode; runs at least half labelled in run mode); later labels win
function labelColors() {
  const out = new Map();
  for (const lab of S.labels) {
    const rgb = hexRgb(lab.color);
    const perRun = new Map();
    for (const [run, start, end] of lab.spans) {
      const r = S.runById.get(run);
      if (!r) continue;
      const first = r.first_row + r.n_rows - r.n_generated;
      for (let row = r.first_row + start; row <= r.first_row + end; row++) {
        if (row < first || row >= r.first_row + r.n_rows) continue;
        if (S.mode === 'token') out.set(row, rgb);
        else perRun.set(run, (perRun.get(run) ?? 0) + 1);
      }
    }
    for (const [run, n] of perRun) if (n >= 0.5 * S.runById.get(run).n_generated) out.set(run, rgb);
  }
  return out;
}

function draw() {
  const v = S.view;
  if (!v) return;
  const keep = [];
  for (let i = 0; i < v.rows.length; i++) if (!S.hidden.has(v.sets[i])) keep.push(i);
  const coords = new Float32Array(3 * keep.length);
  keep.forEach((i, k) => coords.set(v.coords.slice(3 * i, 3 * i + 3), 3 * k));
  let regions = null;
  if (v.regions) {
    const shown = new Set((S.detail.sets || []).map((s, i) => (S.hidden.has(i) ? null : s.name)));
    const colorOf = new Map((S.detail.sets || []).map((s) => [s.name, s.color]));
    regions = {};
    for (const [name, r] of Object.entries(v.regions)) {
      if (!shown.has(name)) continue;  // links: the 3 nearest among the sets shown ("others" lists them all)
      const nearest = (r.others ?? r.nearest).filter(([o]) => shown.has(o)).slice(0, 3);
      regions[name] = { ...r, color: colorOf.get(name), nearest };
    }
  }
  map.setPoints({ coords, rows: keep.map((i) => v.rows[i]), regions, center: v.center, scale: v.scale },
    pointColors(v, keep), S.mode === 'token' ? keep.map((i) => v.runs[i]) : null);
  S.drawn = keep.length;
  map.highlight(S.highlighted);
}

// ---- readout and separability curve -----------------------------------------------------------------------------

function scoreEntries(sc) {
  const names = (S.detail.sets || []).map((s) => s.name);
  if (names.length === 2 && sc[names[0]]) {
    const rest = Object.keys(sc).filter((k) => !names.includes(k));
    return [[`${names[0]} vs ${names[1]}`, sc[names[0]], setColor(0)], ...rest.map((k) => [k, sc[k], null])];
  }
  return Object.entries(sc).map(([k, s]) => {
    const i = names.indexOf(k);
    return [k, s, i >= 0 ? setColor(i) : null];
  });
}

function fmtScore(s) {
  if (s.acc == null) return `not scored: ${s.reason ?? 'no score'}`;
  return `${s.acc.toFixed(2)} (${METHOD[s.method] ?? s.method}, control ${s.control.toFixed(2)})`;
}

function renderReadout() {
  const r = $('#readout');
  r.replaceChildren();
  if (!S.detail || S.detail.meta.status !== 'done') return;
  const v = S.view && S.view.layer === S.layer && S.view.mode === S.mode ? S.view : null;
  const head = el('div', 'ro-head');
  const pct = v ? `${Math.round(100 * v.var_ratio.slice(0, S.dim).reduce((a, b) => a + (b ?? 0), 0))}%` : '…';
  head.append(el('b', null, layerName(S.layer)), ` · PC1–${S.dim} explain ${pct}`);
  r.appendChild(head);
  const sc = S.scores?.[S.mode]?.[S.layer] ?? v?.scores;
  const sep = el('div', 'ro-sep');
  sep.title = 'Held-out balanced accuracy of a linear classifier in the full space, holding out whole prompts; ' +
    'the control is the same classifier trained on shuffled labels.';
  sep.appendChild(el('span', 'muted', 'separability'));
  if (!sc) {
    sep.append(' …');
  } else {
    const ul = el('ul');
    for (const [name, s, color] of scoreEntries(sc)) {
      const li = el('li');
      const i = el('i', 'sw');
      i.style.background = color ?? 'transparent';
      li.append(i, el('span', 'ro-name', `${name}: `), el('span', s.acc == null ? 'muted' : null, fmtScore(s)));
      ul.appendChild(li);
    }
    sep.appendChild(ul);
  }
  r.appendChild(sep);
}

async function loadScores() {
  const eid = S.eid;
  $('#curve-note').textContent = '';
  try {
    const sc = await api(`api/experiments/${encodeURIComponent(eid)}/scores`);
    if (eid !== S.eid) return;
    S.scores = sc;
  } catch (e) {
    if (eid !== S.eid) return;
    S.scores = null;
    $('#curve-note').textContent = e.message;
  }
  drawCurve();
  renderReadout();
}

const SVG = 'http://www.w3.org/2000/svg';
const svg = (tag, attrs) => {
  const e = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
};

function drawCurve() {
  const box = $('#curve');
  box.replaceChildren();
  const w = box.clientWidth, h = box.clientHeight, P = nPoints();
  if (!w || !h) return;
  const half = 8; // the slider thumb's half width: layer k sits under the thumb's center
  const x = (k) => (P > 1 ? half + (k / (P - 1)) * (w - 2 * half) : w / 2);
  const y = (a) => 4 + (1 - (Math.max(0.3, Math.min(1, a)) - 0.3) / 0.7) * (h - 8);
  box.append(svg('line', { x1: 0, x2: w, y1: y(0.5), y2: y(0.5), class: 'chance' }),
    svg('line', { x1: x(S.layer), x2: x(S.layer), y1: 0, y2: h, class: 'at' }));
  const per = S.scores?.[S.mode];
  if (!per || !S.detail) return;
  const names = (S.detail.sets || []).map((s) => s.name);
  const series = names.length === 2 ? [[names[0], css('--ink')]] : names.map((n, i) => [n, setColor(i)]);
  const line = (vals, cls, color) => {
    let pts = [];
    const flush = () => {
      if (pts.length > 1) {
        const p = svg('polyline', { points: pts.join(' '), class: cls });
        if (color) p.style.stroke = color;
        box.appendChild(p);
      }
      pts = [];
    };
    vals.forEach((a, k) => (a == null ? flush() : pts.push(`${x(k).toFixed(1)},${y(a).toFixed(1)}`)));
    flush();
  };
  const ctrl = per.map((sc) => {
    const c = series.map(([n]) => sc?.[n]?.control).filter((a) => a != null);
    return c.length ? c.reduce((a, b) => a + b, 0) / c.length : null;
  });
  line(ctrl, 'control', null);
  for (const [n, color] of series) line(per.map((sc) => sc?.[n]?.acc ?? null), 'acc', color);
}

// ---- left panel -------------------------------------------------------------------------------------------------

function renderControls() {
  for (const m of ['token', 'run']) $(`#mode-${m}`).setAttribute('aria-pressed', String(S.mode === m));
  for (const d of [2, 3]) $(`#dim-${d}`).setAttribute('aria-pressed', String(S.dim === d));
  const pos = $('#color-by option[value=position]');
  pos.disabled = S.mode === 'run';
  if (S.mode === 'run' && S.colorBy === 'position') S.colorBy = 'set';
  $('#color-by').value = S.colorBy;
  $('#color-note').textContent = S.colorBy === 'position' ? 'blue: first generated token → orange: last' : '';
}

function renderSets() {
  const ul = $('#sets');
  ul.replaceChildren();
  (S.detail.sets || []).forEach((s, i) => {
    const li = el('li');
    const label = el('label');
    const cb = el('input');
    cb.type = 'checkbox';
    cb.checked = !S.hidden.has(i);
    cb.addEventListener('change', () => {
      if (cb.checked) S.hidden.delete(i); else S.hidden.add(i);
      draw();
    });
    const sw = el('i', 'sw');
    sw.style.background = s.color;
    const n = S.detail.runs.filter((r) => r.set === i).length;
    label.append(cb, sw, el('span', null, s.name), el('span', 'muted small', ` ${n} runs`));
    if (s.system) label.title = `system: ${s.system}`;
    li.appendChild(label);
    ul.appendChild(li);
  });
}

function renderLabels() {
  const ul = $('#labels');
  ul.replaceChildren();
  if (!S.labels.length) {
    ul.appendChild(el('li', 'muted small', 'No labels yet.'));
    return;
  }
  for (const lab of S.labels) {
    const li = el('li');
    const sw = el('i', 'sw');
    sw.style.background = lab.color;
    li.append(sw, el('span', null, lab.name), el('span', 'muted small', ` ${lab.spans.length} spans`));
    ul.appendChild(li);
  }
}

function renderRuns() {
  const box = $('#runs');
  box.replaceChildren();
  const bySet = new Map();
  for (const r of S.detail.runs) {
    if (!bySet.has(r.set)) bySet.set(r.set, new Map());
    const key = promptText(r);
    const g = bySet.get(r.set);
    if (!g.has(key)) g.set(key, []);
    g.get(key).push(r);
  }
  for (const [si, prompts] of [...bySet].sort((a, b) => a[0] - b[0])) {
    const group = el('div', 'set-group');
    const h = el('h4');
    const sw = el('i', 'sw');
    sw.style.background = setColor(si);
    h.append(sw, el('span', null, setName(si)));
    group.appendChild(h);
    for (const [text, runs] of prompts) {
      const pg = el('div', 'prompt-group');
      const pt = el('div', 'ptext', text);
      pt.title = text;
      const ul = el('ul');
      for (const r of runs) {
        const li = el('li');
        li.dataset.run = r.run;
        li.tabIndex = 0;
        li.append(el('span', null, `sample ${r.sample}`), el('span', 'muted small', ` ${r.n_generated} tokens`));
        const pin = el('button', 'pin', 'pin');
        pin.type = 'button';
        pin.title = 'Show this run below the selected one';
        pin.addEventListener('click', (e) => { e.stopPropagation(); pinRun(r.run); });
        li.appendChild(pin);
        li.addEventListener('click', () => selectRun(r.run));
        li.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); selectRun(r.run); } });
        ul.appendChild(li);
      }
      pg.append(pt, ul);
      group.appendChild(pg);
    }
    box.appendChild(group);
  }
  if (!S.detail.runs.length) box.appendChild(el('p', 'muted small', 'No runs recorded.'));
}

// ---- text pane --------------------------------------------------------------------------------------------------

function otherCondition(run) {
  const r = S.runById.get(run);
  if (!r || (S.detail.sets || []).length !== 2) return null;
  const text = promptText(r);
  const cands = S.detail.runs.filter((o) => o.set !== r.set && promptText(o) === text);
  return (cands.find((o) => o.sample === r.sample) ?? cands[0])?.run ?? null;
}

function selectRun(run, row = null) {
  S.selected = run;
  S.pinned = otherCondition(run) ?? (S.pinned === run ? null : S.pinned);
  for (const li of document.querySelectorAll('#runs li')) li.classList.toggle('sel', Number(li.dataset.run) === run);
  loadText(row);
}

function pinRun(run) {
  S.pinned = run === S.selected ? null : run;
  loadText();
}

const runCache = new Map();
async function runTokens(run, layer) {
  const key = `${S.eid}:${run}:${layer ?? ''}`;
  if (runCache.has(key)) return runCache.get(key);
  const q = layer == null ? '' : `?layer=${layer}`;
  const p = api(`api/experiments/${encodeURIComponent(S.eid)}/runs/${run}${q}`);
  runCache.set(key, p);
  p.catch(() => runCache.delete(key));
  while (runCache.size > 64) runCache.delete(runCache.keys().next().value);
  return p;
}

let textSeq = 0, textViews = [];
function renderText() {
  const box = $('#text');
  box.replaceChildren(el('p', 'muted small', 'Click a run in the list, or a point on the map, to read it here.'));
  textViews = [];
}

async function loadText(row = null) {
  const seq = ++textSeq;
  const runs = [S.selected, S.pinned].filter((r) => r != null);
  if (!runs.length) return renderText();
  const two = (S.detail.sets || []).length === 2;
  let data;
  try {
    data = await Promise.all(runs.map((r) => runTokens(r, two ? S.layer : null)));
  } catch (e) {
    if (seq === textSeq) $('#text').replaceChildren(el('p', 'note', e.message));
    return;
  }
  if (seq !== textSeq || data.some((d) => !S.runById.has(d.run))) return;
  const box = $('#text');
  box.replaceChildren();
  const scale = Math.max(1e-9, ...data.flatMap((d) => d.tokens.filter((t) => !t.is_prompt).map((t) => Math.abs(t.proj ?? 0))));
  textViews = data.map((d, i) => {
    const r = S.runById.get(d.run);
    const div = el('div', 'run');
    box.appendChild(div);
    const auto = i === 1 && d.run === otherCondition(S.selected);
    const title = `${i === 1 ? (auto ? 'Same prompt, other condition: ' : 'Pinned: ') : ''}${setName(r.set)} · ` +
      `${promptText(r)} · sample ${r.sample}`;
    return renderRun(div, d, {
      tint: two, colors: [setColor(0), setColor(1)], scale, title,
      onHover: (row) => hoverRow(row == null ? null : (S.mode === 'token' ? row : d.run)),
      onSelect: () => {}, // labels from a text selection are added with labels
    });
  });
  if (two) {
    const legend = el('p', 'muted small legend');
    legend.textContent = `Tint: toward ${setName(0)} or ${setName(1)} along the ${setName(0)} − ${setName(1)} ` +
      `direction at ${layerName(S.layer)}; stronger means further.`;
    box.appendChild(legend);
  }
  if (row != null) {
    for (const v of textViews) v.highlight([row]);
    box.querySelector(`[data-row="${row}"]`)?.scrollIntoView({ block: 'nearest' });
  }
}

function hoverRow(row) {
  S.highlighted = row == null ? [] : [row];
  map.highlight(S.highlighted);
}

// ---- map events -------------------------------------------------------------------------------------------------

function runOfRow(row) {
  if (S.mode === 'run') return row;
  const i = S.view?.index.get(row);
  return i == null ? null : S.view.runs[i];
}

async function onMapHover(row, at) {
  const tip = $('#tip');
  S.highlighted = row == null ? [] : [row];
  map.highlight(S.highlighted);
  for (const v of textViews) v.highlight(S.mode === 'token' && row != null ? [row] : []);
  if (row == null) { tip.hidden = true; return; }
  const run = runOfRow(row), r = S.runById.get(run);
  if (!r) { tip.hidden = true; return; }
  const place = (text) => {
    tip.textContent = text;
    tip.hidden = false;
    const w = tip.offsetWidth, hh = tip.offsetHeight;
    tip.style.left = `${Math.max(4, Math.min(at.x + 12, innerWidth - w - 4))}px`;
    tip.style.top = `${Math.max(4, Math.min(at.y + 12, innerHeight - hh - 4))}px`;
  };
  if (S.mode === 'run') return place(`run ${run} · ${setName(r.set)} · ${promptText(r)}`);
  const base = `run ${run} · ${setName(r.set)} · position ${row - r.first_row}`;
  place(base);
  try {
    const d = await runTokens(run, null);
    const t = d.tokens.find((x) => x.row === row);
    if (t && S.highlighted[0] === row) place(`“${t.text}” · ${base}`);
  } catch { /* the tooltip keeps the base text */ }
}

function onMapClick(row) {
  const run = runOfRow(row);
  if (run == null) return;
  selectRun(run, S.mode === 'token' ? row : null);
}

// ---- job progress -----------------------------------------------------------------------------------------------

let wasBusy = false;
async function pollJob() {
  let s;
  try { s = await api('api/job'); } catch { return; }
  const j = $('#job');
  if (s.stage) {
    j.textContent = `${s.stage}${s.total ? ` ${s.done}/${s.total}` : ''} · ${s.eid}`;
    j.className = 'job busy';
  } else {
    j.textContent = s.error ? `Last job failed: ${s.error}` : '';
    j.className = s.error ? 'job error' : 'job';
  }
  const busy = Boolean(s.stage);
  if (wasBusy && !busy) {
    await loadExperiments().catch(() => {});
    if (S.eid && (viewFailed || S.detail?.meta.status !== 'done' || !S.scores)) openExperiment(S.eid);
  }
  wasBusy = busy;
}

// ---- wiring -----------------------------------------------------------------------------------------------------

const map = createMap($('#map'), { onHover: onMapHover, onClick: onMapClick, onLasso: () => {} });

let textTimer = 0;
$('#layer').addEventListener('input', (e) => {
  const k = Number(e.target.value);
  if (k === S.layer && S.view?.layer === k) return;
  S.layer = k;
  $('#layer-name').textContent = `${layerName(k)} / ${nPoints() - 1}`;
  drawCurve();
  if (!S.detail || S.detail.meta.status !== 'done') return;
  loadView();
  clearTimeout(textTimer);
  if ((S.detail.sets || []).length === 2 && S.selected != null) textTimer = setTimeout(() => loadText(), 150);
});
$('#experiment').addEventListener('change', (e) => openExperiment(e.target.value));
$('#color-by').addEventListener('change', (e) => { S.colorBy = e.target.value; renderControls(); draw(); });
for (const m of ['token', 'run']) {
  $(`#mode-${m}`).addEventListener('click', () => {
    if (S.mode === m) return;
    S.mode = m;
    S.highlighted = [];
    renderControls();
    drawCurve();
    if (S.detail?.meta.status === 'done') loadView();
  });
}
for (const d of [2, 3]) {
  $(`#dim-${d}`).addEventListener('click', () => {
    S.dim = d;
    renderControls();
    map.setDim(d);
    renderReadout();
  });
}
new ResizeObserver(drawCurve).observe($('#curve'));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { draw(); drawCurve(); });

async function init() {
  try {
    S.info = await api('api/info');
  } catch (e) {
    showMessage(e.message);
    return;
  }
  $('#model').textContent = S.info.model;
  $('#layer').max = String(S.info.n_points - 1);
  $('#layer-name').textContent = `${layerName(0)} / ${S.info.n_points - 1}`;
  renderControls();
  await loadExperiments();
  const done = S.experiments.filter((e) => e.status === 'done');
  const first = done.length ? done[done.length - 1] : S.experiments[S.experiments.length - 1];
  if (first) await openExperiment(first.id);
  else showMessage('No experiments yet.');
  pollJob();
  setInterval(pollJob, 2000);
}
init();
