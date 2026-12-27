// The map page: state, wiring and the corner readout. Everything shown from the API that is model or user text is
// set with textContent.
import { createMap } from './map.js';
import { renderRun } from './text.js';
import { createForm, fmtBytes } from './form.js';
import { createTabs } from './tabs.js';
import { createSources } from './sources.js';
import { createSimilarity } from './similarity.js';
import { createAnomalies } from './anomalies.js';
import { createModels } from './models.js';

const $ = (s) => document.querySelector(s);
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

const METHOD = { diff_means: 'diff. of means', logistic: 'logistic' };
const VIEW_CACHE = 6;
const LABEL_COLORS = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#008080', '#f032e6', '#9a6324'];

const S = {
  info: null, experiments: [], eid: null, detail: null, runById: new Map(), labels: [],
  layer: 0, mode: 'token', projection: 'pca', dim: 3, colorBy: 'set', hidden: new Set(),
  view: null, scores: null, selected: null, pinned: null, highlighted: [], drawn: 0, sampleNo: new Map(),
  labelsOff: new Set(), pending: null, // label names left out of "color by: label"; the experiment a job is making
  tab: 'map', marked: [], markedWhat: '', // token rows shown on the map from the Discovery tab, and what they are
  disc: { variant: 'token', k: 8 }, // the discovery result the Discovery tab and "color by: cluster" use
  drawnColors: null, // {key, rows, rgb}: the colors last drawn (test hook)
  glides: 0, // times the map moved points from their old positions to a new layer's (test hook)
  umapJob: null, // the experiment a UMAP layout job was started for from this page
  positions: () => map.positions(), gliding: () => map.gliding(), // test hooks
};
let wantUmap = (() => { try { return localStorage.getItem('lv-projection') === 'umap'; } catch { return false; } })();
window.__lv = S; // test hook: projection, glides, positions(), gliding(), highlighted, layer, view, mode, dim, drawn, tab, marked, drawnColors, divergence

class ApiError extends Error {
  constructor(status, message, detail) { super(message); this.status = status; this.detail = detail; }
}

// GET path, or {method, body (sent as JSON)}; an error carries the server's sentences (detail, when a list)
async function api(path, { method = 'GET', body } = {}) {
  const init = body === undefined ? { method }
    : { method, body: JSON.stringify(body), headers: { 'content-type': 'application/json' } };
  const r = await fetch(path, init);
  if (r.ok) return r.json();
  let msg = `${r.status} ${r.statusText}`, detail;
  try {
    const d = (await r.json()).detail;
    if (Array.isArray(d)) detail = d.map(String);
    msg = Array.isArray(d) ? d.join(' ') : String(d ?? msg);
  } catch { /* not JSON */ }
  throw new ApiError(r.status, msg, detail);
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

// the sample number shown for a run: its index among the runs of the same set and prompt text (a set can list a
// prompt twice, as the discovery starter's topic seeds: its runs are samples 0..3, not 0, 1, 0, 1). Stored data keep
// their own sample ids.
const sampleNo = (run) => S.sampleNo.get(run.run) ?? run.sample;

function numberSamples(runs) {
  const out = new Map(), seen = new Map();
  for (const r of [...runs].sort((a, b) => a.run - b.run)) {
    const key = `${r.set}\u0000${promptText(r)}`;
    const n = seen.get(key) ?? 0;
    seen.set(key, n + 1);
    out.set(r.run, n);
  }
  return out;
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
    const o = el('option', e.status === 'done' ? null : 'dim',
      `${e.name} · ${e.type ?? '?'} · ${fmtBytes(e.bytes)}${e.status === 'done' ? '' : ` · ${e.status}`}`);
    o.value = e.id;
    if (e.error || e.status === 'interrupted') o.title = e.error ?? INTERRUPTED;
    sel.appendChild(o);
  }
  if (!S.experiments.length) {
    sel.appendChild(el('option', null, 'No experiments yet'));
    sel.disabled = true;
  } else {
    sel.disabled = false;
  }
  if (S.eid) sel.value = S.eid;
  if ($('#exp-dialog').open) renderExpRows();
}

// ---- the experiment list (status, size, errors; delete for the ones that did not finish) -------------------------

const INTERRUPTED = 'The server stopped while this was running; its data is partial.';
let jobEid = null; // the experiment the running job works on (it cannot be deleted)

function renderExpRows() {
  const ul = $('#exp-rows');
  ul.replaceChildren();
  if (!S.experiments.length) ul.appendChild(el('li', 'muted small', 'No experiments yet.'));
  for (const e of [...S.experiments].reverse()) {
    const li = el('li', `exp-row${e.status === 'done' ? '' : ' dim'}${e.id === S.eid ? ' current' : ''}`);
    li.dataset.id = e.id;
    const info = el('div', 'exp-info');
    info.append(el('b', null, e.name), el('div', 'muted small',
      `${e.type ?? '?'} · ${e.status} · ${fmtBytes(e.bytes)} · ${e.n_tokens.toLocaleString('en')} tokens` +
      `${e.created ? ` · ${e.created.replace('T', ' ')}` : ''}`));
    const error = e.error ?? (e.status === 'interrupted' ? INTERRUPTED : null);
    if (error) info.appendChild(el('div', 'note small', error));
    const acts = el('div', 'exp-acts');
    if (e.status !== 'corrupt' && e.id !== S.eid) {
      const open = el('button', 'secondary mini', 'Open');
      open.type = 'button';
      open.addEventListener('click', () => { $('#exp-dialog').close(); openExperiment(e.id); });
      acts.appendChild(open);
    }
    if (e.status !== 'running' && e.id !== jobEid) {
      acts.appendChild(confirmButton('Delete', 'Confirm', () => deleteExperiment(e.id)));
    }
    li.append(info, acts);
    ul.appendChild(li);
  }
}

// a button that asks once more: the first click turns it into `confirmText` for a few seconds
function confirmButton(text, confirmText, action, cls = 'secondary mini') {
  const b = el('button', cls, text);
  b.type = 'button';
  let armed = 0;
  b.addEventListener('click', () => {
    if (!armed) {
      b.textContent = confirmText;
      b.classList.add('armed');
      armed = setTimeout(() => { armed = 0; b.textContent = text; b.classList.remove('armed'); }, 4000);
      return;
    }
    clearTimeout(armed);
    armed = 0;
    b.disabled = true;
    action();
  });
  return b;
}

async function deleteExperiment(id) {
  $('#exp-note').textContent = '';
  try {
    await api(`api/experiments/${encodeURIComponent(id)}`, { method: 'DELETE' });
  } catch (e) {
    $('#exp-note').textContent = e.message;
    renderExpRows(); // its Delete button comes back
    return;
  }
  for (const k of [...views.keys()]) if (k.startsWith(`${id}:`)) views.delete(k);
  await loadExperiments().catch((e) => { $('#exp-note').textContent = e.message; });
  renderExpRows();
  if (id !== S.eid) return;
  const done = S.experiments.filter((e) => e.status === 'done');
  const next = done[done.length - 1] ?? S.experiments[S.experiments.length - 1];
  if (next) openExperiment(next.id);
  else location.reload(); // nothing left to show: start over on an empty page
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
    labels: [], labelsOff: new Set(), hidden: new Set(), mode: detail.spec.type === 'atlas' ? 'run' : 'token',
    marked: [], markedWhat: '' });
  S.runById = new Map(detail.runs.map((r) => [r.run, r]));
  umapErr = '';
  S.projection = wantUmap && umapUsable() ? 'umap' : 'pca';
  S.sampleNo = numberSamples(detail.runs);
  S.runStarts = detail.runs.map((r) => [r.first_row, r.run]).sort((a, b) => a[0] - b[0]);
  S.layer = Math.min(S.layer, nPoints() - 1);
  $('#experiment').value = eid;
  const slider = $('#layer');
  slider.max = String(nPoints() - 1);
  slider.value = String(S.layer);
  $('#layer-name').textContent = `${layerName(S.layer)} / ${nPoints() - 1}`;
  renderControls();
  renderReplay();
  renderSets();
  renderRuns();
  renderText();
  map.highlight([]);
  map.reset();
  sources.experimentOpened(); // first: it hides the Sources tab until it knows this experiment has results
  anomalies.experimentOpened(); // before tabs: it hides its tab for an experiment that is not done
  similarity.experimentOpened(); // before tabs: it hides its tab for an experiment that is not done
  models.experimentOpened(); // before tabs: it hides its tab until the experiment has a done replay
  tabs.experimentOpened();
  if (detail.meta.status !== 'done') {
    const why = detail.meta.error ? ` (${detail.meta.error})` : '';
    clearMap();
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
let viewSeq = 0, viewFailed = false, viewBusy = false, retried = false; // retried: the poll's one retry of a failure
async function loadView() {
  renderReadout();
  if (viewBusy) return;
  viewBusy = true;
  try {
    for (;;) {
      const seq = viewSeq, { eid, mode, layer, projection } = S;
      if (projection === 'umap' && !S.detail.umap?.[mode]) {  // nothing to show until the layout is computed
        S.view = null;
        clearMap();
        showMessage('');
        renderReadout();
        renderUmap();
        return;
      }
      const key = `${eid}:${mode}:${projection}:${layer}`;
      let v = views.get(key), err = null;
      if (!v) {
        try {
          v = await api(`api/experiments/${encodeURIComponent(eid)}/view?layer=${layer}&mode=${mode}`
            + (projection === 'umap' ? '&projection=umap' : ''));
          v.eid = eid;
          prepare(v);
          // not cached: a view requested before a labels change embeds the old label scores, and one served while
          // the GPU was busy lacks them (it is fetched again when the job ends)
          if (seq === viewSeq && !v.labels_pending) {
            views.set(key, v);
            while (views.size > VIEW_CACHE) views.delete(views.keys().next().value);
          }
        } catch (e) { err = e; }
      }
      if (seq !== viewSeq || eid !== S.eid || mode !== S.mode || layer !== S.layer || projection !== S.projection) {
        if (S.detail?.meta.status !== 'done') return;  // the experiment now shown has no map
        continue;  // S moved on while this was loading: fetch what it asks for now
      }
      if (err) {
        viewFailed = true;
        // a refetch of the view shown (after a label save) keeps its points: only its label scores are missing
        const shown = S.view && S.view.eid === eid && S.view.mode === mode && S.view.layer === layer
          && (S.view.projection ?? 'pca') === projection;
        if (!shown) {
          S.view = null;
          clearMap();
        }
        showMessage(err.message);
      } else {
        viewFailed = false;
        retried = false;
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

function clearMap() {
  map.setPoints({ coords: [], rows: [], regions: null }, [], null);
  S.drawn = 0;
  lastDraw = null;
}

// the map's last drawn view: the points glide only when the next one has the same rows (same experiment, mode and
// projection), at another layer
let lastDraw = null;

function prepare(v) {
  v.index = new Map(v.rows.map((r, i) => [r, i]));
  if (v.projection === 'umap') {  // the layout's own center and radius, shared by every layer of the experiment
    v.scale = 1 / v.scale;
    return;
  }
  const c = v.coords, n = v.rows.length, center = [0, 0, 0];
  for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) center[j] += c[3 * i + j] / n;
  let m = 0;
  for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) m = Math.max(m, Math.abs(c[3 * i + j] - center[j]));
  v.center = center;
  v.scale = m > 0 ? 1 / m : 1;
}

// per point r g b in 0..1
function pointColors(v, keep) {
  const grey = hexRgb(css('--muted'));
  const by = S.colorBy === 'position' && S.mode === 'run' ? 'set' : S.colorBy;
  const out = new Float32Array(3 * keep.length);
  const setRgb = (S.detail.sets || []).map((s) => hexRgb(s.color));
  let label = null, maxGen = 1;
  if (by === 'label') label = labelColors();
  const cluster = by === 'cluster' ? tabs.clusterColors() : null; // view row -> rgb, or null while loading
  if (by === 'position') for (const r of S.detail.runs) maxGen = Math.max(maxGen, r.n_generated);
  const early = hexRgb(css('--s1')), late = hexRgb(css('--s2'));
  keep.forEach((i, k) => {
    let c;
    if (by === 'label') {
      c = label.get(v.rows[i]) ?? grey;
    } else if (by === 'cluster') {
      c = cluster?.get(v.rows[i]) ?? grey;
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
    if (S.labelsOff.has(lab.name)) continue;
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
  const colors = pointColors(v, keep), rows = keep.map((i) => v.rows[i]);
  const kind = `${S.eid}:${S.mode}:${v.projection ?? 'pca'}`;
  const glide = lastDraw !== null && lastDraw.kind === kind && lastDraw.layer !== v.layer;
  const glided = map.setPoints({ coords, rows, regions, center: v.center, scale: v.scale },
    colors, S.mode === 'token' ? keep.map((i) => v.runs[i]) : null, { glide });
  if (glided) S.glides++;
  lastDraw = { kind, layer: v.layer };
  S.drawn = keep.length;
  const key = S.colorBy === 'cluster' ? `cluster:${S.disc.variant}:${S.disc.k}:${v.layer}` : S.colorBy;
  const ready = S.colorBy !== 'cluster' || tabs.clusterColors();
  S.drawnColors = { key: ready ? key : 'loading', rows, rgb: Array.from(colors) };
  refreshHighlight();
}

// the map's rings: the cluster marked from the Discovery tab (its runs, in run mode) and the hovered point
function refreshHighlight() {
  let marked = S.marked;
  if (S.mode === 'run' && marked.length) marked = [...new Set(marked.map(runOfTokenRow))];
  map.highlight(marked.length ? [...marked, ...S.highlighted] : S.highlighted);
}

function setMarked(rows, what) {
  S.marked = rows;
  S.markedWhat = rows.length ? what : '';
  refreshHighlight();
  renderReadout();
}

// the run holding token row `row` (a run's rows are contiguous; S.runStarts is sorted by first row)
function runOfTokenRow(row) {
  const a = S.runStarts;
  let lo = 0, hi = a.length - 1;
  if (hi < 0 || row < a[0][0]) return null;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (a[mid][0] <= row) lo = mid; else hi = mid - 1;
  }
  const r = S.runById.get(a[lo][1]);
  return row < r.first_row + r.n_rows ? r.run : null;
}

// ---- readout and separability curve -----------------------------------------------------------------------------

function scoreEntries(sc) {
  const names = (S.detail.sets || []).map((s) => s.name);
  if (names.length === 2 && sc[names[0]]) {
    const rest = Object.keys(sc).filter((k) => !names.includes(k));
    // the pair's finding is the condition, set 0 (the control's is its mirror image)
    return [[`${names[0]} vs ${names[1]}`, sc[names[0]], setColor(0), names[0]],
      ...rest.map((k) => [k, sc[k], null, null])];
  }
  return Object.entries(sc).map(([k, s]) => {
    const i = names.indexOf(k);
    return [k, s, i >= 0 ? setColor(i) : null, i >= 0 ? k : null];
  });
}

function fmtScore(s) {
  if (s.acc == null) return `not scored: ${s.reason ?? 'no score'}`;
  return `${s.acc.toFixed(2)} (${METHOD[s.method] ?? s.method}, control ${s.control.toFixed(2)})`;
}

// the readout box: open (every score) or folded (the best score and a count), so it does not cover the map when
// there are many sets. Until the viewer chooses, it folds itself when there are more than READOUT_ROWS scores; the
// choice is remembered in this browser.
const READOUT_ROWS = 4;
let readoutChoice = (() => { try { return localStorage.getItem('lv-readout'); } catch { return null; } })();
function setReadoutChoice(open) {
  readoutChoice = open ? 'open' : 'folded';
  try { localStorage.setItem('lv-readout', readoutChoice); } catch { /* private window: per page load only */ }
  renderReadout();
}

// set: the set this row is a finding of ("What produces this?"), or null for a label's row
function scoreLine(name, s, color, set = null) {
  const li = el('li');
  const i = el('i', 'sw');
  i.style.background = color ?? 'transparent';
  const nm = el('span', 'ro-name', `${name}: `);
  if (set != null && name.includes(' vs ')) nm.title = `The first set against the second: how well the layer tells them apart. "What produces this?" explains the first set (${set}).`;
  li.append(i, nm, el('span', s.acc == null ? 'muted' : null, fmtScore(s)));
  if (set != null) li.append(' ', sources.button({ kind: 'set', name: set }, 'link'));
  return li;
}

function renderReadout() {
  const r = $('#readout');
  r.replaceChildren();
  if (!S.detail || S.detail.meta.status !== 'done') return;
  const v = S.view && S.view.layer === S.layer && S.view.mode === S.mode ? S.view : null;
  // set scores from /scores; label scores from the view (its layer's are always there; /scores has only the layers
  // computed since the labels last changed)
  const all = S.scores?.[S.mode]?.[S.layer], sc = all || v ? { ...all, ...v?.scores } : null;
  const entries = sc ? scoreEntries(sc) : [];
  const open = readoutChoice ? readoutChoice === 'open' : entries.length <= READOUT_ROWS;
  r.classList.toggle('folded', !open);

  const head = el('div', 'ro-head');
  const pct = v ? `${Math.round(100 * v.var_ratio.slice(0, S.dim).reduce((a, b) => a + (b ?? 0), 0))}%` : '…';
  head.append(el('b', null, layerName(S.layer)),
    v?.projection === 'umap' ? ' · UMAP layout' : ` · PC1–${S.dim} explain ${pct}`);
  if (entries.length > 1) {
    const t = el('button', 'link ro-toggle', open ? 'fold' : `all ${entries.length}`);
    t.type = 'button';
    t.setAttribute('aria-expanded', String(open));
    t.title = open ? 'Show only the best score' : 'Show every score';
    t.addEventListener('click', () => setReadoutChoice(!open));
    head.append(' ', t);
  }
  r.appendChild(head);

  const sep = el('div', 'ro-sep');
  sep.title = 'Held-out balanced accuracy of a linear classifier in the full space, holding out whole prompts; ' +
    'the control is the same classifier trained on shuffled labels.';
  sep.appendChild(el('span', 'muted', 'separability'));
  if (!sc) {
    sep.append(' …');
  } else {
    const ul = el('ul');
    if (open) {
      for (const e of entries) ul.appendChild(scoreLine(...e));
    } else {
      // folded: the best scored entry (the map's honesty needs a number on screen), then how many are hidden
      const scored = entries.filter(([, s]) => s.acc != null);
      const best = scored.reduce((a, b) => (b[1].acc > a[1].acc ? b : a), scored[0] ?? entries[0]);
      if (best) {
        const li = scoreLine(...best);
        li.querySelector('.ro-name').textContent = `best, ${best[0]}: `;
        ul.appendChild(li);
      }
      if (entries.length > 1) ul.appendChild(el('li', 'muted', `+ ${entries.length - 1} more`));
    }
    sep.appendChild(ul);
    if (S.layer === 0 && entries.some((e) => e[3] != null)) {
      sep.appendChild(el('div', 'small muted', 'At layer 0 the only component is the embedding.'));
    }
  }
  if (v?.labels_pending && S.labels.length) {
    const note = el('div', 'small muted ro-pending', 'hand labels: scored when the running job finishes');
    note.title = v.labels_pending;
    sep.appendChild(note);
  }
  r.appendChild(sep);
  if (S.markedWhat) {
    const m = el('div', 'ro-marked');
    const clear = el('button', 'link', 'clear');
    clear.type = 'button';
    clear.addEventListener('click', () => setMarked([], ''));
    m.append(el('span', 'muted', 'ringed: '), S.markedWhat, ' ', clear);
    r.appendChild(m);
  }
}

let scoresSeq = 0; // bumped by a label save: scores requested before it carry the old labels' scores
async function loadScores() {
  const eid = S.eid, seq = ++scoresSeq;
  $('#curve-note').textContent = '';
  try {
    const sc = await api(`api/experiments/${encodeURIComponent(eid)}/scores`);
    if (eid !== S.eid || seq !== scoresSeq) return;
    S.scores = sc;
  } catch (e) {
    if (eid !== S.eid || seq !== scoresSeq) return;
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

// ---- UMAP -------------------------------------------------------------------------------------------------------

let umapSeen = false, umapIdle = 0, umapErr = ''; // the layout job started here: seen running, idle polls since
const UMAP_MIN = 16; // points a mode needs for a layout (as the server's)
const UMAP_INSTALL = 'UMAP needs cuML (the umap dependency group): run uv sync, then restart the server';

// UMAP can be shown when cuML is installed or the experiment already has a layout
const umapUsable = () => Boolean(S.info?.umap || (S.detail && Object.values(S.detail.umap || {}).some(Boolean)));

// points the mode has, from the experiment's runs (generated tokens only)
function modePoints() {
  const runs = S.detail?.runs || [];
  return S.mode === 'run' ? runs.filter((r) => r.n_generated > 0).length : runs.reduce((n, r) => n + r.n_generated, 0);
}

function renderUmap() {
  const usable = umapUsable(), on = S.projection === 'umap';
  const btn = $('#proj-umap');
  $('#proj-pca').setAttribute('aria-pressed', String(!on));
  btn.setAttribute('aria-pressed', String(on));
  btn.disabled = !usable;
  btn.title = usable ? 'UMAP: neighbours are real' : UMAP_INSTALL;
  $('#dim-2').title = on ? 'UMAP 1 × UMAP 2: pan and zoom' : 'PC1 × PC2: pan and zoom';
  $('#dim-3').title = on ? 'UMAP 1–3: drag to rotate' : 'PC1–3: drag to rotate';
  const done = S.detail?.meta.status === 'done';
  const missing = on && done && !S.detail.umap?.[S.mode];
  const few = missing && modePoints() < UMAP_MIN;
  const running = missing && S.umapJob === S.eid;
  const msg = $('#umap-msg'), compute = $('#umap-compute');
  msg.hidden = !(few || running || (umapErr && missing));
  msg.textContent = few ? `This mode has ${modePoints()} points: too few points for UMAP (it needs ${UMAP_MIN}).`
    : running ? 'Computing the UMAP layout…' : umapErr;
  compute.hidden = !missing || few;
  compute.disabled = running || jobBusy;
  $('#umap-note').hidden = !(on && done && S.detail.umap?.[S.mode]);
}

function setProjection(p) {
  if (S.projection === p) return;
  wantUmap = p === 'umap';
  try { localStorage.setItem('lv-projection', p); } catch { /* private window: per page load only */ }
  S.projection = p;
  S.highlighted = [];
  umapErr = '';
  renderUmap();
  if (S.detail?.meta.status === 'done') loadView();
}
$('#proj-pca').addEventListener('click', () => setProjection('pca'));
$('#proj-umap').addEventListener('click', () => { if (umapUsable()) setProjection('umap'); });
$('#umap-compute').addEventListener('click', async () => {
  umapErr = '';
  $('#umap-compute').disabled = true;
  try {
    await api(`api/experiments/${encodeURIComponent(S.eid)}/umap`, { method: 'POST' });
    S.umapJob = S.eid;
    pollJob();
  } catch (e) {
    umapErr = e.message;
  } finally {
    renderUmap();
  }
});

// a job on the experiment shown ended: it may have made its UMAP layouts (after a capture, a replay or the button)
async function jobEndedOn(eid, error) {
  if (S.umapJob === eid) {
    S.umapJob = null;
    umapSeen = false;
    umapIdle = 0;
    if (error) umapErr = `UMAP failed: ${error}`;
  }
  if (eid !== S.eid) { renderUmap(); return; }
  try {
    const detail = await api(`api/experiments/${encodeURIComponent(eid)}`);
    if (eid === S.eid) {
      const had = JSON.stringify(S.detail.umap);
      S.detail.umap = detail.umap;
      for (const k of [...views.keys()]) if (k.includes(':umap:')) views.delete(k);
      renderUmap();
      if (JSON.stringify(detail.umap) !== had && S.detail.meta.status === 'done') loadView();
    }
  } catch { renderUmap(); }
}

// ---- left panel -------------------------------------------------------------------------------------------------

function renderControls() {
  for (const m of ['token', 'run']) $(`#mode-${m}`).setAttribute('aria-pressed', String(S.mode === m));
  for (const d of [2, 3]) $(`#dim-${d}`).setAttribute('aria-pressed', String(S.dim === d));
  renderUmap();
  const pos = $('#color-by option[value=position]');
  pos.disabled = S.mode === 'run';
  if (S.mode === 'run' && S.colorBy === 'position') S.colorBy = 'set';
  const cl = $('#color-by option[value=cluster]'), { variant, k } = S.disc;
  const have = Boolean(S.detail?.discovery?.some((d) => d.variant === variant && d.k === k));
  cl.disabled = !have;
  cl.textContent = have ? `cluster (${variant}, k ${k})` : `cluster (discovery not run: ${variant}, k ${k})`;
  if (!have && S.colorBy === 'cluster') S.colorBy = 'set';
  $('#color-by').value = S.colorBy;
  $('#color-note').textContent = S.colorBy === 'position' ? 'blue: first generated token → orange: last'
    : S.colorBy === 'cluster' ? 'colors: the stable clusters at this layer (as in the Discovery tab); ' +
      `grey: not in a stable cluster, so not a finding.${tabs.clusterNote()}` : '';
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
    const cb = el('input');
    cb.type = 'checkbox';
    cb.checked = !S.labelsOff.has(lab.name);
    cb.title = 'Show this label when coloring by label';
    cb.setAttribute('aria-label', `Show label ${lab.name}`);
    cb.addEventListener('change', () => {
      if (cb.checked) S.labelsOff.delete(lab.name); else S.labelsOff.add(lab.name);
      if (S.colorBy === 'label') draw();
    });
    const sw = el('i', 'sw');
    sw.style.background = lab.color;
    const name = el('span', 'lname', lab.name);
    const n = lab.spans.reduce((a, [, s0, s1]) => a + s1 - s0 + 1, 0);
    const count = el('span', 'muted small', ` ${n} tokens`);
    const rename = el('button', 'link', 'rename');
    rename.type = 'button';
    rename.addEventListener('click', () => {
      const input = el('input', 'rename');
      input.type = 'text';
      input.value = lab.name;
      input.setAttribute('aria-label', `New name for label ${lab.name}`);
      name.replaceWith(input);
      input.focus();
      input.select();
      let done = false;
      const finish = (save) => {
        if (done) return;
        done = true;
        const v = input.value.trim();
        if (!save || !v || v === lab.name) return renderLabels();
        const wasOff = S.labelsOff.delete(lab.name);
        saveLabels(S.labels.map((l) => (l === lab ? { ...l, name: v } : l)))
          .then((ok) => { if (wasOff) S.labelsOff.add(ok ? v : lab.name); renderLabels(); });
      };
      input.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') finish(true);
        else if (e.key === 'Escape') finish(false);
      });
      input.addEventListener('blur', () => finish(true));
    });
    const del = confirmButton('delete', 'confirm',
      () => saveLabels(S.labels.filter((l) => l !== lab)).then((ok) => { if (!ok) renderLabels(); }), 'link');
    li.append(cb, sw, name, count, rename, del, sources.button({ kind: 'label', name: lab.name }, 'link'));
    ul.appendChild(li);
  }
}

// ---- labels: from a text selection or a lasso, saved with PUT (the server recomputes only the label scores) ------

// spans [run, start_pos, end_pos] of consecutive generated positions, from {run: [pos, ...]}
function toSpans(byRun) {
  const out = [];
  for (const [run, ps] of [...byRun].sort((a, b) => a[0] - b[0])) {
    const sorted = [...new Set(ps)].sort((a, b) => a - b);
    let s0 = sorted[0], prev = sorted[0];
    for (const p of sorted.slice(1)) {
      if (p !== prev + 1) { out.push([run, s0, prev]); s0 = p; }
      prev = p;
    }
    if (sorted.length) out.push([run, s0, prev]);
  }
  return out;
}

const firstGen = (r) => r.n_rows - r.n_generated; // a run's prompt tokens come first

// lassoed map rows: token rows (token mode) or runs (run mode) -> spans over generated tokens only
function spansOfRows(rows, runMode) {
  const byRun = new Map();
  const add = (run, p) => { if (!byRun.has(run)) byRun.set(run, []); byRun.get(run).push(p); };
  for (const x of rows) {
    if (runMode) {
      const r = S.runById.get(x);
      if (r) for (let p = firstGen(r); p < r.n_rows; p++) add(x, p);
      continue;
    }
    const r = S.runById.get(runOfTokenRow(x));
    if (!r) continue;
    const p = x - r.first_row;
    if (p >= firstGen(r) && p < r.n_rows) add(r.run, p);
  }
  return toSpans(byRun);
}

function mergeSpans(a, b) {
  const byRun = new Map();
  for (const [run, s0, s1] of [...a, ...b]) {
    if (!byRun.has(run)) byRun.set(run, []);
    for (let p = s0; p <= s1; p++) byRun.get(run).push(p);
  }
  return toSpans(byRun);
}

let labelSpans = [];
// prefill: {name, color} for a new label (e.g. a cluster's)
function openLabelDialog(spans, prefill = {}) {
  if (!spans.length) return;
  labelSpans = spans;
  const n = spans.reduce((a, [, s0, s1]) => a + s1 - s0 + 1, 0), runs = new Set(spans.map((x) => x[0])).size;
  $('#ld-what').textContent = `${n} token${n === 1 ? '' : 's'} in ${runs} run${runs === 1 ? '' : 's'}`;
  const sel = $('#ld-target');
  sel.replaceChildren(el('option', null, 'a new label'));
  sel.firstChild.value = '';
  S.labels.forEach((l, i) => {
    const o = el('option', null, l.name);
    o.value = String(i);
    sel.appendChild(o);
  });
  sel.value = '';
  $('#ld-new').hidden = false;
  $('#ld-name').value = prefill.name ?? '';
  const used = new Set(S.labels.map((l) => l.color.toLowerCase()));
  $('#ld-color').value = prefill.color
    ?? LABEL_COLORS.find((c) => !used.has(c)) ?? LABEL_COLORS[S.labels.length % LABEL_COLORS.length];
  $('#ld-error').textContent = '';
  $('#ld-save').disabled = false;
  $('#label-dialog').showModal();
  $('#ld-name').focus();
}

async function saveLabelDialog() {
  const target = $('#ld-target').value, err = $('#ld-error');
  let next;
  if (target === '') {
    const name = $('#ld-name').value.trim();
    if (!name) { err.textContent = 'The label needs a name.'; return; }
    if (S.labels.some((l) => l.name === name)) {
      err.textContent = `There is already a label '${name}': choose it under "Add to", or use another name.`;
      return;
    }
    next = [...S.labels, { name, color: $('#ld-color').value, spans: labelSpans }];
  } else {
    const i = Number(target);
    next = S.labels.map((l, k) => (k === i ? { ...l, spans: mergeSpans(l.spans, labelSpans) } : l));
  }
  $('#ld-save').disabled = true;
  if (await saveLabels(next, err)) {
    $('#label-dialog').close();
    getSelection()?.removeAllRanges();
  } else {
    $('#ld-save').disabled = false;
  }
}

// PUT the whole label list; on success the label scores are reloaded: the view shown stays drawn while its layer's
// label scores are fetched (the server keeps the geometry), and the set scores stay. Errors go to `note` (the left
// panel's by default). Returns whether it was saved.
async function saveLabels(next, note = $('#label-note')) {
  const eid = S.eid;
  note.textContent = '';
  let saved;
  try {
    saved = await api(`api/experiments/${encodeURIComponent(eid)}/labels`, { method: 'PUT', body: next });
  } catch (e) {
    note.textContent = e.message;
    return false;
  }
  if (eid !== S.eid) return true;
  S.labels = saved;
  const names = new Set(saved.map((l) => l.name));
  for (const n of [...S.labelsOff]) if (!names.has(n)) S.labelsOff.delete(n);
  renderLabels();
  tabs.labelsChanged();
  for (const k of [...views.keys()]) if (k.startsWith(`${eid}:`)) views.delete(k); // they carry old label scores
  ++viewSeq; // a view in flight carries the old labels' scores: it is fetched again
  const sets = new Set((S.detail.sets || []).map((s) => s.name));
  const setsOnly = (sc) => Object.fromEntries(Object.entries(sc ?? {}).filter(([k]) => sets.has(k)));
  if (S.scores) S.scores = Object.fromEntries(Object.entries(S.scores).map(([m, per]) => [m, per.map(setsOnly)]));
  if (S.view) S.view = { ...S.view, scores: setsOnly(S.view.scores) };
  draw(); // the points stay where they are; label colors change now, label scores when the view returns
  renderReadout();
  loadScores();
  loadView();
  return true;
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
        li.append(el('span', null, `sample ${sampleNo(r)}`), el('span', 'muted small', ` ${r.n_generated} tokens`));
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
  return (cands.find((o) => sampleNo(o) === sampleNo(r)) ?? cands[0])?.run ?? null;
}

function selectRun(run, row = null) {
  clearTimeout(textTimer); // a layer change's delayed re-render has no row: this load replaces it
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
    div.dataset.run = d.run;
    box.appendChild(div);
    const auto = i === 1 && d.run === otherCondition(S.selected);
    const title = `${i === 1 ? (auto ? 'Same prompt, other condition: ' : 'Pinned: ') : ''}${setName(r.set)} · ` +
      `${promptText(r)} · sample ${sampleNo(r)}`;
    return renderRun(div, d, {
      tint: two, colors: [setColor(0), setColor(1)], scale, title,
      onHover: (row) => hoverRow(row == null ? null : (S.mode === 'token' ? row : d.run)),
      onSelect: (r0, r1) => { // token rows of this run: positions from its first row, generated tokens only
        const lo = Math.max(r0 - r.first_row, firstGen(r)), hi = Math.min(r1 - r.first_row, r.n_rows - 1);
        if (lo <= hi) openLabelDialog([[d.run, lo, hi]]);
      },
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
  refreshHighlight();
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
  refreshHighlight();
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

// ---- replay -----------------------------------------------------------------------------------------------------

// "Replay through {model}": offered on a done experiment captured by another model (not itself a replay, no pools).
// The server checks the rest and answers with sentences when it cannot.
let replayFor = null;
function renderReplay() {
  const d = S.detail, btn = $('#replay');
  if (replayFor !== S.eid) { replayFor = S.eid; $('#replay-note').textContent = ''; }
  const ok = d && d.meta.status === 'done' && S.info && d.spec.model !== S.info.model && !d.spec.replay_of
    && !(d.spec.pool || []).length;
  btn.hidden = !ok;
  if (!ok) return;
  btn.textContent = `Replay through ${S.info.model}`;
  btn.disabled = jobBusy;
}
$('#replay').addEventListener('click', async () => {
  const btn = $('#replay'), note = $('#replay-note');
  note.textContent = '';
  btn.disabled = true;
  try {
    const { id } = await api(`api/experiments/${encodeURIComponent(S.eid)}/replay`, { method: 'POST' });
    S.pending = id;
    loadExperiments().catch(() => {});
    pollJob();
  } catch (e) {
    note.textContent = e.message;
  } finally {
    renderReplay();
  }
});

// ---- job progress -----------------------------------------------------------------------------------------------

let wasBusy = false, jobBusy = false, polling = false;
async function pollJob() {
  if (polling) return;
  polling = true;
  try { await pollOnce(); } finally { polling = false; }
}

async function pollOnce() {
  let s;
  try { s = await api('api/job'); } catch { return; }
  const text = $('#job-text'), bar = $('#job-bar');
  if (s.stage) {
    const name = S.experiments.find((e) => e.id === s.eid)?.name ?? s.eid;
    text.textContent = `${s.stage}${s.total ? ` ${s.done}/${s.total}` : ''} · ${name}`;
    $('#job').className = 'job busy';
    bar.hidden = false;
    if (s.total) { bar.max = s.total; bar.value = s.done; } else bar.removeAttribute('value');
  } else {
    text.textContent = s.error ? `Last job failed: ${s.error}` : '';
    $('#job').className = s.error ? 'job error' : 'job';
    bar.hidden = true;
  }
  const busy = Boolean(s.stage);
  const ranOn = jobEid; // the experiment the job running at the last poll was on
  jobBusy = busy;
  renderReplay();
  renderUmap();
  if (S.umapJob && busy) { umapSeen = true; umapIdle = 0; }
  // ended: seen running and now idle (or idle for 3 polls: it failed before the first poll saw it)
  if (S.umapJob && !busy && (umapSeen || ++umapIdle >= 3)) await jobEndedOn(S.umapJob, s.error);
  else if (!busy && wasBusy && ranOn === S.eid) await jobEndedOn(S.eid, null);
  if ((busy ? s.eid : null) !== jobEid) {
    jobEid = busy ? s.eid : null;
    if ($('#exp-dialog').open) renderExpRows();
  }
  form.jobChanged(busy);
  tabs.jobStatus(s);
  sources.jobStatus(s);
  anomalies.jobStatus(s);
  if (!busy && (wasBusy || S.pending)) {
    wasBusy = false;
    await loadExperiments().catch(() => {});
    const id = S.pending, row = S.experiments.find((e) => e.id === id);
    if (id && row?.status !== 'running') S.pending = null; // (a status read before the job started says idle)
    if (id && row?.status === 'done') return openExperiment(id);
    if (S.eid && (viewFailed || S.detail?.meta.status !== 'done' || !S.scores)) openExperiment(S.eid);
    else if (S.view?.labels_pending) loadView(); // the shown layer's label scores can be computed now
  } else if (!busy && S.view?.labels_pending && S.eid === S.view.eid) {
    loadView(); // a view served while another request held the GPU
  } else if (!busy && viewFailed && !retried && S.eid && S.detail?.meta.status === 'done') {
    retried = true; // once: a 409 can arrive after the poll saw the job end; other failures would just repeat
    openExperiment(S.eid);
  }
  wasBusy = busy;
}

// ---- wiring -----------------------------------------------------------------------------------------------------

const map = createMap($('#map'), { onHover: onMapHover, onClick: onMapClick,
  onLasso: (rows) => openLabelDialog(spansOfRows(rows, S.mode === 'run')) });
$('#lasso-mode').addEventListener('click', (e) => {
  const on = e.currentTarget.getAttribute('aria-pressed') !== 'true';
  e.currentTarget.setAttribute('aria-pressed', String(on));
  e.currentTarget.textContent = `Lasso mode: ${on ? 'on' : 'off'}`;
  map.setLassoMode(on);
});
const tabs = createTabs({
  S, api, el, svg, css, hexRgb, layerName, setName, setColor, promptText, sampleNo, runTokens, runOfTokenRow,
  spansOfRows,
  openLabelDialog, selectRun, draw, renderControls, setMarked, pollJob,
  sourcesButton: (body, cls) => sources.button(body, cls),
  sourcesShown: () => sources.shown(),
  similarityShown: () => similarity.shown(),
  anomaliesShown: () => anomalies.shown(),
  modelsShown: () => models.shown(),
  setLayer: (k) => setLayer(k),
  showMap: () => map.resize(),
});
const sources = createSources({
  S, api, el, svg, layerName, setName, promptText, runOfTokenRow, pollJob,
  show: (name) => tabs.show(name),
});
const similarity = createSimilarity({ S, api, el, css, hexRgb, layerName, sourcesButton: (body, cls) => sources.button(body, cls) });
const anomalies = createAnomalies({
  S, api, el, svg, layerName, selectRun, saveLabels, pollJob,
  sourcesButton: (body, cls) => sources.button(body, cls), show: (name) => tabs.show(name), setLayer: (k) => setLayer(k),
});
const models = createModels({ S, api, el, show: (name) => tabs.show(name), setLayer: (k) => setLayer(k), setMarked });
const form = createForm({
  api,
  context: () => ({ model: S.info?.model, experiments: S.experiments, busy: jobBusy }),
  onStarted: (id) => { S.pending = id; loadExperiments().catch(() => {}); pollJob(); },
});

$('#new-exp').addEventListener('click', () => form.open());
$('#exp-manage').addEventListener('click', async () => {
  $('#exp-note').textContent = '';
  await loadExperiments().catch((e) => { $('#exp-note').textContent = e.message; });
  renderExpRows();
  $('#exp-dialog').showModal();
});
$('#exp-close').addEventListener('click', () => $('#exp-dialog').close());
$('#ld-target').addEventListener('change', (e) => { $('#ld-new').hidden = e.target.value !== ''; });
$('#ld-cancel').addEventListener('click', () => $('#label-dialog').close());
$('#ld-save').addEventListener('click', saveLabelDialog);
$('#ld-name').addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); saveLabelDialog(); } });

let textTimer = 0;
// the layer shown on the map (and in the Discovery tab's list): from the slider, a divergence cell or a flow band
function setLayer(k) {
  if (k === S.layer && S.view?.layer === k) return;
  S.layer = k;
  if (S.marked.length) setMarked([], ''); // the ringed cluster belongs to the layer it was found at
  $('#layer').value = String(k);
  $('#layer-name').textContent = `${layerName(k)} / ${nPoints() - 1}`;
  drawCurve();
  tabs.layerChanged();
  sources.layerChanged();
  similarity.layerChanged();
  anomalies.layerChanged();
  models.layerChanged();
  if (!S.detail || S.detail.meta.status !== 'done') return;
  loadView();
  clearTimeout(textTimer);
  if ((S.detail.sets || []).length === 2 && S.selected != null) textTimer = setTimeout(() => loadText(), 150);
}
$('#layer').addEventListener('input', (e) => setLayer(Number(e.target.value)));
$('#experiment').addEventListener('change', (e) => openExperiment(e.target.value));
$('#color-by').addEventListener('change', (e) => { S.colorBy = e.target.value; renderControls(); draw(); });

for (const m of ['token', 'run']) {
  $(`#mode-${m}`).addEventListener('click', () => {
    if (S.mode === m) return;
    S.mode = m;
    S.highlighted = [];
    renderControls();
    renderReadout();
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
  setInterval(pollJob, 1000);
}
init();
