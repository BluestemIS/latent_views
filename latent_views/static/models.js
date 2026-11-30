// The Models tab: what the model that replayed this experiment's text does not group. For the map's layer, each stable
// cluster of this experiment with its best match in the replaying model, whether that model can read it apart, and a
// verdict; a depth strip over all layers. Model and user text is set with textContent only.
//
// createModels(ctx) -> {shown(), layerChanged(), experimentOpened()}. ctx carries S and helpers from app.js, and
// show(tabName), setLayer(k), setMarked(rows, text).

const $ = (s) => document.querySelector(s);
const note = (source, replay) => `Both models read exactly the same text: ${source}'s own answers. A cluster with no ` +
  `counterpart is something ${replay} does not group, even when given the same words.`;
const LAYER0 = 'Pick a layer above 0.';
const VERDICT = { new: 'new', readable: 'readable, not clustered', has: 'has it too', unscored: 'not scored' };
const VERDICT_HELP = {
  new: 'The other model neither clusters it (no cluster shares half its tokens) nor reads it apart (held out by prompt), while the source model\'s own probe does',
  readable: 'The other model has no such cluster, but its states do tell these tokens apart',
  has: 'The other model has a cluster that shares at least half of these tokens',
  unscored: 'The other model\'s readability of these tokens could not be measured, or the source model\'s own probe barely separates them',
};
// a token as shown: line breaks and tabs made visible, a token of spaces only too
const WS = { ' ': '␣', '\n': '↵', '\t': '⇥', '\r': '' };
const vis = (t) => {
  const s = String(t);
  if (s && !s.trim()) return [...s].map((c) => WS[c] ?? '␣').join('') || '␣';
  return s.replace(/\r?\n/g, '↵').replace(/\t/g, '⇥');
};
const pct = (x) => `${Math.round(100 * x)}%`;

export function createModels(ctx) {
  const { S, api, el } = ctx;
  const enc = (s) => encodeURIComponent(s);
  const R = { status: 'idle', msg: '', data: null, replays: [], replay: '' };
  let seq = 0, repSeq = 0, layerTimer = null;


  const modelName = () => R.replays.find((r) => r.id === R.replay)?.model ?? R.data?.replay_model ?? 'the other model';

  // ---- the replays -------------------------------------------------------------------------------------------------

  // done replays of the open experiment, newest first (the endpoint's order); the tab shows when there is one
  async function loadReplays() {
    const my = ++repSeq, eid = S.eid;
    let list;
    try {
      list = await api(`api/experiments/${enc(eid)}/replays`);
    } catch { return false; }
    if (my !== repSeq || eid !== S.eid) return false;
    R.replays = list.filter((r) => r.status === 'done');
    if (!R.replays.some((r) => r.id === R.replay)) {
      R.replay = R.replays[0]?.id ?? '';
      R.data = null; // the replay these results came from is gone
    }
    renderPicker();
    $('#tab-models').hidden = !R.replays.length;
    return true;
  }

  function renderPicker() {
    const sel = $('#mod-replay');
    sel.replaceChildren();
    for (const r of R.replays) {
      const o = el('option', null, `${r.model} (${r.id})`);
      o.value = r.id;
      sel.append(o);
    }
    sel.value = R.replay;
    sel.hidden = R.replays.length < 2;
    $('#mod-title').textContent = R.replay ? `Compared with ${modelName()} reading the same text` : '';
    $('#mod-note').textContent = R.replay ? note(S.detail?.spec?.model ?? 'the source model', modelName()) : '';
  }

  $('#mod-replay').addEventListener('change', (e) => {
    R.replay = e.target.value;
    R.data = null;
    renderPicker();
    fetchNow();
  });

  // ---- fetching ----------------------------------------------------------------------------------------------------

  function experimentOpened() {
    const done = S.detail?.meta?.status === 'done';
    ++seq;
    ++repSeq;
    clearTimeout(layerTimer);
    Object.assign(R, { status: 'idle', msg: '', data: null, replays: [], replay: '' });
    $('#tab-models').hidden = true; // until the replays are known
    renderPicker();
    render();
    if (done) loadReplays();
  }

  function layerChanged() {
    if (S.tab !== 'models') return;
    clearTimeout(layerTimer); // dragging the slider: one request when it settles
    layerTimer = setTimeout(fetchNow, 200);
  }

  async function shown() {
    clearTimeout(layerTimer);
    await loadReplays(); // a replay that finished since appears now
    fetchNow();
  }

  async function fetchNow() {
    const eid = S.eid, my = ++seq, layer = S.layer, replay = R.replay;
    if (!eid) return;
    if (!replay) { // the selected replay disappeared (deleted, or no longer done): no stale results
      Object.assign(R, { status: 'error', data: null, msg: 'The replay to compare with is no longer available.' });
      render();
      return;
    }
    if (layer < 1) {
      Object.assign(R, { status: 'layer0', data: null, msg: LAYER0 });
      render();
      return;
    }
    const { variant, k } = S.disc;
    const q = `replay=${enc(replay)}&layer=${layer}&variant=${enc(variant)}&k=${k}`;
    Object.assign(R, { status: 'loading', msg: 'Reading the other model…' });
    render();
    let d;
    try {
      d = await api(`api/experiments/${enc(eid)}/comparison?${q}`);
    } catch (e) {
      if (my !== seq || eid !== S.eid) return;
      Object.assign(R, { status: 'error', msg: e.message, data: null });
      render();
      return;
    }
    if (my !== seq || eid !== S.eid) return;
    Object.assign(R, { status: 'ok', msg: '', data: d });
    render();
  }

  // ---- drawing -----------------------------------------------------------------------------------------------------

  function renderStrip() {
    const d = R.data, box = $('#mod-strip');
    box.replaceChildren();
    $('#mod-strip-box').hidden = !d;
    if (!d) return;
    const top = Math.max(1, ...d.strip.map((s) => s.new + s.has));
    for (const s of d.strip) {
      const b = el('button', `strip-col${s.layer === d.layer ? ' cur' : ''}`);
      b.type = 'button';
      b.dataset.layer = s.layer;
      b.title = `L${s.layer}: ${s.new} new, ${s.has} also in ${modelName()}`;
      b.setAttribute('aria-label', b.title);
      const bar = el('span', 'strip-bar');
      const n = el('i', 'strip-new'), h = el('i', 'strip-has');
      n.style.height = `${(100 * s.new) / top}%`;
      h.style.height = `${(100 * s.has) / top}%`;
      bar.append(n, h);
      b.append(bar, el('span', 'strip-l', String(s.layer)));
      b.addEventListener('click', () => ctx.setLayer(s.layer));
      box.append(b);
    }
  }

  function matchText(c) {
    const m = c.match;
    if (!m) return 'no counterpart';
    const base = `${modelName()} cluster ${m.cluster} at L${m.layer}, ${pct(m.jaccard)} shared`;
    return m.jaccard >= 0.5 ? base : `closest: ${base}; no counterpart`;
  }

  function readText(c) {
    const r = c.readable;
    if (!r) return null; // a cluster the other model has: only the match is shown
    if (r.acc == null || c.verdict === 'unscored') return c.reason ?? r.reason ?? 'not scored';
    const at = `L${r.layer}, ${r.acc.toFixed(2)} held out (control ${r.control.toFixed(2)})`;
    return c.verdict === 'readable' ? `readable at ${at}` : `not readable: best at ${at}`;
  }

  function line(key, ...content) {
    const p = el('div', 'c-line');
    p.append(el('span', 'c-key', key), ...content);
    return p;
  }

  function item(c) {
    const li = el('li', `mod-cluster v-${c.verdict}`);
    li.dataset.id = c.id;
    const head = el('div', 'c-head');
    const v = el('span', `verdict verdict-${c.verdict}`, VERDICT[c.verdict]);
    v.title = VERDICT_HELP[c.verdict];
    head.append(el('b', null, `Cluster ${c.id}`), v);
    if (c.tag) head.append(el('span', `tag tag-${String(c.tag).replace(/\s+/g, '-')}`, c.tag));
    head.append(el('span', 'muted small', `${c.size} tokens`));
    li.append(head);
    const chips = el('div', 'chips');
    for (const [text, lift, n] of c.top_tokens || []) {
      const chip = el('span', 'chip');
      chip.append(el('span', 'tok', vis(text)), el('span', 'muted', ` ×${Number(lift).toFixed(1)} · ${n}`));
      chips.append(chip);
    }
    li.append(line('top tokens', chips));
    const ps = el('div', 'passages');
    for (const p of (c.passages || []).slice(0, 2)) {
      const div = el('div', 'passage mod-passage'), toks = el('span', 'toks');
      p.tokens.forEach((t, i) => {
        const s = el('span', p.hit[i] ? 'hit' : null, vis(t));
        if (i === p.at) s.classList.add('at');
        toks.append(s);
      });
      div.append(toks);
      ps.append(div);
    }
    li.append(line('passages', ps));
    li.append(line('best match', el('span', 'mod-match', matchText(c))));
    const rt = readText(c);
    if (rt) li.append(line('readability', el('span', 'mod-read', rt)));
    const sr = c.source_readable;
    if (sr && sr.acc != null) {
      li.append(line('source model', el('span', 'mod-src',
        `reads it at L${sr.layer}, ${sr.acc.toFixed(2)} held out (control ${sr.control.toFixed(2)})`)));
    }
    const acts = el('div', 'c-acts');
    const btn = el('button', 'secondary mini', 'Show on map');
    btn.type = 'button';
    const err = el('span', 'note small');
    btn.addEventListener('click', () => showOnMap(c, err));
    acts.append(btn, err);
    li.append(acts);
    return li;
  }

  async function showOnMap(c, err) {
    const layer = R.data.layer, { variant, k } = S.disc, eid = S.eid;
    err.textContent = '';
    let rows;
    try {
      const m = await api(`api/experiments/${enc(eid)}/discovery/members?layer=${layer}&variant=${enc(variant)}&k=${k}`);
      rows = m[String(c.id)] ?? [];
    } catch (e) {
      err.textContent = e.message;
      return;
    }
    if (eid !== S.eid) return;
    ctx.show('map');
    ctx.setLayer(layer);
    ctx.setMarked(rows, `cluster ${c.id} of L${layer} (${variant}, k ${k}), ${rows.length} tokens`);
  }

  function render() {
    const d = R.data, status = $('#mod-status'), list = $('#mod-list'), notes = $('#mod-notes');
    status.textContent = R.status === 'ok' ? '' : R.msg;
    list.replaceChildren();
    notes.replaceChildren();
    renderStrip();
    $('#mod-layer').textContent = d ? `at L${d.layer}` : '';
    S.modRows = d ? d.clusters.map((c) => `${c.id}:${c.verdict}`) : [];
    if (!d) return;
    for (const c of d.clusters) list.append(item(c));
    for (const n of d.notes || []) notes.append(el('li', 'small muted', n));
  }

  return { shown, layerChanged, experimentOpened };
}
