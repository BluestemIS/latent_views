// The Sources tab: which heads and MLPs write a finding (a set, a hand label or a stable discovery cluster at one
// layer). Direct contribution first (shares that add up to the finding's size F), ablation of the top components on
// demand, and the "What produces this?" buttons that open a finding here. Model and user text is set with textContent.
//
// createSources(ctx) -> {open(findingBody), jobStatus(status), experimentOpened(), shown(), layerChanged(),
//   button(findingBody, cls)}. ctx carries S and helpers from app.js, and show(name) from tabs.js.

const $ = (s) => document.querySelector(s);
const SHOWN = 40; // rows listed before "show all"
const MAX_TOP = 60;
const LAYER0 = 'At layer 0 the only component is the embedding.';
const STALE = 'the finding has changed since; run it again';
const KIND = { linear: 'linear head', full: 'full head', mlp: 'MLP', embedding: 'embedding' };
const TOOL = { linear: 'DeltaNet memory (port 8793)', full: 'head atlas (port 8796)', mlp: 'minimal pairs (port 8797)' };
const DISAGREE = 'Direct share and ablation effect differ by more than half of the larger (which is at least 3% of the ' +
  'finding): the component acts mostly through later components, or what it writes directly is undone later.';
const RUNNING = 'A sources job is running';

// a number as shown: 3 significant figures, no exponent for big ones
const num = (x) => (x == null || !Number.isFinite(x) ? '?' : Math.abs(x) >= 100 ? x.toFixed(0) : x.toPrecision(3));
// a fraction of the finding as a percentage (a true minus sign; one decimal below 10%)
function pct(x) {
  if (x == null || !Number.isFinite(x)) return '?';
  const v = 100 * x, s = Math.abs(v) < 10 ? Math.abs(v).toFixed(1) : Math.abs(v).toFixed(0);
  return `${v < 0 && Number(s) !== 0 ? '−' : ''}${s}%`;
}

export function createSources(ctx) {
  const { S, api, el, svg, layerName, setName, promptText } = ctx;
  const enc = (eid = S.eid) => encodeURIComponent(eid);
  // key/result: the result shown; body: the finding asked for; running: the job this page started
  // ({eid, key, what, top, since, seen}); saved: GET /sources for this experiment
  const R = { key: null, body: null, result: null, stale: false, status: 'idle', msg: '', running: null, saved: [],
    showAll: false, copied: new Map(), note: '' };
  let seq = 0, seenEid = null;

  const name = (f) => (f.kind === 'set' ? `set ${f.name}` : f.kind === 'label' ? `label ${f.name}`
    : `cluster ${f.cluster} (${f.variant}, k ${f.k})`);
  const fullName = (f) => `${name(f)} at ${layerName(f.layer)}`;
  // the POST body for a finding (from a result's finding dict or a button)
  const bodyOf = (f) => (f.kind === 'cluster'
    ? { kind: 'cluster', layer: f.layer, variant: f.variant, k: f.k, cluster: f.cluster }
    : { kind: f.kind, layer: f.layer, name: f.name });

  // ---- the "What produces this?" buttons ---------------------------------------------------------------------------

  // body without a layer follows the map's layer (sets and labels); a cluster's button has its own layer
  function button(body, cls = 'secondary mini') {
    const b = el('button', `${cls} src-open`, 'What produces this?');
    b.type = 'button';
    if (body.layer == null) b.classList.add('follow');
    else b.dataset.layer = String(body.layer);
    setLayerState(b, body.layer ?? S.layer);
    b.addEventListener('click', () => open({ ...body, layer: body.layer ?? S.layer }));
    return b;
  }

  // hidden at layer 0; disabled while a sources job this page started runs (a second one would be refused)
  function setLayerState(b, layer) {
    b.hidden = layer < 1;
    b.disabled = Boolean(R.running);
    b.title = layer < 1 ? LAYER0 : R.running ? RUNNING
      : 'Which heads and MLPs write this finding at this layer (opens the Sources tab)';
  }

  function syncButtons() {
    for (const b of document.querySelectorAll('.src-open')) {
      setLayerState(b, b.classList.contains('follow') ? S.layer : Number(b.dataset.layer));
    }
    for (const b of document.querySelectorAll('.src-again')) {
      b.disabled = Boolean(R.running);
      b.title = R.running ? RUNNING : '';
    }
  }

  function setRunning(run) {
    R.running = run;
    syncButtons();
  }

  function layerChanged() {
    for (const b of document.querySelectorAll('.src-open.follow')) setLayerState(b, S.layer);
  }

  // ---- opening a finding -------------------------------------------------------------------------------------------

  async function open(body) {
    if (R.running) return; // the buttons are disabled meanwhile
    const eid = S.eid, my = ++seq;
    // what was shown, restored if the server refuses to start a job (409: another job holds the GPU)
    const prev = { key: R.key, body: R.body, result: R.result, stale: R.stale, status: R.status, msg: R.msg,
      showAll: R.showAll, note: R.note, copied: new Map(R.copied) };
    Object.assign(R, { body, key: null, result: null, stale: false, status: 'loading', showAll: false, note: '',
      msg: `Looking up ${fullName(body)}…` });
    R.copied.clear();
    $('#tab-sources').hidden = false;
    ctx.show('sources');
    let r;
    try {
      r = await api(`api/experiments/${enc(eid)}/sources`, { method: 'POST', body });
    } catch (e) {
      if (my !== seq || eid !== S.eid) return;
      if (e.status === 409) {
        // refused (another job holds the GPU): the previous finding stays, with the refusal as its note
        Object.assign(R, prev);
        if (prev.status === 'ok' && prev.result) R.note = e.message;
        else Object.assign(R, { status: 'error', msg: e.message });
      } else {
        Object.assign(R, { status: 'error', msg: e.message });
      }
      render();
      return;
    }
    if (my !== seq || eid !== S.eid) return;
    R.key = r.key;
    if (r.cached) { loadResult(r.key, false); return; }
    setRunning({ eid, key: r.key, what: 'direct', since: Date.now(), seen: false });
    R.status = 'running';
    render();
    refreshSaved();
    ctx.pollJob();
  }

  async function loadResult(key, stale) {
    const eid = S.eid, my = seq;
    let res;
    try {
      res = await api(`api/experiments/${enc(eid)}/sources/${encodeURIComponent(key)}`);
    } catch (e) {
      if (my !== seq || eid !== S.eid) return;
      Object.assign(R, { status: 'error', msg: e.message });
      render();
      return;
    }
    if (my !== seq || eid !== S.eid) return;
    Object.assign(R, { key, result: res, stale, status: 'ok', msg: '', body: R.body ?? bodyOf(res.finding) });
    $('#src-saved-box').open = false;
    render();
    refreshSaved();
  }

  function viewSaved(entry) {
    ++seq;
    Object.assign(R, { body: bodyOf(entry.finding), key: entry.key, result: null, status: 'loading', showAll: false,
      note: '', msg: `Loading ${fullName(entry.finding)}…` });
    R.copied.clear();
    render();
    loadResult(entry.key, entry.stale);
  }

  // ---- jobs --------------------------------------------------------------------------------------------------------

  // each poll: when the sources job this page started ends, show its result (or its error)
  function jobStatus(s) {
    const run = R.running;
    if (s.stage === 'sources') {
      seenEid = s.eid;
      if (run && run.eid === s.eid) run.seen = true;
      return;
    }
    const ended = seenEid;
    seenEid = null;
    if (run && !run.seen && Date.now() - run.since < 1500) return; // (a status read before the job started)
    if (!run) {
      if (ended != null && ended === S.eid) refreshSaved(); // a job started elsewhere
      return;
    }
    setRunning(null);
    if (run.eid !== S.eid) return;
    refreshSaved();
    if (run.key !== R.key) return;
    if (s.error) {
      if (run.what === 'direct') Object.assign(R, { status: 'error', msg: s.error });
      else R.note = s.error;
      render();
      return;
    }
    loadResult(run.key, false);
  }

  async function ablate() {
    const top = Number($('#src-top').value);
    if (!Number.isInteger(top) || top < 1 || top > MAX_TOP) {
      R.note = `Choose 1 to ${MAX_TOP} components.`;
      render();
      return;
    }
    const eid = S.eid, key = R.key, b = $('#src-ablate');
    b.disabled = true;
    R.note = '';
    try {
      await api(`api/experiments/${enc(eid)}/sources/${encodeURIComponent(key)}/ablate`, { method: 'POST', body: { top } });
    } catch (e) {
      R.note = e.message;
      render();
      return;
    }
    setRunning({ eid, key, what: 'ablate', top, since: Date.now(), seen: false });
    render();
    ctx.pollJob();
  }

  // ---- the experiment's saved results ------------------------------------------------------------------------------

  async function refreshSaved() {
    const eid = S.eid;
    if (!eid || S.detail?.meta?.status !== 'done') return;
    let list;
    try { list = await api(`api/experiments/${enc(eid)}/sources`); } catch { return; }
    if (eid !== S.eid) return;
    R.saved = list;
    if (list.length) $('#tab-sources').hidden = false;
    renderSaved();
    if (S.tab === 'sources' && R.status === 'idle') render();
  }

  function renderSaved() {
    const box = $('#src-saved-box'), ul = $('#src-saved');
    ul.replaceChildren();
    box.hidden = !R.saved.length;
    $('#src-saved-n').textContent = `(${R.saved.length})`;
    for (const e of R.saved) {
      const li = el('li', `src-saved${e.stale ? ' stale' : ''}${e.key === R.key ? ' current' : ''}`);
      const view = el('button', 'link', fullName(e.finding));
      view.type = 'button';
      view.title = 'Show this result';
      view.addEventListener('click', () => viewSaved(e));
      li.append(view, el('span', 'muted small', e.has_ablation ? ' · direct and ablation' : ' · direct'));
      if (e.stale) {
        li.append(el('span', 'small', ` · ${STALE}`));
        const again = el('button', 'link src-again', 'run again');
        again.type = 'button';
        again.disabled = Boolean(R.running);
        if (R.running) again.title = RUNNING;
        again.addEventListener('click', () => open(bodyOf(e.finding)));
        li.append(' ', again);
      }
      ul.appendChild(li);
    }
  }

  function experimentOpened() {
    ++seq;
    Object.assign(R, { key: null, body: null, result: null, stale: false, status: 'idle', msg: '', saved: [],
      showAll: false, note: '' });
    R.copied.clear();
    $('#tab-sources').hidden = true; // until a finding is opened here or results exist
    $('#src-saved-box').open = true;
    renderSaved();
    refreshSaved();
  }

  // ---- rendering ---------------------------------------------------------------------------------------------------

  function shown() { render(); }

  function render() {
    if (S.tab !== 'sources') return;
    const run = R.running && R.running.eid === S.eid && R.running.key === R.key ? R.running : null;
    const status = $('#src-status');
    status.textContent = {
      idle: 'Choose a finding: “What produces this?” on a set in the map\'s readout, on a hand label in the left ' +
        'panel, or on a stable cluster in the Discovery tab. Findings start at L1: at layer 0 the only component is ' +
        'the embedding.',
      loading: R.msg,
      running: R.body ? `Measuring the direct contribution to ${fullName(R.body)}; its progress is in the top bar. ` +
        'The result shows here when it is done.' : '',
      error: R.msg,
      ok: '',
    }[R.status] ?? '';
    status.className = `small${R.status === 'error' ? ' note' : ''}`;
    renderSaved();
    const res = R.status === 'ok' ? R.result : null;
    $('#src-body').hidden = !res;
    if (!res) return;
    renderHead(res);
    const warn = $('#src-warning');
    warn.textContent = res.warning || '';
    warn.hidden = !res.warning;
    drawDepth(res);
    renderAblateControls(res, run);
    renderList(res);
  }

  function line(cls, ...parts) {
    const p = el('p', cls);
    p.append(...parts);
    return p;
  }

  function renderHead(res) {
    const head = $('#src-head'), f = res.finding;
    head.replaceChildren();
    head.className = R.stale ? 'stale' : '';
    head.append(el('h2', 'src-title', `What produces ${name(f)} at ${layerName(res.layer)}`));
    if (R.stale) {
      const again = el('button', 'secondary mini src-again', 'Run again');
      again.type = 'button';
      again.disabled = Boolean(R.running);
      if (R.running) again.title = RUNNING;
      again.addEventListener('click', () => open(bodyOf(f)));
      head.append(line('note small', `This result is stale: ${STALE}. `, again));
    }
    const F = el('b', null, `F = ${num(res.F)}`);
    F.title = 'The finding\'s size: the members\' mean state minus the average generated token\'s, along the ' +
      'direction between them, at this layer.';
    let runs;
    if (res.sampled) {
      runs = `sampled ${res.runs_used} of ${res.runs_total} runs: measured on ${res.runs_members} member runs and a ` +
        `baseline of ${res.runs_baseline} runs (the whole finding: F_all = ${num(res.F_all)})`;
    } else {
      runs = `all ${res.runs_total ?? res.runs_used} runs (${res.runs_members} with members)`;
    }
    head.append(line('small', F, ` · ${layerName(res.layer)} · ${runs}`));
    const r = res.rounding ?? 0, rr = 100 * r < 0.1 ? '<0.1%' : `${(100 * r).toFixed(1)}%`;
    const acc = el('b', null, `accounts for ${Math.round(100 * res.sum_shares / res.F)}% of the finding (rounding ${rr})`);
    acc.title = 'The direct shares of the embedding and of every head and MLP before this layer add up to F; the ' +
      'difference is bf16 rounding in the replay.';
    head.append(line('small', 'Direct shares of all components: ', acc));
    if (res.ablation_top) {
      const skipped = (res.ablation_skipped || []).includes('embed') ? ' The embedding is not ablated.' : '';
      const others = res.ablation_other_runs ? ` and in ${res.ablation_other_runs} runs without members` : '';
      const net = res.ablation_nonmembers_used ? `, net of how much the other tokens move (in those runs${others})` : '';
      head.append(line('small', `Ablation: the top ${res.ablation_top} components by direct share, each replaced by ` +
        `its mean over the baseline tokens, on ${res.ablation_runs} member runs (where the finding measures ` +
        `${num(res.F_clean)})${net}.${skipped}`));
      if (res.ablation_warning) head.append(line('note small src-abl-warning', res.ablation_warning));
    }
  }

  // per decoder layer (the last at the top, the embedding at the bottom): attention and MLP shares as fractions of F,
  // positive parts stacked to the right of the zero line and negative parts to the left
  function drawDepth(res) {
    const box = $('#src-depth');
    box.replaceChildren();
    const F = res.F;
    const emb = (res.components || []).find((c) => c.kind === 'embedding');
    const rows = [...res.by_layer].reverse().map((b) => ({ label: `L${b.layer}`, cls: 'depth-layer', layer: b.layer,
      parts: [[b.attn / F, 'src-attn', 'attention'], [b.mlp / F, 'src-mlp', 'MLP']] }));
    if (emb) rows.push({ label: 'emb', cls: 'depth-emb', parts: [[emb.share / F, 'src-emb', 'embedding']] });
    const W = Math.max(220, box.clientWidth || box.parentElement.clientWidth || 300);
    const n = rows.length, rh = Math.max(6, Math.min(18, Math.floor(420 / Math.max(1, n))));
    const lw = 40, top = 4, H = top + n * rh + 18, pw = W - lw - 10, zero = lw + pw / 2;
    let max = 1e-9;
    for (const r of rows) {
      const pos = r.parts.reduce((a, [v]) => a + Math.max(0, v), 0);
      const neg = r.parts.reduce((a, [v]) => a + Math.max(0, -v), 0);
      max = Math.max(max, pos, neg);
    }
    const k = pw / 2 / max;
    box.setAttribute('viewBox', `0 0 ${W} ${H}`);
    box.setAttribute('height', String(H));
    const step = Math.max(1, Math.ceil(12 / rh));
    rows.forEach((r, i) => {
      const y = top + i * rh;
      const g = svg('g', { class: r.cls });
      if (r.layer != null) g.setAttribute('data-layer', r.layer);
      g.appendChild(svg('rect', { x: 0, y, width: W, height: rh, class: 'depth-hit' }));
      let right = zero, left = zero;
      for (const [v, cls] of r.parts) {
        if (!v) continue;
        const w = Math.abs(v) * k;
        const x = v > 0 ? right : left - w;
        if (v > 0) right += w; else left -= w;
        g.appendChild(svg('rect', { x, y: y + 1, width: Math.max(0.5, w), height: Math.max(1, rh - 2), class: cls }));
      }
      const title = svg('title', {});
      title.textContent = `${r.layer != null ? layerName(r.layer) : 'embedding'}: ` +
        r.parts.map(([v, , what]) => `${what} ${pct(v)}`).join(', ') + ' of the finding';
      g.appendChild(title);
      if (i % step === 0 || i === n - 1) {
        const t = svg('text', { x: lw - 6, y: y + rh / 2, 'text-anchor': 'end', 'dominant-baseline': 'middle',
          class: 'depth-name' });
        t.textContent = r.label;
        g.appendChild(t);
      }
      box.appendChild(g);
    });
    box.appendChild(svg('line', { x1: zero, x2: zero, y1: top, y2: top + n * rh, class: 'depth-zero' }));
    const yb = top + n * rh + 13;
    for (const [x, text, anchor] of [[lw, `−${pct(max)}`, 'start'], [zero, '0', 'middle'], [W - 10, pct(max), 'end']]) {
      const t = svg('text', { x, y: yb, 'text-anchor': anchor, class: 'depth-axis' });
      t.textContent = text;
      box.appendChild(t);
    }
  }

  function renderAblateControls(res, run) {
    const b = $('#src-ablate'), input = $('#src-top');
    const n = Math.max(1, Math.min(MAX_TOP, Math.round(Number(input.value)) || 20));
    b.textContent = `Test the top ${n} by ablation`;
    b.disabled = Boolean(R.running);
    const note = $('#src-ablate-note');
    if (run?.what === 'ablate') {
      note.className = 'muted small';
      note.textContent = `Ablating the top ${run.top}; its progress is in the top bar.`;
    } else if (R.running) {
      note.className = 'muted small';
      note.textContent = 'Another job is running; wait for it to finish.';
    } else {
      note.className = 'note small';
      note.textContent = R.note;
    }
  }

  // a bar for a fraction of F: zero in the middle of the track, positive to the right
  function bar(v, max, cls) {
    const track = el('span', `src-bar ${cls}`);
    const fill = el('span', `fill${v < 0 ? ' neg' : ''}`);
    const w = Math.min(50, (50 * Math.abs(v)) / max);
    fill.style.width = `${w}%`;
    fill.style[v < 0 ? 'right' : 'left'] = '50%';
    track.appendChild(fill);
    track.setAttribute('aria-hidden', 'true');
    return track;
  }

  function renderList(res) {
    const ul = $('#src-list'), comps = res.components || [];
    ul.replaceChildren();
    const shownComps = R.showAll ? comps : comps.slice(0, SHOWN);
    let max = 1e-9;
    for (const c of comps) max = Math.max(max, Math.abs(c.frac), Math.abs(c.ablation?.frac ?? 0));
    const skipped = new Set(res.ablation_skipped || []);
    shownComps.forEach((c, i) => {
      const li = el('li', `src-row${c.ablation?.disagree ? ' dis' : ''}`);
      li.dataset.key = c.key;
      const top = el('div', 'src-top');
      top.append(el('span', 'muted small src-rank', `${i + 1}`), el('b', 'src-key', c.key),
        el('span', 'muted small', KIND[c.kind] ?? c.kind));
      if (c.atlas) {
        const a = el('span', 'src-atlas small', c.atlas);
        a.title = 'Its label in the llm_tools head atlas';
        top.appendChild(a);
      }
      li.appendChild(top);
      const bars = el('div', 'src-bars');
      const d = el('span', 'src-dir');
      d.title = `Direct share: ${num(c.share)} of F = ${num(res.F)}`;
      d.append(el('span', 'muted small src-lab', 'direct'), bar(c.frac, max, 'dir'), el('span', 'src-pct', pct(c.frac)));
      bars.appendChild(d);
      if (c.ablation) {
        const a = el('span', 'src-abl tested');
        const ab = c.ablation;
        a.title = `Ablation effect: ${num(ab.effect)} of the finding's ${num(res.F_clean)} on the tested runs` +
          (ab.baseline_shift != null ? ` (the members moved ${num(ab.member_shift)}, the other tokens ` +
            `${num(ab.baseline_shift)})` : '');
        a.append(el('span', 'muted small src-lab', 'ablation'), bar(c.ablation.frac, max, 'abl'),
          el('span', 'src-pct', pct(c.ablation.frac)));
        bars.appendChild(a);
        if (c.ablation.disagree) {
          const flag = el('span', 'src-flag small', 'direct ≠ ablation');
          flag.title = DISAGREE;
          bars.appendChild(flag);
        }
      } else {
        const why = c.kind === 'embedding' && skipped.has(c.key) ? 'not tested (the embedding is not ablated)'
          : 'not tested';
        const a = el('span', 'src-abl');
        a.append(el('span', 'muted small src-lab', 'ablation'), el('span', 'muted small', why));
        bars.appendChild(a);
      }
      li.appendChild(bars);
      if (TOOL[c.kind]) {
        const acts = el('div', 'src-acts');
        const look = el('button', 'link', 'Look closer in llm_tools');
        look.type = 'button';
        look.title = `Copies the component and a member run's prompt, for the ${TOOL[c.kind]}`;
        const out = el('span', 'src-copied small');
        const had = R.copied.get(c.key);
        if (had) out.textContent = had;
        look.addEventListener('click', () => lookCloser(c, out));
        acts.append(look, out);
        li.appendChild(acts);
      }
      ul.appendChild(li);
    });
    const all = $('#src-all');
    all.hidden = comps.length <= SHOWN;
    all.textContent = R.showAll ? `show the top ${SHOWN}` : `show all ${comps.length}`;
  }

  // the prompt of one member run of the finding shown
  async function memberPrompt(f) {
    const runs = S.detail?.runs || [];
    let run = null;
    if (f.kind === 'set') run = runs.find((r) => setName(r.set) === f.name)?.run ?? null;
    else if (f.kind === 'label') {
      // a label edited since this result was computed is another finding: do not name a passage from its new spans
      if (R.stale) return null;
      run = S.labels.find((l) => l.name === f.name)?.spans?.[0]?.[0] ?? null;
    }
    else {
      const m = await api(`api/experiments/${enc()}/discovery/members?variant=${encodeURIComponent(f.variant)}` +
        `&k=${f.k}&layer=${f.layer}`);
      const row = (m[String(f.cluster)] || [])[0];
      run = row == null ? null : ctx.runOfTokenRow(row);
    }
    const r = run == null ? null : S.runById.get(run);
    return r ? promptText(r) : null;
  }

  async function lookCloser(c, out) {
    const f = R.result?.finding;
    if (!f) return;
    let prompt;
    try { prompt = await memberPrompt(f); } catch (e) { out.textContent = e.message; return; }
    const text = `${c.key} — ${TOOL[c.kind]}: ${prompt ?? (R.stale ? '(the finding was edited since this result; run it again for a passage)' : '(no member run found)')}`;
    let copied = false;
    try { await navigator.clipboard.writeText(text); copied = true; } catch { /* no clipboard: shown to copy by hand */ }
    const shownText = copied ? `Copied: ${text}` : `Copy this (the clipboard is not available here): ${text}`;
    R.copied.set(c.key, shownText);
    out.textContent = shownText;
  }

  // ---- wiring ------------------------------------------------------------------------------------------------------

  $('#src-ablate').addEventListener('click', ablate);
  $('#src-top').addEventListener('input', () => {
    const n = Math.round(Number($('#src-top').value));
    if (n >= 1 && n <= MAX_TOP) $('#src-ablate').textContent = `Test the top ${n} by ablation`;
  });
  $('#src-all').addEventListener('click', () => { R.showAll = !R.showAll; render(); });
  new ResizeObserver(() => { if (S.tab === 'sources' && R.status === 'ok' && R.result) drawDepth(R.result); })
    .observe($('#src-depth').parentElement);

  return { open, jobStatus, experimentOpened, shown, layerChanged, button };
}
