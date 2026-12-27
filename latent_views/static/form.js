// The new-experiment form, a modal dialog. The form's fields are the spec it sends (ExperimentSpec); the estimate is
// the server's (POST api/estimate, debounced), and Start is enabled only when the latest estimate of the form as it
// stands says ok and no job is running. Every text from the user or a starter is set as a value or with textContent.

const $ = (s) => document.querySelector(s);
const PALETTE = ['#e6194b', '#3cb44b', '#4363d8', '#f58231', '#911eb4', '#46f0f0', '#f032e6', '#bcf60c', '#008080',
  '#9a6324', '#ffe119', '#808080'];
// the color of set i: the palette for the first 12, then hues a golden angle apart (as experiments.set_color)
function setColor(i) {
  if (i < PALETTE.length) return PALETTE[i];
  const h = (i * 137.508) % 360 / 360, l = 0.45, sat = 0.65;
  const q = l < 0.5 ? l * (1 + sat) : l + sat - l * sat, p = 2 * l - q;
  const ch = (t) => {
    t = ((t % 1) + 1) % 1;
    const v = t < 1 / 6 ? p + (q - p) * 6 * t : t < 1 / 2 ? q : t < 2 / 3 ? p + (q - p) * (2 / 3 - t) * 6 : p;
    return Math.round(255 * v).toString(16).padStart(2, '0');
  };
  return `#${ch(h + 1 / 3)}${ch(h)}${ch(h - 1 / 3)}`;
}
const DEBOUNCE_MS = 250;

export function fmtBytes(n) {
  if (n == null || !Number.isFinite(n)) return '?';
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(1)} GB`;
}

// one prompt per line: a line break inside a prompt is written \n, a backslash \\ (as in the package's data files)
const enc = (p) => String(p).replace(/\\/g, '\\\\').replace(/\n/g, '\\n');
const dec = (line) => line.replace(/\\([n\\])/g, (_, c) => (c === 'n' ? '\n' : c));
// one final empty line (a trailing newline) is not a prompt; any other empty line is, and is reported
const lines = (ta) => {
  const ls = ta.value.replace(/\r/g, '').split('\n');
  if (ls[ls.length - 1] === '') ls.pop();
  return ls.map(dec);
};
const expand = (template, item) => template.split('{item}').join(item);

function node(tag, attrs = {}, text = null) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === 'class') e.className = v;
    else e.setAttribute(k, v);
  }
  if (text != null) e.textContent = text;
  return e;
}

function field(labelText, input, cls) {
  const l = node('label', cls ? { class: cls } : {});
  l.append(labelText, input);
  return l;
}

// an atlas set's template and items from its prompts (the template that gives every prompt from its item), or
// '{item}' with the prompts as items
function atlasParts(s) {
  const items = (s.items ?? []).map((x) => x ?? '');
  if (items.length && items.length === s.prompts.length && items[0]) {
    const p0 = s.prompts[0], item0 = items[0];
    let pos = p0.indexOf(item0);
    while (pos !== -1) {
      const template = p0.slice(0, pos) + '{item}' + p0.slice(pos + item0.length);
      if (s.prompts.every((p, i) => p === expand(template, items[i]))) return { template, items };
      pos = p0.indexOf(item0, pos + 1);
    }
  }
  return { template: '{item}', items: [...s.prompts] };
}

// createForm({api(path, opts), context() -> {model, experiments, busy}, onStarted(id)}) -> {open(), jobChanged(busy)}
export function createForm({ api, context, onStarted }) {
  const dlg = $('#form'), setsBox = $('#f-sets'), start = $('#f-start');
  let starters = null, startersError = null, timer = 0, seq = 0, lastOk = false;

  function setEditor(s, i, type) {
    const fs = node('fieldset', { class: 'set' });
    fs.appendChild(node('legend', {}, `Set ${i + 1}`));
    const head = node('div', { class: 'grid' });
    const name = node('input', { class: 's-name', type: 'text', autocomplete: 'off' });
    name.value = s.name ?? '';
    const color = node('input', { class: 's-color', type: 'color' });
    color.value = s.color ?? setColor(i);
    const kind = node('select', { class: 's-kind' });
    for (const [v, t] of [['chat', 'chat (system + user turn)'], ['raw', 'raw text (no chat template)']]) {
      const o = node('option', { value: v }, t);
      kind.appendChild(o);
    }
    kind.value = s.kind ?? 'chat';
    const remove = node('button', { type: 'button', class: 'secondary mini' }, 'Remove set');
    remove.addEventListener('click', () => {
      fs.remove();
      [...setsBox.children].forEach((f, k) => { f.querySelector('legend').textContent = `Set ${k + 1}`; });
      schedule();
    });
    head.append(field('Name ', name), field('Color ', color), field('Kind ', kind), remove);
    const system = node('textarea', { class: 's-system', rows: '2' });
    system.value = s.system ?? '';
    const sysField = field('System prompt ', system, 'wide');
    const syncKind = () => { system.disabled = kind.value === 'raw'; };
    kind.addEventListener('change', syncKind);
    syncKind();
    fs.append(head, sysField);
    if (type === 'atlas') {
      const { template, items } = atlasParts(s);
      const t = node('input', { class: 'template', type: 'text', autocomplete: 'off' });
      t.value = template;
      const ta = node('textarea', { class: 'items', rows: '4' });
      ta.value = items.map(enc).join('\n');
      fs.append(field('Template ({item} is replaced by each item) ', t, 'wide'),
        field(`Items, one per line `, ta, 'wide'));
    } else {
      const ta = node('textarea', { class: 'prompts', rows: '5' });
      ta.value = (s.prompts ?? []).map(enc).join('\n');
      fs.append(field('Prompts, one per line ', ta, 'wide'));
    }
    return fs;
  }

  function renderPool(type, chosen) {
    const box = $('#f-pool');
    box.replaceChildren();
    $('#f-pool-box').hidden = type !== 'discovery';
    const { model, experiments } = context();
    const done = experiments.filter((e) => e.status === 'done' && e.model === model);
    if (!done.length) box.appendChild(node('p', { class: 'muted small' }, 'No done experiments on this model yet.'));
    for (const e of [...done].reverse()) {
      const cb = node('input', { type: 'checkbox', value: e.id });
      cb.checked = chosen.includes(e.id);
      const l = node('label', { class: 'check' });
      l.append(cb, node('span', {}, e.name), node('span', { class: 'muted small' }, ` ${e.type} · ${fmtBytes(e.bytes)}`));
      box.appendChild(l);
    }
  }

  function load(spec) {
    $('#f-type').value = spec.type;
    $('#f-name').value = spec.name ?? '';
    setsBox.replaceChildren(...spec.sets.map((s, i) => setEditor(s, i, spec.type)));
    $('#f-samples').value = String(spec.samples ?? 1);
    $('#f-max').value = String(spec.max_new_tokens ?? 64);
    $('#f-temp').value = String(spec.temperature ?? 0.7);
    $('#f-seed').value = String(spec.seed ?? 0);
    renderPool(spec.type, spec.pool ?? []);
    schedule();
  }

  const num = (id) => {
    const v = $(id).value.trim();
    return v === '' ? null : Number(v);
  };

  // (spec, client-side error sentences)
  function read() {
    const type = $('#f-type').value, errs = [];
    const sets = [...setsBox.children].map((fs) => {
      const name = fs.querySelector('.s-name').value, kind = fs.querySelector('.s-kind').value;
      const system = fs.querySelector('.s-system').value;
      const s = { name, color: fs.querySelector('.s-color').value, kind, system: kind === 'chat' && system ? system : null };
      if (type === 'atlas') {
        const template = fs.querySelector('.template').value, items = lines(fs.querySelector('.items'));
        if (!template.includes('{item}')) errs.push(`Set '${name}': the template needs {item} where each item goes.`);
        s.prompts = items.map((x) => expand(template, x));
        s.items = items;
      } else {
        s.prompts = lines(fs.querySelector('.prompts'));
        s.items = null;
      }
      return s;
    });
    const pool = type === 'discovery' ? [...document.querySelectorAll('#f-pool input:checked')].map((c) => c.value) : [];
    return [{ name: $('#f-name').value, type, model: context().model, sets, samples: num('#f-samples'),
      max_new_tokens: num('#f-max'), temperature: num('#f-temp'), seed: num('#f-seed'), pool }, errs];
  }

  function showErrors(list) {
    const ul = $('#f-errors');
    ul.replaceChildren(...[...(startersError ? [startersError] : []), ...list].map((t) => node('li', {}, t)));
  }

  function syncStart() {
    start.disabled = !lastOk || context().busy;
    start.title = context().busy ? 'A job is running; Start is available when it finishes.' : '';
  }

  function schedule() {
    const s = ++seq;
    lastOk = false;
    syncStart();
    $('#f-estimate').textContent = 'Estimating…';
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const [spec, errs] = read();
      let r;
      try {
        r = await api('api/estimate', { method: 'POST', body: spec });
      } catch (e) {
        if (s !== seq) return;
        $('#f-estimate').textContent = '';
        showErrors([e.message]);
        return;
      }
      if (s !== seq) return;
      $('#f-estimate').textContent = `About ${r.tokens.toLocaleString('en')} tokens · ${fmtBytes(r.bytes)} of ` +
        `states · ${fmtBytes(r.free_bytes)} free (10 GB is kept in reserve)`;
      showErrors([...errs, ...r.errors]);
      lastOk = r.ok && !errs.length;
      syncStart();
    }, DEBOUNCE_MS);
  }

  function changeType() {
    const [spec] = read();
    spec.type = $('#f-type').value;
    load(spec);
  }

  const blank = () => ({ name: '', type: 'behavior', model: context().model, samples: 1, max_new_tokens: 64,
    temperature: 0.7, seed: 0, pool: [], sets: [{ name: 'A', color: PALETTE[0], prompts: [] },
      { name: 'B', color: PALETTE[2], prompts: [] }] });

  async function open() {
    $('#f-title').textContent = `New experiment on ${context().model}`;
    if (!starters) {
      try {
        starters = await api('api/starters');
        const sel = $('#f-starter');
        for (const [k, s] of Object.entries(starters)) sel.appendChild(node('option', { value: k }, `${k}: ${s.name}`));
        startersError = null;
      } catch (e) {
        starters = null;
        startersError = `The starters could not be loaded: ${e.message}`;
      }
    }
    if (!setsBox.children.length) load(blank());
    else renderPool($('#f-type').value, read()[0].pool);
    if (!dlg.open) dlg.showModal();
    schedule();
  }

  $('#f-starter').addEventListener('change', (e) => {
    const s = starters?.[e.target.value];
    load(s ? structuredClone(s) : blank());
  });
  $('#f-type').addEventListener('change', changeType);
  $('#f-add-set').addEventListener('click', () => {
    const n = setsBox.children.length;
    setsBox.appendChild(setEditor({ name: `set ${n + 1}`, color: setColor(n), prompts: [], items: [] },
      n, $('#f-type').value));
    schedule();
  });
  dlg.addEventListener('input', (e) => { if (e.target.id !== 'f-starter' && e.target.id !== 'f-type') schedule(); });
  $('#f-cancel').addEventListener('click', () => dlg.close());
  start.addEventListener('click', async () => {
    const [spec] = read();
    start.disabled = true;
    try {
      const { id } = await api('api/experiments', { method: 'POST', body: spec });
      dlg.close();
      onStarted(id);
    } catch (e) {
      showErrors(e.detail ?? [e.message]);
      syncStart();
    }
  });

  let busy = null;
  return {
    open,
    jobChanged(b) {
      if (b === busy) return;
      busy = b;
      if (dlg.open) syncStart();
    },
  };
}
