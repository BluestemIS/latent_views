// The text pane: one run's prompt and generation as token spans. Generated tokens carry data-row (their token row,
// the same id the map uses in token mode) and data-pos (their position in the run); prompt tokens are shown dimmed
// and are not on the map. Selecting generated text calls onSelect with the first and last row selected.

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

// renderRun(el, run, {tint, onHover(row), onSelect(rowStart, rowEnd), colors: [A, B], scale, title}) ->
//   {highlight(rows)}
// run: the /runs/{run} response. tint: color each generated token between colors[0] (positive projection, toward
// set A) and colors[1] (toward set B), alpha by |proj| / scale (scale defaults to the run's largest |proj|).
export function renderRun(el, run, { tint = false, onHover = () => {}, onSelect = () => {}, colors = [], scale = 0,
  title = '' } = {}) {
  el.replaceChildren();
  if (title) {
    const h = document.createElement('h4');
    h.textContent = title;
    el.appendChild(h);
  }
  const p = document.createElement('p');
  p.className = 'toks';
  const gen = run.tokens.filter((t) => !t.is_prompt);
  const s = scale || Math.max(1e-9, ...gen.map((t) => Math.abs(t.proj ?? 0)));
  const [a, b] = colors.map(rgb);
  const spans = new Map();
  for (const t of run.tokens) {
    const span = document.createElement('span');
    span.textContent = t.text;
    if (t.is_prompt) {
      span.className = 'prompt';
    } else {
      span.className = 'tok';
      span.dataset.row = t.row;
      span.dataset.pos = t.pos;
      const prob = t.prob == null ? '' : `, p ${t.prob.toFixed(2)}`;
      span.title = `position ${t.pos}${prob}${t.proj == null ? '' : `, projection ${t.proj.toFixed(2)}`}`;
      if (tint && t.proj != null && a && b) {
        const [r, g, bl] = t.proj >= 0 ? a : b;
        span.style.backgroundColor = `rgba(${r}, ${g}, ${bl}, ${(0.6 * Math.min(1, Math.abs(t.proj) / s)).toFixed(3)})`;
      }
      spans.set(t.row, span);
    }
    p.appendChild(span);
  }
  el.appendChild(p);

  p.addEventListener('mouseover', (e) => {
    const t = e.target.closest('[data-row]');
    if (t) onHover(Number(t.dataset.row));
  });
  p.addEventListener('mouseleave', () => onHover(null));
  p.addEventListener('mouseup', () => {
    const sel = getSelection();
    if (!sel || sel.isCollapsed || !p.contains(sel.anchorNode) || !p.contains(sel.focusNode)) return;
    const ends = [sel.anchorNode, sel.focusNode].map((n) => (n.nodeType === 1 ? n : n.parentElement).closest('[data-row]'));
    if (ends.some((x) => !x)) return;
    const [r0, r1] = ends.map((x) => Number(x.dataset.row)).sort((x, y) => x - y);
    onSelect(r0, r1);
  });

  let lit = [];
  return {
    highlight(rows) {
      for (const x of lit) x.classList.remove('hl');
      lit = (rows || []).map((r) => spans.get(r)).filter(Boolean);
      for (const x of lit) x.classList.add('hl');
    },
  };
}
