// The map: one THREE.Points for every point of a view, one THREE.LineSegments for all run paths (token mode), a
// highlight layer, and for atlas experiments each set's name at its centroid with faint links to its 3 nearest sets.
// 3D: perspective camera and orbit controls. 2D: orthographic camera, pan and zoom, no rotation.
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

const PICK_PX = 6;

function sprite(draw) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  draw(c.getContext('2d'));
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
const disc = () => sprite((g) => { g.fillStyle = '#fff'; g.beginPath(); g.arc(32, 32, 30, 0, 2 * Math.PI); g.fill(); });
const ring = () => sprite((g) => {
  g.strokeStyle = '#fff'; g.lineWidth = 9; g.beginPath(); g.arc(32, 32, 26, 0, 2 * Math.PI); g.stroke();
});

function cssColor(el, name) {
  return getComputedStyle(el).getPropertyValue(name).trim() || '#888';
}

// Shift-drag draws a lasso, as does any drag (mouse, finger or pen) while lasso mode is on: on release, onLasso gets
// the rows of the points inside the polygon (as projected now).
// createMap(el, {onHover(row, {x, y}), onClick(row), onLasso(rows)}) ->
//   {setPoints(view, colors, runsOf, {glide}) -> whether a glide started, setDim(2|3), highlight(rows), resize(),
//    reset(), setLassoMode(on), positions(), gliding()}
// view: {coords (x y z per point), rows (one per point), regions ({set: {centroid, nearest}} or null),
//        center ([3]) and scale (normalisation shared by every filtering of one view; computed when absent)}
// colors: r g b (0..1) per point. runsOf: run id per point (consecutive points of one run are joined), or null.
// glide: the points move from where they are to the new view's positions over GLIDE_MS (only when the points' rows
// are the same list as the ones shown, and not under prefers-reduced-motion: reduce); otherwise they are placed.
const GLIDE_MS = 300;
export function createMap(el, { onHover = () => {}, onClick = () => {}, onLasso = () => {} } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  renderer.setClearColor(0x000000, 0);
  el.appendChild(renderer.domElement);
  const overlay = document.createElement('div');
  overlay.className = 'map-labels';
  el.appendChild(overlay);

  const scene = new THREE.Scene();
  const persp = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
  const ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, -100, 100);
  const orbit = new OrbitControls(persp, renderer.domElement);
  const flat = new OrbitControls(ortho, renderer.domElement);
  flat.enableRotate = false;
  flat.mouseButtons = { LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
  flat.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_PAN };
  flat.zoomToCursor = true;
  for (const c of [orbit, flat]) c.addEventListener('change', () => render());

  const pointsGeo = new THREE.BufferGeometry();
  const pointsMat = new THREE.PointsMaterial({ size: 6, sizeAttenuation: false, vertexColors: true, map: disc(),
    alphaTest: 0.5 });
  const points = new THREE.Points(pointsGeo, pointsMat);
  const linesGeo = new THREE.BufferGeometry();
  const lines = new THREE.LineSegments(linesGeo,
    new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.35, depthWrite: false }));
  const hlGeo = new THREE.BufferGeometry();
  const hlMat = new THREE.PointsMaterial({ size: 16, sizeAttenuation: false, map: ring(), transparent: true,
    depthTest: false, color: cssColor(el, '--ink') });
  const hl = new THREE.Points(hlGeo, hlMat);
  hl.renderOrder = 2;
  const linksGeo = new THREE.BufferGeometry();
  const links = new THREE.LineSegments(linksGeo,
    new THREE.LineBasicMaterial({ color: cssColor(el, '--muted'), transparent: true, opacity: 0.3, depthWrite: false }));
  points.frustumCulled = false; // positions move while gliding
  lines.frustumCulled = false;
  scene.add(lines, points, links, hl);

  let dim = 3, pos = new Float32Array(0), rows = [], index = new Map(), lit = [], centroids = [];
  let segAt = []; // index of the point ending each line segment, to follow the points while they glide
  let glideRun = null; // {from, to, t0} while points glide
  let raw = null; // the view as last given, kept to rebuild positions when the dimension changes

  const camera = () => (dim === 3 ? persp : ortho);
  const controls = () => (dim === 3 ? orbit : flat);

  function reset() {
    persp.position.set(0, 0, 3.4);
    persp.up.set(0, 1, 0);
    persp.lookAt(0, 0, 0);
    orbit.target.set(0, 0, 0);
    ortho.position.set(0, 0, 10);
    ortho.zoom = 1;
    ortho.updateProjectionMatrix();
    flat.target.set(0, 0, 0);
    orbit.update();
    flat.update();
    render();
  }

  function setDim(d) {
    dim = d === 2 ? 2 : 3;
    orbit.enabled = dim === 3;
    flat.enabled = dim === 2;
    if (raw) build();
    reset();
  }

  function normalise(view) {
    const c = view.coords, n = c.length / 3;
    let center = view.center, scale = view.scale;
    if (!center) {
      center = [0, 0, 0];
      for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) center[j] += c[3 * i + j] / n;
    }
    if (!scale) {
      let m = 0;
      for (let i = 0; i < n; i++) for (let j = 0; j < 3; j++) m = Math.max(m, Math.abs(c[3 * i + j] - center[j]));
      scale = m > 0 ? 1 / m : 1;
    }
    return { center, scale };
  }

  function build(glide = false) {
    const { view, runsOf } = raw;
    const { center, scale } = normalise(view);
    const prevPos = pos, prevRows = rows;
    const n = view.rows.length;
    const colors = new Float32Array(3 * n), tmp = new THREE.Color();
    for (let i = 0; i < n; i++) {  // sRGB in, linear for the renderer
      tmp.setRGB(raw.colors[3 * i], raw.colors[3 * i + 1], raw.colors[3 * i + 2], THREE.SRGBColorSpace);
      colors[3 * i] = tmp.r; colors[3 * i + 1] = tmp.g; colors[3 * i + 2] = tmp.b;
    }
    pos = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      pos[3 * i] = (view.coords[3 * i] - center[0]) * scale;
      pos[3 * i + 1] = (view.coords[3 * i + 1] - center[1]) * scale;
      pos[3 * i + 2] = dim === 3 ? (view.coords[3 * i + 2] - center[2]) * scale : 0;
    }
    glideRun = null;
    const sameRows = glide && prevPos.length === pos.length && prevRows.length === view.rows.length
      && prevRows.every((r, i) => r === view.rows[i]);
    let target = null;
    if (sameRows && !reducedMotion()) { target = pos; pos = Float32Array.from(prevPos); }
    pointsGeo.dispose(); // release previous WebGL VBOs before binding new BufferAttributes
    pointsGeo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    pointsGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    pointsGeo.computeBoundingSphere();
    pointsMat.size = n > 20000 ? 3 : n > 2000 ? 4 : runsOf ? 6 : 8;

    segAt = [];
    if (runsOf) for (let i = 1; i < n; i++) if (runsOf[i] === runsOf[i - 1]) segAt.push(i);
    const segs = segAt.length;
    const lp = new Float32Array(6 * segs), lc = new Float32Array(6 * segs);
    segAt.forEach((i, s) => {
      lp.set(pos.subarray(3 * (i - 1), 3 * i + 3), 6 * s);
      lc.set(colors.subarray(3 * (i - 1), 3 * i + 3), 6 * s);
    });
    linesGeo.dispose();
    linesGeo.setAttribute('position', new THREE.BufferAttribute(lp, 3));
    linesGeo.setAttribute('color', new THREE.BufferAttribute(lc, 3));
    linesGeo.computeBoundingSphere();

    overlay.replaceChildren();
    centroids = [];
    const reg = view.regions || {};
    const at = {};
    for (const [name, r] of Object.entries(reg)) {
      const c = r.centroid;
      at[name] = new THREE.Vector3((c[0] - center[0]) * scale, (c[1] - center[1]) * scale,
        dim === 3 ? (c[2] - center[2]) * scale : 0);
      const div = document.createElement('div');
      div.className = 'centroid';
      div.textContent = name;
      if (r.color) div.style.color = r.color;
      overlay.appendChild(div);
      centroids.push({ div, p: at[name] });
    }
    const pairs = new Set(), lk = [];
    for (const [name, r] of Object.entries(reg)) {
      for (const [other] of r.nearest || []) {
        const key = [name, other].sort().join('\u0000');
        if (!at[other] || pairs.has(key)) continue;
        pairs.add(key);
        lk.push(...at[name].toArray(), ...at[other].toArray());
      }
    }
    linksGeo.dispose();
    linksGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(lk), 3));
    linksGeo.computeBoundingSphere();

    rows = view.rows;
    index = new Map();
    for (let i = 0; i < n; i++) index.set(rows[i], i);
    highlight(lit);
    if (target) startGlide(prevPos, target);
    return Boolean(target);
  }

  const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ease = (t) => t * t * (3 - 2 * t);

  function startGlide(from, to) {
    glideRun = { from, to, t0: performance.now() };
    requestAnimationFrame(glideStep);
  }
  function glideStep(now) {
    const g = glideRun;
    if (!g) return;
    const t = Math.min(1, (now - g.t0) / GLIDE_MS), e = ease(t);
    for (let i = 0; i < pos.length; i++) pos[i] = t >= 1 ? g.to[i] : g.from[i] + (g.to[i] - g.from[i]) * e;
    pointsGeo.attributes.position.needsUpdate = true;
    const lp = linesGeo.attributes.position;
    segAt.forEach((i, s) => lp.array.set(pos.subarray(3 * (i - 1), 3 * i + 3), 6 * s));
    lp.needsUpdate = true;
    if (t >= 1) glideRun = null;
    highlight(lit);
    if (glideRun) requestAnimationFrame(glideStep);
  }

  function setPoints(view, colors, runsOf, { glide = false } = {}) {
    raw = { view, colors, runsOf };
    const glided = build(glide);
    render();
    return glided;
  }

  function highlight(rs) {
    lit = rs || [];
    const p = [];
    for (const r of lit) {
      const i = index.get(r);
      if (i !== undefined) p.push(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]);
    }
    hlGeo.dispose();
    hlGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(p), 3));
    hlGeo.computeBoundingSphere();
    render();
  }

  let pending = false;
  function render() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(draw);
  }
  function draw() {
    pending = false;
    hlMat.color.set(cssColor(el, '--ink'));
    renderer.render(scene, camera());
    const w = el.clientWidth, h = el.clientHeight, v = new THREE.Vector3();
    for (const { div, p } of centroids) {
      v.copy(p).project(camera());
      const off = v.z > 1 || v.z < -1;
      div.hidden = off;
      div.style.transform = `translate(${((v.x + 1) / 2) * w}px, ${((1 - v.y) / 2) * h}px) translate(-50%, -50%)`;
    }
  }

  function resize() {
    const w = Math.max(1, el.clientWidth), h = Math.max(1, el.clientHeight);
    renderer.setSize(w, h);
    persp.aspect = w / h;
    persp.updateProjectionMatrix();
    const a = w / h, half = 1.25;
    Object.assign(ortho, { left: -half * Math.max(a, 1), right: half * Math.max(a, 1),
      top: half / Math.min(a, 1), bottom: -half / Math.min(a, 1) });
    ortho.updateProjectionMatrix();
    render();
  }

  // canvas-pixel position of point i (or null when it is outside the view volume)
  function screen(i, cam, w, h, v) {
    v.set(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]).project(cam);
    if (v.z > 1 || v.z < -1) return null;
    return [((v.x + 1) / 2) * w, ((1 - v.y) / 2) * h];
  }

  // the index of the point nearest to (x, y) in canvas pixels, within PICK_PX, or -1
  function pick(x, y) {
    const cam = camera(), w = el.clientWidth, h = el.clientHeight, v = new THREE.Vector3();
    cam.updateMatrixWorld();
    let best = -1, bd = PICK_PX * PICK_PX;
    for (let i = 0; i < rows.length; i++) {
      const p = screen(i, cam, w, h, v);
      if (!p) continue;
      const dx = p[0] - x, dy = p[1] - y, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; best = i; }
    }
    return best;
  }

  // rows of the points whose projection falls inside polygon poly ([[x, y], ...] in canvas pixels)
  function inside(poly) {
    const cam = camera(), w = el.clientWidth, h = el.clientHeight, v = new THREE.Vector3(), out = [];
    cam.updateMatrixWorld();
    for (let i = 0; i < rows.length; i++) {
      const p = screen(i, cam, w, h, v);
      if (!p) continue;
      let ins = false;
      for (let a = 0, b = poly.length - 1; a < poly.length; b = a++) {
        const [xa, ya] = poly[a], [xb, yb] = poly[b];
        if ((ya > p[1]) !== (yb > p[1]) && p[0] < ((xb - xa) * (p[1] - ya)) / (yb - ya) + xa) ins = !ins;
      }
      if (ins) out.push(rows[i]);
    }
    return out;
  }

  // the lasso: captured on the container before the orbit controls see the pointer
  const lassoSvg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  lassoSvg.classList.add('lasso');
  lassoSvg.setAttribute('aria-hidden', 'true');
  const lassoLine = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
  lassoSvg.appendChild(lassoLine);
  el.appendChild(lassoSvg);
  let lasso = null, lassoMode = false;
  const local = (e) => {
    const r = renderer.domElement.getBoundingClientRect();
    return [e.clientX - r.left, e.clientY - r.top];
  };
  el.addEventListener('pointerdown', (e) => {
    if (!(e.shiftKey || lassoMode) || e.button !== 0 || !e.isPrimary) return;
    e.stopPropagation();
    e.preventDefault();
    lasso = { id: e.pointerId, pts: [local(e)] };
    try { el.setPointerCapture(e.pointerId); } catch { /* a pointer the browser does not track: no capture */ }
    lassoSvg.style.display = 'block';
    lassoLine.setAttribute('points', '');
  }, true);
  el.addEventListener('pointermove', (e) => {
    if (!lasso || e.pointerId !== lasso.id) return;
    e.stopPropagation();
    lasso.pts.push(local(e));
    lassoLine.setAttribute('points', lasso.pts.map((p) => p.join(',')).join(' '));
  }, true);
  const endLasso = (e) => {
    if (!lasso || e.pointerId !== lasso.id) return;
    e.stopPropagation();
    const { pts } = lasso;
    lasso = null;
    lassoSvg.style.display = 'none';
    try { if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId); } catch { /* see above */ }
    if (e.type === 'pointerup' && pts.length >= 3) {
      const sel = inside(pts);
      if (sel.length) onLasso(sel);
    }
  };
  el.addEventListener('pointerup', endLasso, true);
  el.addEventListener('pointercancel', endLasso, true);

  const canvas = renderer.domElement;
  let hovered = -1, queued = null, down = null;
  canvas.addEventListener('pointermove', (e) => {
    if (e.buttons) return;
    const first = queued === null;
    queued = e;
    if (!first) return;
    requestAnimationFrame(() => {
      const ev = queued;
      queued = null;
      const r = canvas.getBoundingClientRect();
      const i = pick(ev.clientX - r.left, ev.clientY - r.top);
      if (i !== hovered) {
        hovered = i;
        onHover(i < 0 ? null : rows[i], { x: ev.clientX, y: ev.clientY });
      }
    });
  });
  canvas.addEventListener('pointerleave', () => {
    if (hovered >= 0) { hovered = -1; onHover(null, null); }
  });
  canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY }; });
  canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down.x, e.clientY - down.y) > 4) return;
    down = null;
    const r = canvas.getBoundingClientRect();
    const i = pick(e.clientX - r.left, e.clientY - r.top);
    if (i >= 0) onClick(rows[i]);
  });

  new ResizeObserver(resize).observe(el);
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    links.material.color.set(cssColor(el, '--muted'));
    render();
  });
  setDim(3);
  resize();
  function setLassoMode(on) {
    lassoMode = Boolean(on);
    el.classList.toggle('lassoing', lassoMode);
  }

  return { setPoints, setDim, highlight, resize, reset, setLassoMode, positions: () => Array.from(pos),
    gliding: () => glideRun !== null };
}
