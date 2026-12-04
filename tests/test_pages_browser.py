"""The page in headless Chromium, on a stub runtime over synthetic store experiments: the main interactions run, with
no console or page errors and no horizontal scroll, at desktop width (light) and phone width (dark).

Skipped without Playwright's Chromium (`uv run playwright install chromium` once).

    uv run pytest -m browser
"""
import asyncio
import json
import re
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from latent_views import server

pytestmark = pytest.mark.browser
VIEWS = ((1400, "light"), (390, "dark"))
MODEL = "unsloth/Qwen3.5-2B"


def stub_template(messages, **kw):
    return " ".join(m["content"] for m in messages)


def stub_rt(n_layers=3, d=16):
    """What make_app needs from a runtime when no model is touched (as in test_server.py)."""
    return SimpleNamespace(name=MODEL, lock=threading.RLock(), encode=lambda text: [0] * len(text.split()),
                           tok=SimpleNamespace(apply_chat_template=stub_template),
                           layers=[None] * n_layers, model=SimpleNamespace(config=SimpleNamespace(hidden_size=d)))


@pytest.fixture(scope="module")
def browser():
    sync = pytest.importorskip("playwright.sync_api")
    p = sync.sync_playwright().start()
    try:
        b = p.chromium.launch()
    except Exception as e:  # browser not downloaded
        p.stop()
        pytest.skip(f"Chromium is not available: {e}")
    yield b
    b.close()
    p.stop()


class Served:
    """A FastAPI app on a free local port, in a background thread."""

    def __init__(self, app):
        import uvicorn
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                return f"http://127.0.0.1:{self.port}/"
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def check(browser, app, act, allow=()):
    """act(page, url, width) drives the page and waits for its results. Console errors containing a string in
    `allow` are expected (Chromium logs every 4xx response as one)."""
    with Served(app) as url:
        for width, scheme in VIEWS:
            pg = browser.new_page(viewport={"width": width, "height": 900}, color_scheme=scheme)
            errors = []
            pg.on("console", lambda m: errors.append(m.text)
                  if m.type == "error" and not any(a in m.text for a in allow) else None)
            pg.on("pageerror", lambda e: errors.append(str(e)))
            try:
                act(pg, url, width)
                assert errors == [], f"{width}px {scheme}: {errors}"
                scroll = pg.evaluate("document.documentElement.scrollWidth")
                assert scroll <= width, f"{width}px {scheme}: the page scrolls sideways ({scroll}px)"
            finally:
                pg.close()


def readout_has(pg, text):
    pg.wait_for_function("t => document.getElementById('readout').textContent.includes(t)", arg=text)


def view_shown(pg):
    """Wait until the map shows the view of the slider's layer and the readout states its variance explained."""
    pg.wait_for_function("window.__lv.view && window.__lv.view.layer === window.__lv.layer")
    readout_has(pg, "%")


@pytest.fixture
def app(synthetic_store):
    store, eid, _ = synthetic_store
    return server.make_app(stub_rt(), store), store, eid


def test_map_page(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        pg.goto(url)
        pg.wait_for_selector("#map canvas")
        pg.select_option("#experiment", eid)
        view_shown(pg)
        assert "separability" in pg.inner_text("#readout")
        assert pg.evaluate("window.__lv.mode") == "token"  # a behavior experiment opens in token mode
        assert pg.evaluate("window.__lv.view.rows.length") == 2 * 4 * 2 * 6  # generated tokens only
        before = pg.inner_text("#readout")
        pg.fill("#layer", "1")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        assert pg.inner_text("#readout") != before
        assert pg.evaluate("window.__lv.layer") == 1
        pg.wait_for_selector("#curve polyline")  # the separability curve behind the slider
        pg.click("#runs li >> nth=0")
        pg.wait_for_selector("#text .run + .run")  # 2 sets: the other condition's run is pinned below
        assert pg.locator("#text .run").first.locator("[data-row]").count() == 6  # prompt tokens are not points
        pg.hover("#text [data-row] >> nth=5")
        assert pg.evaluate("window.__lv.highlighted.length") == 1
        row = int(pg.get_attribute("#text [data-row] >> nth=5", "data-row"))
        assert pg.evaluate("window.__lv.highlighted[0]") == row
        tint = pg.eval_on_selector("#text [data-row] >> nth=5", "e => e.style.backgroundColor")
        assert tint.startswith("rgba(")  # tinted by the projection on the A-B direction
        views = []
        pg.on("request", lambda r: views.append(r.url) if "/view?" in r.url else None)
        pg.evaluate("""() => { const s = document.getElementById('layer');
            for (const k of [3, 0, 3, 2, 3, 1, 3, 2]) { s.value = k; s.dispatchEvent(new Event('input')); } }""")
        pg.wait_for_function("window.__lv.view && window.__lv.view.layer === 2 && window.__lv.layer === 2")
        assert len(views) <= 2, views  # one request in flight, then only the latest layer asked for
        pg.click("#dim-2")
        assert pg.evaluate("window.__lv.dim") == 2
        readout_has(pg, "PC1–2")
    check(browser, app, act)


def test_readout_folds_with_many_scores(browser, make_experiment, tmp_path):
    """With more than 4 scores the readout starts folded (the best score and a count); the toggle opens it, and the
    choice survives a reload."""
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    sets = {n: [f"{n} {i}" for i in range(4)] for n in ("animals", "cities", "foods", "tools", "numbers")}
    atlas, _ = make_experiment(store, name="atlas", type="atlas", samples=1, sets=sets)
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        pg.evaluate("localStorage.removeItem('lv-readout')")
        pg.reload()
        pg.select_option("#experiment", atlas)
        view_shown(pg)
        readout_has(pg, "+ 4 more")
        assert pg.locator("#readout ul li").count() == 2 and "best, " in pg.inner_text("#readout")
        assert "%" in pg.inner_text("#readout .ro-head")  # variance explained stays visible
        pg.click("#readout .ro-toggle")
        pg.wait_for_function("document.querySelectorAll('#readout ul li').length === 5")
        assert pg.get_attribute("#readout .ro-toggle", "aria-expanded") == "true"
        pg.reload()
        pg.select_option("#experiment", atlas)
        view_shown(pg)
        pg.wait_for_function("document.querySelectorAll('#readout ul li').length === 5")  # remembered
        pg.click("#readout .ro-toggle")
        readout_has(pg, "+ 4 more")
    check(browser, app, act)


def test_atlas_map_and_errors(browser, make_experiment, tmp_path):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    sets = {n: [f"{n} {i}" for i in range(4)] for n in ("animals", "cities", "foods", "tools", "numbers")}
    atlas, _ = make_experiment(store, name="atlas", type="atlas", samples=1, sets=sets)
    failed, _ = make_experiment(store, name="broken", status="failed", seed=1)
    app = server.make_app(stub_rt(), store)
    slow = {"on": False}

    @app.middleware("http")
    async def delay_views(request, call_next):  # holds view responses so a switch lands while one is in flight
        if slow["on"] and request.url.path.endswith("/view"):
            await asyncio.sleep(0.6)
        return await call_next(request)

    def act(pg, url, w):
        slow["on"] = False
        pg.goto(url)
        pg.wait_for_selector("#map canvas")
        pg.select_option("#experiment", atlas)
        view_shown(pg)
        assert pg.evaluate("window.__lv.mode") == "run"  # atlas experiments open in run mode
        assert pg.locator("#map .centroid").count() == 5
        assert pg.locator("#map .centroid", has_text="cities").count() == 1
        assert pg.is_hidden("#tab-divergence") and pg.is_visible("#tab-discovery")  # 5 sets: no divergence
        pg.click("#sets input[type=checkbox] >> nth=0")  # hide a set: its points leave the map
        pg.wait_for_function("window.__lv.drawn === 16")
        slow["on"] = True
        pg.fill("#layer", "2")  # its view is held by the server ...
        pg.select_option("#experiment", failed)  # ... while a not-done experiment opens
        pg.wait_for_function("document.getElementById('message').textContent.includes('not done')")
        pg.wait_for_timeout(900)  # the held view arrives: it must not be drawn or hide the message
        assert pg.is_visible("#message") and "not done" in pg.inner_text("#message")
        assert pg.evaluate("window.__lv.drawn") == 0 and pg.evaluate("window.__lv.view") is None
    check(browser, app, act)


def test_busy_job_message(browser, synthetic_store):
    """While a job holds the GPU, an uncomputed map answers 409: the page shows the server's sentence, not a blank map,
    and the top bar shows the job's progress."""
    store, eid, _ = synthetic_store
    status = {"eid": "other", "stage": "capture", "done": 3, "total": 10, "error": None}
    jobs = SimpleNamespace(busy=True, status=lambda: dict(status))
    app = server.make_app(stub_rt(), store, jobs)

    def act(pg, url, w):
        pg.goto(url)
        pg.wait_for_function("document.getElementById('message').textContent.includes('A job is running')")
        assert pg.is_visible("#message")
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture 3/10')")
        pg.wait_for_function("document.getElementById('curve-note').textContent.includes('A job is running')")
    check(browser, app, act, allow=("status of 409",))


def test_unscored_reason_shown(browser, make_experiment, tmp_path):
    """A set asked only one prompt cannot be held out by prompt: the readout gives the reason, not a number."""
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, sets={"A": ["only question"], "B": [f"question {i}" for i in range(3)]})
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        readout_has(pg, "not scored: needs at least 2 groups")
        assert "0." not in pg.inner_text("#readout ul")  # no accuracy or control figure for it
    check(browser, app, act)


# ---- labels, the new-experiment form and the experiment list ------------------------------------------------------

def reset_labels(pg, url, eid):
    r = pg.request.put(f"{url}api/experiments/{eid}/labels", data="[]", headers={"content-type": "application/json"})
    assert r.ok, r.text()


def get_labels(pg, url, eid):
    return pg.request.get(f"{url}api/experiments/{eid}/labels").json()


SELECT_TOKENS = """([a, b]) => {
    const t = document.querySelector('#text .run').querySelectorAll('[data-row]');
    const r = document.createRange();
    r.setStart(t[a].firstChild, 0);
    r.setEnd(t[b].firstChild, t[b].textContent.length);
    const s = getSelection();
    s.removeAllRanges();
    s.addRange(r);
    t[b].dispatchEvent(new MouseEvent('mouseup', {bubbles: true}));
}"""


def watch_drawn(pg):
    """From now on, window.__minDrawn holds the fewest points the map showed (sampled every 5 ms)."""
    pg.evaluate("""() => { window.__minDrawn = window.__lv.drawn;
        setInterval(() => { window.__minDrawn = Math.min(window.__minDrawn, window.__lv.drawn); }, 5); }""")


def label_text_selection(pg, name, a=2, b=4):
    """Select generated tokens a..b of the first run in the text pane and save them as a new label `name`;
    returns (run, pos of token a, pos of token b)."""
    pg.click("#runs li >> nth=0")
    pg.wait_for_selector("#text .run [data-row]")
    first = pg.locator("#text .run").first
    run = int(first.get_attribute("data-run"))
    toks = first.locator("[data-row]")
    pos = [int(toks.nth(i).get_attribute("data-pos")) for i in (a, b)]
    pg.evaluate(SELECT_TOKENS, [a, b])
    pg.wait_for_selector("#label-dialog[open]")
    assert "3 tokens in 1 run" in pg.inner_text("#ld-what")
    pg.fill("#ld-name", name)
    pg.click("#ld-save")
    pg.wait_for_selector(f"#labels li:has-text('{name}')")
    return run, pos[0], pos[1]


def test_label_from_text(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        watch_drawn(pg)
        run, p0, p1 = label_text_selection(pg, "test")
        assert p0 >= 3  # generated tokens only: the run's 3 prompt tokens come first
        labels = get_labels(pg, url, eid)
        assert [(lab["name"], lab["spans"]) for lab in labels] == [("test", [[run, p0, p1]])]
        assert not pg.is_visible("#label-dialog")
        readout_has(pg, "test")  # the label scores were computed: the label's separability is listed
        assert pg.evaluate("window.__minDrawn") > 0  # the map was never blanked by the save
        pg.select_option("#color-by", "label")
        pg.click("#labels button:has-text('rename')")
        pg.fill("#labels input.rename", "renamed")
        pg.press("#labels input.rename", "Enter")
        pg.wait_for_selector("#labels li:has-text('renamed')")
        assert [lab["name"] for lab in get_labels(pg, url, eid)] == ["renamed"]
        pg.click("#labels button:has-text('delete')")
        pg.click("#labels button:has-text('confirm')")  # deleting asks once more
        pg.wait_for_selector("#labels li:has-text('No labels yet')")
        assert get_labels(pg, url, eid) == []
    check(browser, app, act)


def test_label_from_lasso(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        box = pg.locator("#map canvas").bounding_box()
        cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
        r = 0.3 * min(box["width"], box["height"])
        pg.keyboard.down("Shift")
        pg.mouse.move(cx - r, cy - r)
        pg.mouse.down()
        for x, y in ((cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)):
            pg.mouse.move(x, y, steps=6)
        pg.mouse.up()
        pg.keyboard.up("Shift")
        pg.wait_for_selector("#label-dialog[open]")
        assert "token" in pg.inner_text("#ld-what")
        pg.fill("#ld-name", "lasso")
        pg.click("#ld-save")
        pg.wait_for_selector("#labels li:has-text('lasso')")
        spans = get_labels(pg, url, eid)[0]["spans"]
        assert len(spans) >= 1
        assert all(3 <= s <= e <= 8 for _, s, e in spans), spans  # generated positions 3..8 only
    check(browser, app, act)


def test_lasso_mode_works_with_touch(browser, app):
    """Lasso mode: a plain drag, here with touch pointer events as a finger makes them, draws the lasso."""
    app, store, eid = app

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#lasso-mode")
        assert pg.get_attribute("#lasso-mode", "aria-pressed") == "true" and "on" in pg.inner_text("#lasso-mode")
        pg.evaluate("""() => {
          const c = document.querySelector('#map canvas'), b = c.getBoundingClientRect();
          const cx = b.left + b.width / 2, cy = b.top + b.height / 2, r = 0.3 * Math.min(b.width, b.height);
          const ev = (type, x, y) => c.dispatchEvent(new PointerEvent(type, { pointerId: 7, pointerType: 'touch',
            isPrimary: true, button: type === 'pointermove' ? -1 : 0, clientX: x, clientY: y, bubbles: true }));
          ev('pointerdown', cx - r, cy - r);
          for (const [x, y] of [[cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]]) ev('pointermove', x, y);
          ev('pointerup', cx - r, cy + r);
        }""")
        pg.wait_for_selector("#label-dialog[open]")
        pg.fill("#ld-name", "touched")
        pg.click("#ld-save")
        pg.wait_for_selector("#labels li:has-text('touched')")
        assert get_labels(pg, url, eid)[0]["spans"]
        pg.click("#lasso-mode")
        assert pg.get_attribute("#lasso-mode", "aria-pressed") == "false"
    check(browser, app, act)


def test_label_while_job_runs(browser, synthetic_store):
    """While a job holds the GPU, a labelled experiment's cached layers are still drawn: the label scores the view
    cannot compute yet are marked pending in the readout, and arrive when the job ends. This holds for the layer
    shown after a label save and for a layer never viewed before."""
    store, eid, _ = synthetic_store
    status = {"eid": "other", "stage": None, "done": 0, "total": 0, "error": None}
    jobs = SimpleNamespace(busy=False, status=lambda: dict(status))
    app = server.make_app(stub_rt(), store, jobs)

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        jobs.busy, status["stage"] = False, None
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        readout_has(pg, "A vs B: 0")  # scored before the job starts
        for k in range(4):  # every layer's geometry cached, as after an analysis
            pg.evaluate(f"fetch('api/experiments/{eid}/view?layer={k}&mode=token')")
        pg.wait_for_timeout(300)
        jobs.busy, status["stage"] = True, "capture"
        watch_drawn(pg)
        label_text_selection(pg, "busy")
        readout_has(pg, "scored when the running job finishes")
        assert not pg.inner_text("#message").strip()
        assert pg.evaluate("window.__minDrawn") > 0 and pg.evaluate("window.__lv.view") is not None  # not blanked
        # a layer not viewed since the labels changed: drawn at once, its label scores pending too
        other = (pg.evaluate("window.__lv.layer") + 1) % 4
        pg.fill("#layer", str(other))
        pg.dispatch_event("#layer", "input")
        pg.wait_for_function(f"window.__lv.view && window.__lv.view.layer === {other}")
        assert pg.evaluate("window.__lv.drawn") > 0 and not pg.inner_text("#message").strip()
        readout_has(pg, "scored when the running job finishes")
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture')")  # the poll saw it
        jobs.busy, status["stage"] = False, None
        pg.wait_for_function("!document.getElementById('readout').textContent.includes('running job')",
                             timeout=10000)
        readout_has(pg, "busy")
        assert pg.evaluate("window.__lv.drawn") > 0
    check(browser, app, act)


def test_form_validation_and_estimate(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        pg.goto(url)
        view_shown(pg)
        pg.click("#new-exp")
        pg.wait_for_selector("#form[open]")
        pg.select_option("#f-starter", "persona")
        assert pg.input_value("#f-name") == "Pirate persona"
        pg.wait_for_function("document.getElementById('f-estimate').textContent.includes('tokens')")
        pg.wait_for_function("!document.getElementById('f-start').disabled")
        prompts = pg.locator("#f-sets textarea.prompts").first
        good = prompts.input_value()
        lines = good.split("\n")
        assert len(lines) == 20
        prompts.fill("\n".join(lines[:1] + [""] + lines[2:]))
        pg.wait_for_function("document.getElementById('f-errors').textContent.includes('empty prompt')")
        assert pg.is_disabled("#f-start")
        prompts.fill(good + "\n")  # one trailing newline is not an empty prompt
        pg.wait_for_function("!document.getElementById('f-start').disabled")
        assert pg.inner_text("#f-errors") == ""
        prompts.fill(good)
        pg.wait_for_function("!document.getElementById('f-start').disabled")
        assert pg.inner_text("#f-errors") == ""
        est = pg.inner_text("#f-estimate")
        assert "MB" in est and "free" in est, est
        pg.select_option("#f-type", "discovery")  # the pool lists done experiments on this model
        pg.wait_for_selector(f"#f-pool input[value='{eid}']")
        pg.select_option("#f-starter", "atlas")  # atlas sets: a template and one item per line
        assert pg.input_value("#f-sets input.template >> nth=0") == "Write a short paragraph about {item}."
        pg.wait_for_function("!document.getElementById('f-start').disabled")
        pg.click("#f-cancel")
        assert not pg.is_visible("#form")
    check(browser, app, act)


def test_form_disk_rule(browser, app, monkeypatch):
    """When the run would leave less than the reserve free, the estimate's sentence is listed and Start stays off."""
    app, store, eid = app
    monkeypatch.setattr(server, "free_bytes", lambda path: server.RESERVE_BYTES + 1000)

    def act(pg, url, w):
        pg.goto(url)
        pg.click("#new-exp")
        pg.select_option("#f-starter", "persona")
        pg.wait_for_function("document.getElementById('f-errors').textContent.includes('Not enough disk space')")
        assert pg.is_disabled("#f-start")
    check(browser, app, act)


class FakeJobs:
    """Jobs that 'capture' a synthetic experiment in three progress steps, 0.4 s apart."""

    def __init__(self, store, make):
        self.store, self.make = store, make
        self._status = dict(eid=None, stage=None, done=0, total=0, error=None)

    @property
    def busy(self):
        return self._status["stage"] is not None

    def status(self):
        return dict(self._status)

    def start(self, spec):
        eid, _ = self.make(self.store, name=spec.name, status="running", seed=7)
        self._status = dict(eid=eid, stage="capture", done=0, total=3, error=None)

        def run():
            for i in range(1, 4):
                time.sleep(0.4)
                self._status["done"] = i
            self.store.set_status(eid, "done")
            self._status["stage"] = None
        threading.Thread(target=run, daemon=True).start()
        return eid

    def delete(self, eid):
        self.store.delete(eid)


def test_start_shows_progress_and_opens(browser, synthetic_store, make_experiment):
    store, eid, _ = synthetic_store
    app = server.make_app(stub_rt(), store, FakeJobs(store, make_experiment))

    def act(pg, url, w):
        pg.goto(url)
        view_shown(pg)
        pg.click("#new-exp")
        pg.select_option("#f-starter", "persona")
        pg.fill("#f-name", f"fresh {w}")
        pg.wait_for_function("!document.getElementById('f-start').disabled")
        pg.click("#f-start")
        pg.wait_for_selector("#form", state="hidden")  # closed once the server accepted the spec
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture')")
        pg.wait_for_function(f"window.__lv.detail && window.__lv.detail.spec.name === 'fresh {w}'", timeout=10000)
        view_shown(pg)
    check(browser, app, act)


@pytest.fixture
def app_with_interrupted(synthetic_store, make_experiment):
    store, eid, _ = synthetic_store
    make_experiment(store, name="cut short", status="running", seed=3)
    return server.make_app(stub_rt(), store), store, make_experiment  # make_app marks it interrupted


def test_interrupted_experiment_deletable(browser, app_with_interrupted):
    app, store, make = app_with_interrupted

    def act(pg, url, w):
        if not any(e["status"] == "interrupted" for e in store.list()):  # the first viewport deleted it
            make(store, name="cut short", status="running", seed=3)
            store.mark_interrupted()
        bad, = [e["id"] for e in store.list() if e["status"] == "interrupted"]
        failed, _ = make(store, name="broke", status="failed", seed=4)
        store.set_status(failed, "failed", "out of memory")
        pg.goto(url)
        view_shown(pg)
        assert "interrupted" in pg.inner_text(f"#experiment option[value='{bad}']")
        pg.click("#exp-manage")
        pg.wait_for_selector("#exp-dialog[open]")
        row = pg.locator(f"#exp-rows li[data-id='{bad}']")
        assert "interrupted" in row.inner_text() and "dim" in row.get_attribute("class")
        assert "The server stopped while this was running; its data is partial." in row.inner_text()
        assert "out of memory" in pg.inner_text(f"#exp-rows li[data-id='{failed}']")
        assert "KB" in row.inner_text() or "MB" in row.inner_text()  # its size
        row.locator("button:has-text('Delete')").click()
        row.locator("button:has-text('Confirm')").click()
        pg.wait_for_selector(f"#exp-rows li[data-id='{bad}']", state="detached")
        assert bad not in [e["id"] for e in store.list()]
        assert pg.locator(f"#experiment option[value='{bad}']").count() == 0
        pg.locator(f"#exp-rows li[data-id='{failed}'] button:has-text('Delete')").click()
        pg.locator(f"#exp-rows li[data-id='{failed}'] button:has-text('Confirm')").click()
        pg.wait_for_selector(f"#exp-rows li[data-id='{failed}']", state="detached")
        pg.click("#exp-close")
    check(browser, app, act)


def test_delete_done_experiments(browser, synthetic_store, make_experiment):
    """Done experiments can be deleted too (to free disk), the shown one included: the page then opens another. The
    experiment a job is running has no Delete."""
    store, eid, _ = synthetic_store
    status = {"eid": None, "stage": None, "done": 1, "total": 4, "error": None}
    jobs = SimpleNamespace(busy=False, status=lambda: dict(status), delete=store.delete)
    app = server.make_app(stub_rt(), store, jobs)
    running, _ = make_experiment(store, name="in progress", status="running", seed=9)  # after make_app: stays running
    status["eid"] = running

    def act(pg, url, w):
        # ids are "<second>-<slug>" and the page opens the last done one: the slugs order them within a second
        older, _ = make_experiment(store, name=f"y older {w}", seed=5)
        shown, _ = make_experiment(store, name=f"z newest {w}", seed=6)
        pg.goto(url)
        view_shown(pg)
        assert pg.evaluate("window.__lv.eid") == shown  # the newest done experiment opens
        jobs.busy, status["stage"] = True, "capture"  # the job runs `running`
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture')")
        pg.click("#exp-manage")
        pg.wait_for_selector("#exp-dialog[open]")
        assert pg.locator(f"#exp-rows li[data-id='{running}'] button:has-text('Delete')").count() == 0
        assert pg.locator(f"#exp-rows li[data-id='{shown}'] button:has-text('Delete')").count() == 1
        jobs.busy, status["stage"] = False, None  # idle again: the next map can be computed
        pg.wait_for_function("!document.getElementById('job').textContent")
        row = pg.locator(f"#exp-rows li[data-id='{shown}']")
        row.locator("button:has-text('Delete')").click()
        row.locator("button:has-text('Confirm')").click()
        pg.wait_for_selector(f"#exp-rows li[data-id='{shown}']", state="detached")
        pg.wait_for_function("id => window.__lv.eid === id", arg=older)  # the page switched to another
        view_shown(pg)
        assert shown not in [e["id"] for e in store.list()]
        pg.click("#exp-close")
        pg.click("#exp-manage")
        row = pg.locator(f"#exp-rows li[data-id='{older}']")
        row.locator("button:has-text('Delete')").click()
        row.locator("button:has-text('Confirm')").click()
        pg.wait_for_function("id => window.__lv.eid && window.__lv.eid !== id", arg=older)
        assert older not in [e["id"] for e in store.list()]
    check(browser, app, act, allow=("status of 409",))


# ---- divergence, discovery and the cluster overlay ----------------------------------------------------------------

def tab_active(pg, name):
    pg.wait_for_function("t => window.__lv.tab === t", arg=name)
    assert pg.get_attribute(f"#tab-{name}", "aria-selected") == "true"


def test_divergence_tab(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        option = pg.locator("#color-by option[value=cluster]")
        assert option.is_disabled() and "not run" in option.inner_text()  # no discovery file yet
        pg.click("#tab-divergence")
        tab_active(pg, "divergence")
        pg.wait_for_function("window.__lv.divergence && window.__lv.divergence.length === 4")
        assert pg.is_hidden("#map")
        assert "layer" in pg.inner_text("#div-legend").lower()
        g = pg.evaluate("window.__lv.divGeom")  # the cells' box in canvas CSS pixels, 4 layers x 6 positions
        box = pg.locator("#div-canvas").bounding_box()
        x, y = box["x"] + g["x0"] + 4.5 * g["cw"], box["y"] + g["y0"] + 0.5 * g["ch"]  # top row: the last layer
        pg.mouse.move(x, y)
        pg.wait_for_selector("#tip:not([hidden])")
        tip = pg.inner_text("#tip")
        m = re.search(r"L(\d+) · pos (\d+)", tip)
        assert m, tip
        layer, pos = int(m[1]), int(m[2])
        assert (layer, pos) == (3, 4)
        value = pg.evaluate("window.__lv.divergence[3][4]")
        assert f"{value:.2f}" in tip
        asked = []
        pg.on("request", lambda r: asked.append(r.url) if "/runs/" in r.url or "/tokens-at" in r.url else None)
        pg.mouse.click(x, y)  # the tab stays; the map's layer follows; the tokens at that position are listed
        pg.wait_for_function("window.__lv.layer === 3")
        assert pg.evaluate("window.__lv.tab") == "divergence" and pg.is_visible("#div-canvas")
        pg.wait_for_function("document.querySelectorAll('#div-tokens li').length === 16")  # one per run
        text = pg.inner_text("#div-tokens")
        assert "pos 4" in text and "t7" in text  # generated position 4 is token 7 of a run (3 prompt tokens)
        assert pg.locator("#div-tokens h4").count() == 2  # one group per set
        assert len(asked) == 1 and "tokens-at?pos=4" in asked[0]  # one request, not one per run
        pg.click("#div-open-map")
        tab_active(pg, "map")
        view_shown(pg)
        assert pg.input_value("#layer") == "3" and pg.evaluate("window.__lv.view.layer") == 3
    check(browser, app, act)


def test_divergence_null_cells(browser, make_experiment, tmp_path):
    """Set B's runs stop after 3 tokens: its later positions have no value (null), drawn empty, not as zero."""
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    eid, _ = make_experiment(store, gen_lens={r: 3 for r in range(8, 16)})
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-divergence")
        pg.wait_for_function("window.__lv.divergence && window.__lv.divergence.length === 4")
        vals = pg.evaluate("window.__lv.divergence")
        assert vals[0][5] is None and vals[0][0] is not None
        alpha = pg.evaluate("""([l, p]) => {
            const g = window.__lv.divGeom, c = document.getElementById('div-canvas'), d = devicePixelRatio;
            const at = (l, p) => c.getContext('2d').getImageData(
                Math.round((g.x0 + (p + 0.5) * g.cw) * d), Math.round((g.y0 + (3 - l + 0.5) * g.ch) * d), 1, 1).data[3];
            return [at(l, p), at(0, 0)]; }""", [0, 5])
        assert alpha == [0, 255]  # the null cell is left empty; a cell with a value is filled
        box = pg.locator("#div-canvas").bounding_box()
        g = pg.evaluate("window.__lv.divGeom")
        pg.mouse.move(box["x"] + g["x0"] + 5.5 * g["cw"], box["y"] + g["y0"] + 3.5 * g["ch"])
        pg.wait_for_selector("#tip:not([hidden])")
        assert "no value" in pg.inner_text("#tip")
    check(browser, app, act)


def test_divergence_switch_experiment(browser, make_experiment, tmp_path):
    """Opening another experiment while the Divergence tab shows clears the old heatmap at once: hovering where it
    was, while the new one loads, raises nothing and shows no tooltip."""
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    first, _ = make_experiment(store, name="first", seed=1)
    second, _ = make_experiment(store, name="second", seed=2)
    app = server.make_app(stub_rt(), store)
    slow = {"on": False}

    @app.middleware("http")
    async def delay_divergence(request, call_next):
        if slow["on"] and request.url.path.endswith("/divergence"):
            await asyncio.sleep(1.0)
        return await call_next(request)

    def act(pg, url, w):
        slow["on"] = False
        pg.goto(url)
        pg.select_option("#experiment", first)
        view_shown(pg)
        pg.click("#tab-divergence")
        pg.wait_for_function("window.__lv.divGeom")
        box = pg.locator("#div-canvas").bounding_box()
        g = pg.evaluate("window.__lv.divGeom")
        x, y = box["x"] + g["x0"] + 1.5 * g["cw"], box["y"] + g["y0"] + 1.5 * g["ch"]
        slow["on"] = True
        pg.select_option("#experiment", second)
        pg.wait_for_function("id => window.__lv.eid === id", arg=second)
        assert pg.evaluate("window.__lv.divGeom") is None  # the old heatmap is gone
        pg.mouse.move(x, y)
        pg.mouse.move(x + 3, y + 3)
        pg.mouse.click(x + 3, y + 3)
        assert pg.is_hidden("#tip")
        assert pg.evaluate("window.__lv.tab") == "divergence"
        pg.wait_for_function("window.__lv.divGeom", timeout=10000)  # the new one arrives
        slow["on"] = False
    check(browser, app, act)


@pytest.fixture
def app_with_discovery(discovery_store):
    store, eid = discovery_store
    return server.make_app(stub_rt(), store), store, eid


LABEL_HEX = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647', '#8c564b']


def discovery_doc(store, eid, k=8):
    return json.loads((store.cache_dir(eid) / f"discovery-token-k{k}.json").read_text())


def test_discovery_tab(browser, app_with_discovery):
    app, store, eid = app_with_discovery
    doc = discovery_doc(store, eid)
    stable = [(L, c) for L, layer in enumerate(doc["layers"]) for c in layer if c["stable"]]
    assert stable and doc["links"]  # the synthetic data has findings to show
    L, c = max(stable, key=lambda x: (x[1]["size"], x[0]))
    at_layer = [x for x in doc["layers"][L] if x["stable"]]

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-discovery")
        tab_active(pg, "discovery")
        pg.wait_for_selector("#flow rect.band")
        assert pg.locator("#flow rect.band").count() == len(stable)  # stable clusters only, every layer
        assert pg.locator("#flow path.link").count() == len(doc["links"])
        pg.click(f"#flow rect.band[data-layer='{L}'][data-id='{c['id']}']")
        pg.wait_for_selector(f"#clusters li.cluster.sel[data-id='{c['id']}']")
        assert pg.locator("#clusters li.cluster").count() == len(at_layer)
        item = pg.locator(f"#clusters li.cluster[data-id='{c['id']}']")
        text = item.inner_text()
        assert c["top_tokens"][0][0] in text and c["tag"] in text and str(c["size"]) in text
        tok, lift, n = c["top_tokens"][0]
        assert f"×{lift:.1f} · {n}" in item.locator(".chip").first.inner_text()  # lift and count
        assert item.locator(".passage").count() >= 1 and item.locator(".passage .hit").count() >= 1
        item.locator("button:has-text('Save as label')").click()
        pg.wait_for_selector("#label-dialog[open]")
        assert f"{c['size']} tokens" in pg.inner_text("#ld-what")
        pg.click("#ld-save")
        pg.wait_for_selector("#label-dialog", state="hidden")
        labels = get_labels(pg, url, eid)
        slot = [x["id"] for x in at_layer].index(c["id"])  # its map color slot, as fixed hex in any theme
        assert len(labels) == 1 and labels[0]["color"] == LABEL_HEX[min(slot, 8)]
        assert sum(e - s + 1 for _, s, e in labels[0]["spans"]) == c["size"]  # every member token row
        item = pg.locator(f"#clusters li.cluster[data-id='{c['id']}']")
        assert "as of the last discovery run" in pg.inner_text("#discovery")
        item.locator("button:has-text('Show on map')").click()
        tab_active(pg, "map")
        pg.wait_for_function(f"window.__lv.layer === {L} && window.__lv.marked.length === {c['size']}")
        view_shown(pg)
        pg.click("#tab-discovery")  # k 32 has not run: run it from here, follow the job, then show it
        k32 = store.cache_dir(eid) / "discovery-token-k32.json"
        assert not k32.exists()
        pg.click("#disc-k button[data-k='32']")
        pg.wait_for_selector("#disc-run:visible")
        assert "k 32" in pg.inner_text("#disc-run")  # only the missing k is run
        pg.click("#disc-run")
        pg.wait_for_selector("#flow rect.band, #flow .empty", timeout=20000)
        assert k32.exists()
        assert pg.is_hidden("#disc-run")
        k32.unlink()  # the next viewport runs it again
    check(browser, app, act)


def test_color_by_cluster(browser, app_with_discovery):
    app, store, eid = app_with_discovery
    doc = discovery_doc(store, eid)
    L = max(range(len(doc["layers"])), key=lambda k: sum(c["stable"] for c in doc["layers"][k]))
    layer = doc["layers"][L]
    assert any(c["stable"] for c in layer) and not all(c["stable"] for c in layer)
    members = {str(c["id"]): c for c in layer}

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.fill("#layer", str(L))
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        assert not pg.is_disabled("#color-by option[value=cluster]")
        pg.select_option("#color-by", "cluster")
        pg.wait_for_function(f"window.__lv.drawnColors && window.__lv.drawnColors.key === 'cluster:token:8:{L}'")
        assert "grey" in pg.inner_text("#color-note")
        got = pg.evaluate("""() => { const d = window.__lv.drawnColors, out = {};
            d.rows.forEach((r, i) => { out[r] = d.rgb.slice(3 * i, 3 * i + 3); }); return out; }""")
        grey = pg.evaluate("""() => { const h = getComputedStyle(document.documentElement).getPropertyValue('--muted')
            .trim().slice(1); const n = parseInt(h, 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255,
            (n & 255) / 255]; }""")
        rows = pg.request.get(f"{url}api/experiments/{eid}/discovery/members?variant=token&k=8&layer={L}").json()
        assert set(rows) == set(members)
        def close(a, b):
            return all(abs(x - y) < 1e-3 for x, y in zip(a, b))
        stable_colors = set()
        for cid, rs in rows.items():
            for r in rs:
                if members[cid]["stable"]:
                    assert not close(got[str(r)], grey)
                    stable_colors.add(tuple(round(x, 3) for x in got[str(r)]))
                else:
                    assert close(got[str(r)], grey), (cid, r)  # unstable members are grey
        assert len(stable_colors) == sum(c["stable"] for c in layer)  # one color per stable cluster
    check(browser, app, act)


def test_discovery_job_elsewhere(browser, discovery_store, make_experiment):
    """A discovery job on one experiment does not hide another experiment's results."""
    store, eid = discovery_store
    other, _ = make_experiment(store, name="other", seed=11)
    status = {"eid": other, "stage": "discovery", "done": 1, "total": 4, "error": None}
    jobs = SimpleNamespace(busy=True, status=lambda: dict(status))
    app = server.make_app(stub_rt(), store, jobs)

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", other)
        pg.wait_for_function("id => window.__lv.eid === id", arg=other)
        pg.click("#tab-discovery")
        pg.wait_for_function("document.getElementById('disc-status').textContent.includes('is running')")
        pg.select_option("#experiment", eid)
        pg.wait_for_selector("#flow rect.band")
        assert "running" not in pg.inner_text("#disc-status")
    check(browser, app, act, allow=("status of 409",))


def test_delete_pooled_refused(browser, synthetic_store, make_experiment):
    """An experiment another one pools cannot be deleted: the list shows the server's sentence naming it."""
    store, eid, _ = synthetic_store
    user, _ = make_experiment(store, name="pooling one", pool=[eid], seed=1)
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        view_shown(pg)
        pg.click("#exp-manage")
        pg.wait_for_selector("#exp-dialog[open]")
        row = pg.locator(f"#exp-rows li[data-id='{eid}']")
        row.locator("button:has-text('Delete')").click()
        row.locator("button:has-text('Confirm')").click()
        pg.wait_for_function("document.getElementById('exp-note').textContent.includes('Delete those first')")
        note = pg.inner_text("#exp-note")
        assert "'synthetic' is pooled by: 'pooling one'" in note and user in note
        assert pg.locator(f"#exp-rows li[data-id='{eid}'] button:has-text('Delete')").count() == 1
        assert (store.root / eid).exists()
        pg.click("#exp-close")
    check(browser, app, act, allow=("status of 409",))


def test_samples_numbered_per_prompt_text(browser, make_experiment, tmp_path):
    """A set listing a prompt twice (as the discovery starter's topic seeds): its runs are samples 0..3."""
    from latent_views.store import Store
    store = Store(tmp_path / "d")
    eid, _ = make_experiment(store, name="seeds", type="discovery", samples=2,
                             sets={"topics": ["seed", "seed", "other"], "modes": ["m0", "m1"]})
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        view_shown(pg)
        group = pg.locator("#runs .prompt-group", has=pg.locator(".ptext", has_text="seed"))
        assert group.locator("li > span:first-child").all_inner_texts() == [f"sample {i}" for i in range(4)]
        other = pg.locator("#runs .prompt-group", has=pg.locator(".ptext", has_text="other"))
        assert other.locator("li > span:first-child").all_inner_texts() == ["sample 0", "sample 1"]
        group.locator("li").nth(3).click()
        pg.wait_for_selector("#text .run h4")
        assert "seed · sample 3" in pg.inner_text("#text .run h4")
    check(browser, app, act)


def test_whitespace_tokens_visible(browser, app_with_discovery):
    """Tokens of spaces, line breaks or tabs only show as visible marks in the chips and passages."""
    app, store, eid = app_with_discovery
    path = store.cache_dir(eid) / "discovery-token-k8.json"
    doc = json.loads(path.read_text())
    L, c = next((L, c) for L, layer in enumerate(doc["layers"]) for c in layer if c["stable"])
    c["top_tokens"] = [[" ", 2.0, 5], ["\n\n", 1.5, 4], ["\t", 1.2, 3], [" cat", 1.1, 3]]
    c["passages"][0]["tokens"][:3] = [" ", "\n", " dog"]
    path.write_text(json.dumps(doc))

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-discovery")
        tab_active(pg, "discovery")
        pg.wait_for_selector("#flow rect.band")
        pg.click(f"#flow rect.band[data-layer='{L}'][data-id='{c['id']}']")
        item = pg.locator(f"#clusters li.cluster.sel[data-id='{c['id']}']")
        item.wait_for()
        assert item.locator(".chip .tok").all_text_contents() == ["␣", "↵↵", "⇥", " cat"]
        assert item.locator(".passage").first.locator(".toks span").all_text_contents()[:3] == ["␣", "↵", " dog"]
    check(browser, app, act)


# ---- finding sources -------------------------------------------------------------------------------------------------

def fake_sources_result(L=3, heads=16):
    """A direct-contribution result for a finding at layer L (decoder layers 0..L-1, `heads` heads each, linear and
    full alternating): the embedding, every head and MLP, sorted by |share|, summing to F."""
    from latent_views import sources
    F = 2.0
    comps = [{"key": sources.EMBEDDING, "kind": "embedding", "layer": -1, "share": 0.1}]
    for l in range(L):
        kind = "linear" if l % 2 == 0 else "full"
        comps += [{"key": f"L{l}.H{h}", "kind": kind, "layer": l, "share": 0.01 * (h + 1) * (1 if h % 3 else -1)}
                  for h in range(heads)]
        comps.append({"key": f"L{l}.MLP", "kind": "mlp", "layer": l, "share": 0.05 * (l + 1)})
    big = {"L2.H0": 0.9, "L1.MLP": 0.4}  # the top two
    for c in comps:
        c["share"] = big.get(c["key"], c["share"])
    rest = F - sum(c["share"] for c in comps)
    comps[0]["share"] += rest  # the embedding takes the remainder, so the shares sum to F exactly
    for c in comps:
        c.update(frac=c["share"] / F, atlas="name mover" if c["key"] == "L2.H0" else None, ablation=None)
    comps.sort(key=lambda c: -abs(c["share"]))
    by_layer = [{"layer": l, "attn": sum(c["share"] for c in comps if c["layer"] == l and c["kind"] != "mlp"),
                 "mlp": sum(c["share"] for c in comps if c["layer"] == l and c["kind"] == "mlp")} for l in range(L)]
    return {"layer": L, "F": F, "F_all": F, "cap": 200, "baseline_cap": 100, "runs_used": 16, "runs_total": 16,
            "runs_members": 8, "runs_baseline": 16, "sampled": False, "members_used": 48, "generated_used": 96,
            "sum_shares": F * 1.004, "rounding": 0.004, "components": comps, "by_layer": by_layer}


@pytest.fixture
def app_with_sources(synthetic_store, monkeypatch):
    """synthetic_store with a direct result for set A at layer 3 (and its means file), a result for a hand label that
    was edited since (stale), and sources.ablate replaced by a fake that tests the top `top` (the second disagrees)."""
    import numpy as np
    from latent_views import sources
    from latent_views.dataset import Dataset
    store, eid, _ = synthetic_store
    ds = Dataset.open(store, eid)
    finding, _ = sources.resolve(ds, store, eid, "set", 3, "A")
    store.save_labels(eid, [{"name": "lab", "color": "#2a78d6", "spans": [[0, 3, 5]]}])
    old, _ = sources.resolve(Dataset.open(store, eid), store, eid, "label", 2, "lab")
    sources.save(store, eid, old, fake_sources_result(L=2))
    store.save_labels(eid, [{"name": "lab", "color": "#2a78d6", "spans": [[0, 3, 6]]}])  # edited: the result is stale

    def reset():
        sources.save(store, eid, finding, fake_sources_result())
        np.savez(sources.means_path(store, eid, finding.key()), x=np.zeros(1))

    def ablate(rt, ds, store, eid, finding, members, top=20, progress=lambda d, t: None, **kw):
        time.sleep(0.5)
        r = sources.load(store, eid, finding.key())
        r.pop("finding")
        tested = [c for c in r["components"] if c["kind"] != "embedding"][:top]
        for i, c in enumerate(tested):
            frac = c["frac"] * (0.2 if i == 1 else 0.95)
            c["ablation"] = {"effect": frac * 1.9, "frac": frac, "disagree": i == 1}
        r.update(F_clean=1.9, ablation_top=len(tested), ablation_runs=8, ablation_members_used=48,
                 ablation_other_runs=0, ablation_nonmembers_used=0, ablation_warning=sources.NO_OTHER_TOKENS,
                 ablation_skipped=[sources.EMBEDDING])
        progress(1, 1)
        sources.save(store, eid, finding, r)
    monkeypatch.setattr(sources, "ablate", ablate)
    return server.make_app(stub_rt(), store), store, eid, finding, reset


def test_sources_tab(browser, app_with_sources):
    app, store, eid, finding, reset = app_with_sources
    n_comps = len(fake_sources_result()["components"])
    assert n_comps > 40

    def act(pg, url, w):
        reset()
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.wait_for_selector("#tab-sources", state="visible")  # results exist for this experiment
        pg.fill("#layer", "0")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        pg.wait_for_selector("#readout button.src-open", state="attached")  # once the scores are in
        btn = pg.locator("#readout button.src-open")
        assert btn.count() >= 1 and btn.first.is_hidden()  # layer 0: only the embedding, so no button
        assert "At layer 0 the only component is the embedding." == btn.first.get_attribute("title")
        pg.fill("#layer", "3")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        pg.locator("#readout button.src-open", has_text="What produces this?").first.click()
        tab_active(pg, "sources")
        pg.wait_for_selector("#src-list li")
        head = pg.inner_text("#src-head")
        assert "set A" in head and "L3" in head and "2.00" in head
        assert "accounts for 100% of the finding (rounding 0.4%)" in head
        assert "16 runs" in head
        assert pg.locator("#src-list li").count() == min(40, n_comps)
        first = pg.locator("#src-list li").first
        assert "L2.H0" in first.inner_text() and "name mover" in first.inner_text() and "45%" in first.inner_text()
        assert "not tested" in first.inner_text()
        assert pg.locator("#src-depth g.depth-layer").count() == 3  # decoder layers 0..2
        assert pg.is_visible("text=Direct contribution misses indirect effects; ablation counts them, net of how much "
                             "the other tokens move.")
        assert pg.is_hidden("#src-warning")  # not sampled
        pg.click("#src-all")
        assert pg.locator("#src-list li").count() == n_comps
        first.locator("button:has-text('Look closer in llm_tools')").click()
        pg.wait_for_function("document.querySelector('#src-list li .src-copied')?.textContent.includes('L2.H0')")
        copied = first.locator(".src-copied").inner_text()
        assert "L2.H0 — DeltaNet memory (port 8793): question" in copied, copied  # layer 2 is linear
        # ablation: a job, followed by the page, then both bars and the disagreement mark
        pg.fill("#src-top", "5")
        assert "top 5" in pg.inner_text("#src-ablate")
        pg.click("#src-ablate")
        pg.wait_for_selector("#src-list li .src-flag", timeout=10000)
        assert pg.locator("#src-list li .src-flag").count() == 1
        assert pg.locator("#src-list li .src-abl.tested").count() == 5
        assert "not tested" in pg.locator("#src-list li").nth(6).inner_text()
        assert "8 member runs" in pg.inner_text("#src-head")
        warn = pg.locator("#src-head .src-abl-warning")
        assert warn.is_visible() and warn.inner_text() == ("No other tokens to compare against: effects may include "
                                                           "shifts of every token.")
        # the saved results: the stale label result is greyed with its sentence
        pg.click("#src-saved-box summary")  # folded while a result is shown
        stale = pg.locator("#src-saved li.stale")
        assert stale.count() == 1 and "the finding has changed since; run it again" in stale.inner_text()
        pg.click("#tab-map")
        tab_active(pg, "map")
    check(browser, app, act)


def test_sources_job_disables_buttons_and_409_keeps_result(browser, app_with_sources, monkeypatch):
    """While a sources job started from this page runs, every "What produces this?" button is disabled (with the
    reason as its title) and enabled again when it ends; the sampled result's warning shows above the list. A 409 from
    POST /sources leaves the result shown in place, with the server's sentence as its note."""
    import numpy as np
    from latent_views import sources
    app, store, eid, finding, reset = app_with_sources
    gate = threading.Event()
    warning = ("The sampled runs give a finding size far from the whole finding's (F = 2, whole: 5); read the shares "
               "with care.")

    def direct(rt, ds, store_, eid_, finding_, members, progress=lambda d, t: None, **kw):
        gate.wait(20)
        progress(1, 1)
        np.savez(sources.means_path(store_, eid_, finding_.key()), x=np.zeros(1))
        return {"finding": finding_.to_dict(), **fake_sources_result(), "sampled": True, "F_all": 5.0,
                "warning": warning}
    monkeypatch.setattr(sources, "direct", direct)
    refusal = "A job is running (experiment 'x', capture) and holds the GPU; wait for it to finish."

    def act(pg, url, w):
        reset()
        gate.clear()
        for p in store.cache_dir(eid).glob("sources-label-*"):
            p.unlink()
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.fill("#layer", "3")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        pg.wait_for_selector("#readout button.src-open", state="attached")
        pg.locator("#readout button.src-open").first.click()  # set A: a saved result
        pg.wait_for_selector("#src-list li")
        assert "set A" in pg.inner_text("#src-head")

        def refuse(route):
            if route.request.method == "POST":
                route.fulfill(status=409, content_type="application/json", body=json.dumps({"detail": refusal}))
            else:
                route.continue_()
        pg.route(f"**/api/experiments/{eid}/sources", refuse)
        pg.click("#tab-map")
        pg.locator("#labels button.src-open").first.click()  # label lab: refused
        tab_active(pg, "sources")
        pg.wait_for_function("t => document.getElementById('src-ablate-note').textContent.includes(t)", arg=refusal)
        assert "set A" in pg.inner_text("#src-head") and pg.is_visible("#src-body")
        assert pg.locator("#src-list li").count() > 0 and "L2.H0" in pg.locator("#src-list li").first.inner_text()
        pg.unroute(f"**/api/experiments/{eid}/sources")

        pg.click("#tab-map")
        pg.locator("#labels button.src-open").first.click()  # label lab: a direct job, held by the gate
        tab_active(pg, "sources")
        pg.wait_for_function("document.getElementById('src-status').textContent.includes('Measuring')")
        pg.click("#tab-map")
        btns = pg.locator(".src-open")
        assert btns.count() >= 2
        for i in range(btns.count()):
            assert btns.nth(i).is_disabled(), i
            if btns.nth(i).is_visible():
                assert btns.nth(i).get_attribute("title") == "A sources job is running"
        gate.set()
        pg.wait_for_function("[...document.querySelectorAll('.src-open')].every(b => !b.disabled)", timeout=10000)
        assert pg.locator("#labels button.src-open").first.get_attribute("title") != "A sources job is running"
        pg.click("#tab-sources")
        pg.wait_for_function("document.getElementById('src-head').textContent.includes('label lab')")
        assert pg.is_visible("#src-warning") and pg.inner_text("#src-warning") == warning
        assert pg.locator("#src-warning + #src-list-head").count() == 1  # above the list
    check(browser, app, act, allow=("status of 409",))


def test_sources_tab_hidden_without_results(browser, app):
    app, store, eid = app

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.wait_for_timeout(300)
        assert pg.is_hidden("#tab-sources")
    check(browser, app, act)


def test_similarity_tab(browser, app_with_discovery, make_experiment):
    app, store, eid = app_with_discovery
    other, _ = make_experiment(store, name="elsewhere", seed=5, sets={n: [f"question {i}" for i in range(4)] for n in "XY"})
    note = ("Similar directions mean the residual stream moves the same way for both findings at this layer; it does "
            "not mean the same components produce them.")

    def act(pg, url, w):
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.fill("#layer", "3")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        pg.click("#tab-similarity")
        tab_active(pg, "similarity")
        pg.wait_for_selector("#sim-pairs li")
        pg.wait_for_function("window.__lv.simGeom")
        n0 = pg.evaluate("window.__lv.simDrawn")
        pg.emulate_media(color_scheme="light" if pg.evaluate("matchMedia('(prefers-color-scheme: dark)').matches") else "dark")
        pg.wait_for_function("n => window.__lv.simDrawn > n", arg=n0)  # the theme changed: the grid is redrawn
        assert pg.is_visible("#sim-grid") and pg.locator("#sim-pairs li").count() >= 1
        assert note in pg.inner_text("#sim-note")
        assert "↔" in pg.inner_text("#sim-pairs li")
        assert re.search(r": -?\d\.\d\d$", pg.inner_text("#sim-pairs li").strip())
        names = pg.evaluate("window.__lv.simRows")
        assert not any("elsewhere" in n for n in names)
        opts = pg.locator("#sim-other option").all_inner_texts()
        assert opts[0] == "Compare with: none" and "elsewhere" in opts and "synthetic" not in opts[1:]
        late, _ = make_experiment(store, name="latecomer", seed=6)  # finished after the page loaded its list
        pg.click("#tab-map")
        tab_active(pg, "map")
        pg.click("#tab-similarity")
        tab_active(pg, "similarity")
        pg.wait_for_function("[...document.querySelectorAll('#sim-other option')].some(o => o.value === '%s')" % late)
        calls = []
        pg.on("request", lambda r: calls.append(r.url) if "/similarity?" in r.url else None)
        for v in ("1", "2", "1", "2"):  # a slider drag: one request once it settles
            pg.evaluate("v => { const l = document.getElementById('layer'); l.value = v; "
                        "l.dispatchEvent(new Event('input', {bubbles: true})); }", v)
        pg.wait_for_timeout(700)
        assert len(calls) == 1 and "layer=2" in calls[0]
        pg.evaluate("() => { const l = document.getElementById('layer'); l.value = 3; "
                    "l.dispatchEvent(new Event('input', {bubbles: true})); }")
        pg.wait_for_selector("#sim-pairs li")
        pg.select_option("#sim-other", other)
        pg.wait_for_function("window.__lv.simRows.some(n => n.includes('elsewhere'))")
        pg.locator("#sim-pairs li button").first.click()
        pg.wait_for_selector("#sim-pair .sim-card")
        assert pg.locator("#sim-pair .sim-card").count() == 2
        assert pg.locator("#sim-pair button:has-text('What produces this?')").count() + \
            pg.locator("#sim-pair :text('open the other experiment')").count() >= 1
        g = pg.evaluate("window.__lv.simGeom")  # click the first off-diagonal cell
        box = pg.locator("#sim-grid").bounding_box()
        pg.mouse.click(box["x"] + g["x0"] + 1.5 * g["cell"], box["y"] + g["y0"] + 0.5 * g["cell"])
        assert pg.locator("#sim-pair .sim-card").count() == 2
        pg.select_option("#sim-other", "")
        pg.wait_for_function("!window.__lv.simRows.some(n => n.includes('elsewhere'))")
        pg.locator("#sim-pairs li button").first.click()
        assert pg.locator("#sim-pair button:has-text('What produces this?')").count() == 2
        pg.locator("#sim-pair button:has-text('What produces this?')").first.click()
        tab_active(pg, "sources")
        pg.click("#tab-map")
        tab_active(pg, "map")
        pg.fill("#layer", "0")
        pg.dispatch_event("#layer", "input")
        pg.click("#tab-similarity")
        tab_active(pg, "similarity")
        pg.wait_for_function("document.getElementById('sim-status').textContent === 'Pick a layer above 0.'")
        assert pg.is_hidden("#sim-grid")
    check(browser, app, act, allow=("status of 409",))


def test_similarity_tab_closes_for_experiment_not_done(browser, app_with_interrupted):
    app, store, make = app_with_interrupted

    def act(pg, url, w):
        if not any(e["status"] == "interrupted" for e in store.list()):
            make(store, name="cut short", status="running", seed=3)
            store.mark_interrupted()
        bad, = [e["id"] for e in store.list() if e["status"] == "interrupted"]
        good = next(e["id"] for e in store.list() if e["status"] == "done")
        pg.goto(url)
        pg.select_option("#experiment", good)
        view_shown(pg)
        pg.fill("#layer", "3")
        pg.dispatch_event("#layer", "input")
        pg.click("#tab-similarity")
        tab_active(pg, "similarity")
        pg.wait_for_function("window.__lv.simRows.length > 0")
        pg.select_option("#experiment", bad)
        pg.wait_for_function("window.__lv.tab === 'map'")
        assert pg.is_hidden("#tab-similarity") and pg.is_hidden("#pane-similarity")
        pg.wait_for_timeout(300)
    check(browser, app, act)


def test_replay_button(browser, synthetic_store, make_experiment):
    store, eid, _ = synthetic_store
    doc = store._read(eid)
    doc["spec"]["model"] = "other/model"
    store._write(eid, doc)
    mine, _ = make_experiment(store, name="mine", seed=3)  # this server's model: nothing to replay

    class Tok:
        apply_chat_template = staticmethod(stub_template)

        def __len__(self):
            return 1000

        def decode(self, ids):
            return "".join(f"t{i - 100}" for i in ids)
    rt = stub_rt()
    rt.tok = Tok()

    class ReplayJobs(FakeJobs):
        def start_replay(self, source):
            return self.start(SimpleNamespace(name=f"replay: {source}"))
    app = server.make_app(rt, store, ReplayJobs(store, make_experiment))

    def act(pg, url, w):
        pg.goto(url)
        view_shown(pg)
        pg.select_option("#experiment", mine)
        pg.wait_for_function(f"window.__lv.eid === '{mine}'")
        assert pg.is_hidden("#replay")
        pg.select_option("#experiment", eid)
        pg.wait_for_function(f"window.__lv.eid === '{eid}'")
        pg.wait_for_selector("#replay", state="visible")
        assert pg.inner_text("#replay") == f"Replay through {MODEL}"
        pg.click("#replay")
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture')")
        pg.wait_for_function("window.__lv.detail && window.__lv.detail.spec.name.startsWith('replay: ')",
                             timeout=10000)
    check(browser, app, act)


def add_replay(store, eid, model="replay/model-9B", discover_it=True):
    """A replay of eid: identical token table, other states, another model, with discovery for k 8 and 16."""
    from latent_views.dataset import Dataset
    from latent_views.discovery import discover
    from tests.conftest import _make_experiment
    rep, _ = _make_experiment(store, name="rep", seed=2, model=model)
    doc = store._read(rep)
    doc["spec"]["replay_of"] = eid
    store._write(rep, doc)
    if discover_it:
        discover(Dataset.open(store, rep), store, rep, ks=(8, 16), variant="token")
    return rep


def set_layer(pg, k):
    pg.evaluate("v => { const l = document.getElementById('layer'); l.value = v; "
                "l.dispatchEvent(new Event('input', {bubbles: true})); }", k)


def test_models_tab(browser, app_with_discovery, make_experiment):
    app, store, eid = app_with_discovery
    lone, _ = make_experiment(store, name="lone", seed=9)
    reps = [add_replay(store, eid)]
    note = (f"Both models read exactly the same text: {MODEL}'s own answers. A cluster with no counterpart is "
            "something replay/model-9B does not group, even when given the same words.")
    n_points = store.meta(eid)["n_points"]

    def act(pg, url, w):
        if not any(e["id"] == reps[0] for e in store.list()):  # the first viewport deleted it
            reps[0] = add_replay(store, eid)
        rep = reps[0]
        pg.goto(url)
        pg.select_option("#experiment", lone)  # no replay: no tab
        view_shown(pg)
        pg.wait_for_timeout(300)
        assert pg.is_hidden("#tab-models")
        pg.select_option("#experiment", rep)  # a replay is not replayed itself
        view_shown(pg)
        pg.wait_for_timeout(300)
        assert pg.is_hidden("#tab-models")
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.wait_for_selector("#tab-models:visible")
        pg.fill("#layer", "2")
        pg.dispatch_event("#layer", "input")
        view_shown(pg)
        pg.click("#tab-models")
        tab_active(pg, "models")
        pg.wait_for_selector("#mod-list li")
        assert "replay/model-9B" in pg.inner_text("#mod-title")
        assert note in pg.inner_text("#mod-note")
        assert pg.locator("#mod-strip button").count() == n_points
        assert pg.is_hidden("#mod-replay")  # one replay: no picker
        n = pg.locator("#mod-list li.mod-cluster").count()
        assert n >= 1 and pg.locator("#mod-list .verdict").count() == n
        assert pg.evaluate("window.__lv.modRows.length") == n
        assert pg.locator("#mod-list li").first.locator(".c-key:has-text('best match')").count() == 1
        rows = pg.evaluate("window.__lv.modRows")
        have = pg.evaluate("""async (a) => {
          const r = await (await fetch(`api/experiments/${a.eid}/comparison?replay=${a.rep}&layer=2`)).json();
          return r.clusters.filter((c) => c.source_readable && c.source_readable.acc != null).length;
        }""", {"eid": eid, "rep": rep})
        assert pg.locator("#mod-list .c-key:has-text('source model')").count() == have
        pg.locator("#mod-list li button:has-text('Show on map')").first.click()
        tab_active(pg, "map")
        pg.wait_for_function("window.__lv.marked.length > 0")
        pg.click("#tab-models")
        tab_active(pg, "models")
        pg.wait_for_selector("#mod-list li")
        pg.locator("#mod-strip button[data-layer='1']").click()  # the strip moves the map's layer
        pg.wait_for_function("window.__lv.layer === 1")
        pg.wait_for_function("document.querySelector('#mod-layer').textContent === 'at L1'")
        set_layer(pg, 0)
        pg.wait_for_function("document.getElementById('mod-status').textContent === 'Pick a layer above 0.'")
        assert pg.locator("#mod-list li").count() == 0
        set_layer(pg, 2)
        pg.wait_for_selector("#mod-list li")
        pg.click("#tab-discovery")
        pg.click("#disc-k button[data-k='32']")  # no discovery file for k 32 in either experiment
        pg.click("#tab-models")
        tab_active(pg, "models")
        pg.wait_for_function("document.getElementById('mod-status').textContent.includes('no discovery for token, k 32')")
        assert pg.locator("#mod-list li").count() == 0
        pg.click("#tab-discovery")
        pg.click("#disc-k button[data-k='8']")
        pg.click("#tab-models")
        pg.wait_for_selector("#mod-list li")
        pg.evaluate("rep => fetch(`api/experiments/${rep}`, {method: 'DELETE'})", rep)  # the replay goes away
        pg.click("#tab-map")
        pg.click("#tab-models")
        pg.wait_for_function("document.getElementById('mod-status').textContent.includes('no longer available')")
        assert pg.locator("#mod-list li").count() == 0 and pg.locator("#mod-strip button").count() == 0
    check(browser, app, act, allow=("status of 400",))


# ---- UMAP map ---------------------------------------------------------------------------------------------------

UMAP_NOTE = ("UMAP keeps neighbours, not distances: the space between groups means nothing. "
             "Positions carry over from layer to layer, so movement is change.")
UMAP_INSTALL = "UMAP needs cuML (the umap dependency group): run uv sync, then restart the server"


@pytest.fixture
def fake_umap(monkeypatch):
    """cuML stand-in: the first three of the 50 reduced columns (as in test_server.py)."""
    import numpy as np
    from latent_views import umap_layout
    monkeypatch.setattr(umap_layout, "_fit", lambda X, init: np.asarray(X[:, :3], np.float32))
    monkeypatch.setattr(umap_layout, "_free_gpu_pools", lambda: None)
    monkeypatch.setattr(umap_layout, "available", lambda: True)
    return umap_layout


def drop_layouts(store, eid):
    for f in store.cache_dir(eid).glob("umap-*"):
        f.unlink()


def make_layouts(store, eid):
    from latent_views import umap_layout
    from latent_views.dataset import Dataset
    umap_layout.compute_layouts(Dataset.open(store, eid), store, eid)


def umap_shown(pg, layer=None):
    cond = "window.__lv.view && window.__lv.view.projection === 'umap' && window.__lv.projection === 'umap'"
    if layer is not None:
        cond += f" && window.__lv.view.layer === {layer} && window.__lv.layer === {layer}"
    pg.wait_for_function(cond)


def test_umap_switch(browser, synthetic_store, fake_umap):
    store, eid, _ = synthetic_store
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        drop_layouts(store, eid)
        pg.goto(url)
        pg.evaluate("localStorage.removeItem('lv-projection')")
        pg.reload()
        view_shown(pg)
        assert pg.get_attribute("#proj-pca", "aria-pressed") == "true"
        assert pg.evaluate("window.__lv.projection") == "pca"
        assert pg.is_enabled("#proj-umap") and pg.is_hidden("#umap-compute") and pg.is_hidden("#umap-note")
        pg.click("#proj-umap")
        pg.wait_for_selector("#umap-compute", state="visible")
        assert pg.inner_text("#umap-compute") == "Compute UMAP layout"
        assert pg.evaluate("window.__lv.view") is None
        pg.click("#umap-compute")
        umap_shown(pg)
        assert pg.is_hidden("#umap-compute")
        assert pg.inner_text("#umap-note") == UMAP_NOTE
        assert pg.get_attribute("#proj-umap", "aria-pressed") == "true"
        assert pg.evaluate("window.__lv.view.rows.length") == 96
        pg.click("#mode-run")  # the layouts of both modes were made by the one job
        pg.wait_for_function("window.__lv.view && window.__lv.view.mode === 'run' && "
                             "window.__lv.view.projection === 'umap'")
        pg.reload()  # the choice is remembered
        pg.wait_for_selector("#map canvas")
        umap_shown(pg)
        assert pg.evaluate("localStorage.getItem('lv-projection')") == "umap"
        pg.click("#proj-pca")
        pg.wait_for_function("window.__lv.view && !window.__lv.view.projection && window.__lv.projection === 'pca'")
        assert pg.is_hidden("#umap-note")
        assert pg.evaluate("localStorage.getItem('lv-projection')") == "pca"
    check(browser, app, act)


def test_umap_disabled_without_cuml(browser, synthetic_store):
    store, eid, _ = synthetic_store  # conftest: cuML unavailable
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        pg.goto(url)
        pg.evaluate("localStorage.setItem('lv-projection', 'umap')")  # a remembered choice cannot be honored
        pg.reload()
        view_shown(pg)
        assert pg.is_disabled("#proj-umap")
        assert pg.get_attribute("#proj-umap", "title") == UMAP_INSTALL
        assert pg.evaluate("window.__lv.projection") == "pca"
        assert pg.get_attribute("#proj-pca", "aria-pressed") == "true"
    check(browser, app, act)


def test_glide_between_layers(browser, synthetic_store, make_experiment, fake_umap):
    store, eid, _ = synthetic_store
    other, _ = make_experiment(store, name="other", seed=5)
    make_layouts(store, eid)
    make_layouts(store, other)
    app = server.make_app(stub_rt(), store)
    glides = "window.__lv.glides"

    def act(pg, url, w):
        pg.goto(url)
        pg.evaluate("localStorage.setItem('lv-projection', 'umap')")
        pg.reload()
        pg.select_option("#experiment", eid)
        umap_shown(pg, 0)
        pg.emulate_media(reduced_motion="no-preference")
        assert pg.evaluate(glides) == 0  # placing a first view is not a glide
        set_layer(pg, 1)
        umap_shown(pg, 1)
        assert pg.evaluate(glides) == 1
        pg.wait_for_function("!window.__lv.gliding()")
        got = pg.evaluate("""() => { const v = window.__lv.view, p = window.__lv.positions();
            return [0, 7, 40].map((i) => [0, 1, 2].map((j) =>
              [p[3 * i + j], (v.coords[3 * i + j] - v.center[j]) * v.scale])); }""")
        for pairs in got:
            for a, b in pairs:
                assert abs(a - b) < 1e-4, got  # settled on the new layer's positions
        pg.click("#mode-run")
        pg.wait_for_function("window.__lv.view && window.__lv.view.mode === 'run'")
        assert pg.evaluate(glides) == 1  # another mode: other rows, placed directly
        pg.click("#proj-pca")
        pg.wait_for_function("window.__lv.view && !window.__lv.view.projection && window.__lv.view.mode === 'run'")
        assert pg.evaluate(glides) == 1  # a projection switch is not a layer move
        set_layer(pg, 2)
        pg.wait_for_function("window.__lv.view.layer === 2")
        assert pg.evaluate(glides) == 2  # PCA glides too
        pg.select_option("#experiment", other)
        pg.wait_for_function(f"window.__lv.eid === '{other}' && window.__lv.view && window.__lv.view.layer === 2")
        assert pg.evaluate(glides) == 2  # another experiment
        pg.emulate_media(reduced_motion="reduce")
        set_layer(pg, 3)
        pg.wait_for_function("window.__lv.view.layer === 3")
        assert pg.evaluate(glides) == 2  # reduced motion: no glide
        pg.emulate_media(reduced_motion="no-preference")
    check(browser, app, act)


def test_umap_too_few_runs(browser, make_experiment, tmp_path, fake_umap):
    from latent_views.store import Store
    store = Store(tmp_path / "data")
    small, _ = make_experiment(store, name="small", samples=2, sets={"A": ["q0"], "B": ["q0"]})  # 4 runs, 24 tokens
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        drop_layouts(store, small)
        pg.goto(url)
        pg.evaluate("localStorage.setItem('lv-projection', 'umap')")
        pg.reload()
        pg.select_option("#experiment", small)
        pg.wait_for_selector("#umap-compute", state="visible")  # 24 tokens are enough
        pg.click("#umap-compute")
        umap_shown(pg)
        pg.click("#mode-run")
        pg.wait_for_function("document.getElementById('umap-msg').textContent.includes('too few points for UMAP')")
        assert pg.is_hidden("#umap-compute") and pg.evaluate("window.__lv.view") is None
        pg.click("#mode-token")
        umap_shown(pg)
        assert pg.is_hidden("#umap-msg")
    check(browser, app, act)


def test_umap_layout_made_elsewhere_appears(browser, synthetic_store, fake_umap, monkeypatch):
    """A job on the open experiment (started from another tab, say) that makes its layouts refreshes the page."""
    store, eid, _ = synthetic_store
    import numpy as np

    def slow(X, init):  # long enough for the page's one-second poll to see the job
        time.sleep(0.4)
        return np.asarray(X[:, :3], np.float32)
    monkeypatch.setattr(fake_umap, "_fit", slow)
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        drop_layouts(store, eid)
        pg.goto(url)
        pg.evaluate("localStorage.setItem('lv-projection', 'umap')")
        pg.reload()
        pg.wait_for_selector("#umap-compute", state="visible")
        assert pg.get_attribute("#dim-2", "title").startswith("UMAP 1")
        pg.evaluate("fetch('api/experiments/' + window.__lv.eid + '/umap', {method: 'POST'})")
        umap_shown(pg)
        assert pg.evaluate("Object.values(window.__lv.detail.umap).every(Boolean)")
        pg.click("#proj-pca")
        pg.wait_for_function("window.__lv.view && !window.__lv.view.projection")
        assert pg.get_attribute("#dim-2", "title").startswith("PC1")
    check(browser, app, act)


def test_umap_job_failure_shown(browser, synthetic_store, fake_umap, monkeypatch):
    store, eid, _ = synthetic_store

    def boom(X, init):
        raise RuntimeError("out of memory in cuML")
    monkeypatch.setattr(fake_umap, "_fit", boom)
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        drop_layouts(store, eid)
        pg.goto(url)
        pg.evaluate("localStorage.setItem('lv-projection', 'umap')")
        pg.reload()
        pg.click("#umap-compute")
        pg.wait_for_function("document.getElementById('umap-msg').textContent.includes('out of memory in cuML')")
        assert pg.is_visible("#umap-compute")
        pg.select_option("#experiment", eid)  # opening an experiment clears the old error
        pg.wait_for_function("document.getElementById('umap-msg').hidden")
    check(browser, app, act)


# ---- the Anomalies tab --------------------------------------------------------------------------------------------

def compute_b(store, eid):
    from latent_views.anomaly import save_b, score_b
    from latent_views.dataset import Dataset
    ds = Dataset.open(store, eid)
    save_b(store, eid, score_b(ds), ds)


def save_c_by_hand(store, eid, rt):
    """C arrays by hand (no lens): one token with the lowest B peak gets a C score far above the rest."""
    import numpy as np
    from latent_views import depth_profile
    from latent_views.anomaly import load_b
    from latent_views.dataset import Dataset
    ds = Dataset.open(store, eid)
    b = load_b(store, eid, ds)[1]
    rows = b["rows"]
    n, P = len(rows), ds.n_points
    score = np.full(n, 0.1, np.float32)
    score[int(np.nanargmin(b["peak"]))] = 50.0
    arrays = {"rows": rows, "deciding": rows - 1, "top1": np.zeros((n, P), np.int32),
              "top1_p": np.ones((n, P), np.float16), "entropy": np.ones((n, P), np.float16),
              "norm": np.ones((n, P), np.float16), "step": np.ones((n, P - 1), np.float16),
              "settle": np.full(n, P - 1, np.int16), "flips": np.zeros(n, np.int16),
              "z_settle": score, "z_flips": score, "z_step": score, "z_norm": score, "score": score,
              "driver": np.full(n, 3, np.int8), "sampled_not_top": np.zeros(n, bool),
              "count": np.full(n, 4, np.int32), "units": np.full(n, 3, np.int32), "borrowed": np.ones(n, bool)}
    kind = "tuned" if depth_profile._lens_mtime(rt) is not None else "logit"
    depth_profile.save_c(store, eid, arrays, ds, rt, depth_profile.Lens(kind))


def test_anomalies_tab(browser, synthetic_store):
    store, eid, _ = synthetic_store
    compute_b(store, eid)
    rt = stub_rt()
    rt.tok.decode = lambda ids: f"w{ids[0]}"
    save_c_by_hand(store, eid, rt)
    app = server.make_app(rt, store)

    def act(pg, url, w):
        reset_labels(pg, url, eid)
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-anomalies")
        tab_active(pg, "anomalies")
        pg.wait_for_function("document.getElementById('an-status').textContent !== '' || window.__lv.anRows > 0")
        pg.wait_for_selector("#an-table tbody tr")
        assert pg.locator("#an-table tbody tr").count() >= 1
        c_rows = pg.locator("#an-table tbody tr", has_text="· C 4b")
        assert c_rows.count() >= 1 and c_rows.first.locator("td").nth(3).inner_text() in ("C", "B+C")
        head = pg.inner_text("#an-head")
        assert "overlap" in head or "agreement" in head
        assert "How to read this" in pg.inner_text("#an-note")
        pg.select_option("#an-percentile", "95")
        pg.select_option("#an-sort", "surprisal")
        pg.wait_for_selector("#an-table tbody tr")
        pg.locator("#an-table tbody tr").first.click()
        pg.wait_for_selector("#an-detail svg polyline")
        n = len(pg.evaluate("window.__lv.labels"))
        pg.click("#an-save")
        pg.wait_for_function("n => window.__lv.labels.length === n + 1", arg=n)
        pg.wait_for_selector("#an-detail button:has-text('What produces this?')")
        brk = pg.evaluate("window.__lv.anBreak")
        sp = pg.evaluate("window.__lv.anSel")
        pg.evaluate("v => { const l = document.getElementById('layer'); l.value = v; "  # differs from the break layer
                    "l.dispatchEvent(new Event('input', {bubbles: true})); }", 0 if brk != 0 else 1)
        pg.click("#an-open")
        pg.wait_for_timeout(400)  # past the layer change's delayed text reload
        pg.wait_for_function("window.__lv.selected != null")
        pg.wait_for_function("b => window.__lv.layer === b", arg=brk)
        pg.wait_for_function("r => document.querySelector('#text .hl[data-row=\"' + "
                             "(window.__lv.runById.get(r.run).first_row + r.start) + '\"]')", arg=sp)
    check(browser, app, act)


def test_anomalies_tab_offers_compute(browser, synthetic_store):
    store, eid, _ = synthetic_store
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        for f in store.cache_dir(eid).glob("anomaly-b.*"):  # the first width computed it
            f.unlink()
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-anomalies")
        tab_active(pg, "anomalies")
        pg.wait_for_selector("#an-compute-b")
        assert "Not computed yet" in pg.inner_text("#an-status")
        seen = []
        pg.on("request", lambda r: seen.append(r.url) if "/anomalies" in r.url and r.method == "POST" else None)
        pg.click("#an-compute-b")
        pg.wait_for_selector("#an-table tbody tr", timeout=20000)
        assert seen
    check(browser, app, act)


def test_anomalies_b_failure_shown(browser, synthetic_store, monkeypatch):
    store, eid, _ = synthetic_store
    from latent_views import jobs

    def boom(ds, progress=None):
        raise RuntimeError("scoring blew up")
    monkeypatch.setattr(jobs, "score_b", boom)
    app = server.make_app(stub_rt(), store)

    def act(pg, url, w):
        for f in store.cache_dir(eid).glob("anomaly-b.*"):
            f.unlink()
        pg.goto(url)
        pg.select_option("#experiment", eid)
        view_shown(pg)
        pg.click("#tab-anomalies")
        pg.click("#an-compute-b")
        pg.wait_for_function("document.getElementById('an-actions').textContent.includes('scoring blew up')")
        assert pg.is_visible("#an-compute-b")
    check(browser, app, act)
