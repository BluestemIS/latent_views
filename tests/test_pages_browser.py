"""The page in headless Chromium, on a stub runtime over synthetic store experiments: the main interactions run, with
no console or page errors and no horizontal scroll, at desktop width (light) and phone width (dark).

Skipped without Playwright's Chromium (`uv run playwright install chromium` once).

    uv run pytest -m browser
"""
import asyncio
import socket
import threading
import time
from types import SimpleNamespace

import pytest

from latent_views import server

pytestmark = pytest.mark.browser
VIEWS = ((1400, "light"), (390, "dark"))
MODEL = "unsloth/Qwen3.5-2B"


def stub_rt(n_layers=3, d=16):
    """What make_app needs from a runtime when no model is touched (as in test_server.py)."""
    return SimpleNamespace(name=MODEL, lock=threading.RLock(), encode=lambda text: [0] * len(text.split()),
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
        run, p0, p1 = label_text_selection(pg, "test")
        assert p0 >= 3  # generated tokens only: the run's 3 prompt tokens come first
        labels = get_labels(pg, url, eid)
        assert [(lab["name"], lab["spans"]) for lab in labels] == [("test", [[run, p0, p1]])]
        assert not pg.is_visible("#label-dialog")
        readout_has(pg, "test")  # the views were recomputed: the label's separability is listed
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


def test_label_while_job_runs(browser, synthetic_store):
    """A labels PUT drops the cached views; while a job holds the GPU the recompute answers 409: the map shows the
    server's sentence, and the view comes back when the job ends."""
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
        jobs.busy, status["stage"] = True, "capture"
        label_text_selection(pg, "busy")
        pg.wait_for_function("document.getElementById('message').textContent.includes('A job is running')")
        assert pg.is_visible("#message")
        pg.wait_for_function("document.getElementById('job').textContent.includes('capture')")  # the poll saw it
        jobs.busy, status["stage"] = False, None
        pg.wait_for_function("!document.getElementById('message').textContent", timeout=10000)
        readout_has(pg, "busy")
        assert pg.evaluate("window.__lv.drawn") > 0
    check(browser, app, act, allow=("status of 409",))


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
