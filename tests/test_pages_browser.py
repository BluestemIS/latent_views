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
