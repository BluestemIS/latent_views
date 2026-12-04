import json

import numpy as np

from latent_views.anomaly_spans import CAUTION, TEMPLATE, build_spans, span_detail, span_list, split_half
from latent_views.dataset import Dataset
from latent_views.store import Store


def _ds(tmp_path, make_experiment, **kw):
    store = Store(tmp_path)
    eid, _ = make_experiment(store, **kw)
    return store, eid, Dataset.open(store, eid)


def _b(ds, peaks=None, **over):
    """B arrays by hand: peaks maps (run, pos) -> value; every other generated token gets 0.1."""
    t = ds.tokens
    rows = np.flatnonzero(ds.generated()).astype(np.int64)
    peak = np.full(len(rows), 0.1, np.float32)
    for (run, pos), v in (peaks or {}).items():
        peak[np.flatnonzero((t.run[rows] == run) & (t.pos[rows] == pos))] = v
    P = ds.n_points
    z = np.zeros((len(rows), P), np.float16)
    z[:, 1:] = peak[:, None] * 0.5
    z[:, -1] = peak
    b = {"rows": rows, "z": z, "peak": peak, "count": np.full(len(rows), 7, np.int32),
         "units": np.full(len(rows), 6, np.int32), "borrowed": np.zeros(len(rows), bool),
         "peak_h1": peak.copy(), "peak_h2": peak.copy()}
    b.update(over)
    return b


def _full(ds, b, key="peak"):
    out = np.full(len(ds.tokens), np.nan, np.float32)
    out[b["rows"]] = b[key]
    return out


def _c(ds, scores=None, lens="tuned"):
    t = ds.tokens
    rows = np.flatnonzero(ds.generated()).astype(np.int64)
    n, P = len(rows), ds.n_points
    score = np.full(n, 0.1, np.float32)
    for (run, pos), v in (scores or {}).items():
        score[np.flatnonzero((t.run[rows] == run) & (t.pos[rows] == pos))] = v
    return {"rows": rows, "top1": np.full((n, P), 5, np.int32), "entropy": np.full((n, P), 1.5, np.float16),
            "norm": np.ones((n, P), np.float16), "step": np.ones((n, P - 1), np.float16),
            "settle": np.full(n, 2, np.int16), "score": score, "driver": np.full(n, 1, np.int8),
            "sampled_not_top": np.zeros(n, bool), "count": np.full(n, 11, np.int32),
            "units": np.full(n, 5, np.int32), "borrowed": np.zeros(n, bool), "lens": lens}


def test_span_merging_bridges_one_gap(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    one = build_spans(ds, _full(ds, _b(ds, {(0, 4): 9, (0, 6): 9})), None, 99.9)
    assert [(s["run"], s["start"], s["end"]) for s in one if s["run"] == 0] == [(0, 4, 6)]
    two = build_spans(ds, _full(ds, _b(ds, {(0, 4): 9, (0, 7): 9})), None, 99.9)
    assert [(s["start"], s["end"]) for s in two if s["run"] == 0] == [(4, 4), (7, 7)]


def test_c_only_tokens_surface_marked_C(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    b, c = _b(ds, {(0, 4): 9}), _c(ds, {(1, 5): 9})
    out = span_list(ds, b, c, percentile=99.9)
    by = {(s["run"], s["start"]): s for s in out["spans"]}
    assert by[(0, 4)]["by"] == "B" and by[(1, 5)]["by"] == "C"
    assert by[(1, 5)]["c"] == 9.0 and by[(1, 5)]["c_why"] == "flips" and by[(1, 5)]["entropy"] == 1.5
    assert out["header"]["lens"] == "tuned"
    assert out["runs"][1]["n_spans"] == 1
    json.dumps(out)
    assert all(s["by"] == "B" and s["c"] is None and s["entropy"] is None
               for s in span_list(ds, b, None, percentile=99.9)["spans"])


def test_recurs_counts_other_samples(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=2)
    t = ds.tokens
    assert t.sample[t.run == 1][0] == 1 and t.prompt[t.run == 0][0] == t.prompt[t.run == 1][0]
    out = span_list(ds, _b(ds, {(0, 5): 9, (1, 6): 9}), None, percentile=99.9)
    by = {s["run"]: s for s in out["spans"]}
    assert by[0]["recurs"] == "1/1" and by[1]["recurs"] == "1/1"
    out = span_list(ds, _b(ds, {(0, 5): 9}), None, percentile=99.9)
    assert out["spans"][0]["recurs"] == "0/1"
    _, _, one = _ds(tmp_path / "x", make_experiment, n_gen=8, samples=1)
    assert span_list(one, _b(one, {(0, 5): 9}), None, percentile=99.9)["spans"][0]["recurs"] is None


def test_leak_only_in_raw_sets(tmp_path, make_experiment):
    store, eid, _ = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    assert "<think>" in TEMPLATE
    ds = Dataset.open(store, eid)
    t = ds.tokens
    chat_row = int(np.flatnonzero((t.run == 0) & (t.pos == 5))[0])
    raw_run = int(np.flatnonzero(t.set == 1)[0] and t.run[np.flatnonzero(t.set == 1)[0]])
    raw_row = int(np.flatnonzero((t.run == raw_run) & (t.pos == 5))[0])
    t.text[chat_row] = "<think>"; t.text[raw_row] = "<think>"
    ds.sets[1].kind = "raw"
    out = span_list(ds, _b(ds, {(0, 5): 9, (raw_run, 5): 9}), None, percentile=99.9)
    by = {s["run"]: s for s in out["spans"]}
    assert by[0]["leak"] is False and by[raw_run]["leak"] is True


def test_replay_surprisal_none(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    out = span_list(ds, _b(ds, {(0, 5): 9}), None, percentile=99.9)
    assert abs(out["spans"][0]["surprisal"] - (-np.log(0.5))) < 1e-6
    ds.tokens.prob[:] = np.nan
    assert span_list(ds, _b(ds, {(0, 5): 9}), None, percentile=99.9)["spans"][0]["surprisal"] is None


def test_all_rare_gives_reason(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=4, samples=1)
    b = _b(ds)
    b["peak"][:] = np.nan
    out = span_list(ds, b, None)
    assert out["spans"] == [] and out["reason"].startswith("No token has a B score")
    assert out["header"]["thresholds"]["b"] is None


def test_empty_run_no_spans(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=6, samples=1, gen_lens={0: 0})
    out = span_list(ds, _b(ds, {(1, 5): 9}), None, percentile=99.9)
    assert out["spans"] and all(s["run"] != 0 for s in out["spans"]) and out["reason"] is None


def test_split_half_identical_halves_overlap_one(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    t = ds.tokens
    gen = np.flatnonzero(ds.generated())
    vals = np.random.default_rng(0).random(len(gen)).astype(np.float32)
    b = _b(ds, peak_h1=vals, peak_h2=vals.copy())
    ov, rho = split_half(ds, b)
    assert ov == 1.0 and abs(rho - 1.0) < 1e-9
    b2 = _b(ds, peak_h1=vals, peak_h2=-vals)
    assert split_half(ds, b2)[1] < -0.99
    assert CAUTION == 0.5


def test_span_detail(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    b = _b(ds, {(0, 4): 9, (0, 5): 9})
    d = span_detail(ds, b, None, 0, 4, 5, lambda i: f"w{i}", percentile=99.9)
    assert [x["pos"] for x in d["tokens"]] == [4, 5] and d["tokens"][0]["top1"] is None and d["break"] == 3
    d = span_detail(ds, b, _c(ds), 0, 4, 5, lambda i: f"w{i}", percentile=99.9)
    assert d["tokens"][0]["top1"] == ["w5"] * ds.n_points and len(d["tokens"][0]["step"]) == ds.n_points - 1
    json.dumps(d)


def test_split_half_matching_is_one_to_one(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=12, samples=1)
    gen = np.flatnonzero(ds.generated())
    t = ds.tokens
    def vec(pos_vals):
        v = np.full(len(gen), 0.1, np.float32)
        for pos, x in pos_vals.items():
            v[(t.run[gen] == 0) & (t.pos[gen] == pos)] = x
        return v
    # h1: three spans (4, 7, 14); h2: a long span 4..8 and a separate one at 11. Many-to-one would give 1.0.
    h1 = vec({4: 9, 7: 9, 14: 9})
    h2 = vec({**{p: 9 for p in range(4, 9)}, 11: 9})
    ov, _ = split_half(ds, _b(ds, peak_h1=h1, peak_h2=h2))
    assert ov == 0.5
    h3 = vec({4: 9, 7: 9, 10: 9})
    h4 = vec({4: 9, 5: 9, 6: 9})  # one span 4..6 overlapping only the first of three
    ov, _ = split_half(ds, _b(ds, peak_h1=h3, peak_h2=h4))
    assert ov == 1.0


def test_split_half_one_empty_is_zero_both_empty_unknown(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    n = int(ds.generated().sum())
    nan = np.full(n, np.nan, np.float32)
    some = np.full(n, 0.1, np.float32); some[3] = 9
    assert split_half(ds, _b(ds, peak_h1=some, peak_h2=nan))[0] == 0.0
    ov, rho = split_half(ds, _b(ds, peak_h1=nan, peak_h2=nan.copy()))
    assert np.isnan(ov) and np.isnan(rho)
    out = span_list(ds, _b(ds, {(0, 5): 9}, peak_h1=nan, peak_h2=nan.copy()), None, percentile=99.9)
    h = out["header"]
    assert out["spans"] and h["overlap"] is None and h["spearman"] is None
    assert h["agreement_unknown"] is True and h["caution"] is True
    ok = span_list(ds, _b(ds, {(0, 5): 9}), None, percentile=99.9)["header"]
    assert ok["agreement_unknown"] is False and ok["caution"] is False


def test_span_c_count(tmp_path, make_experiment):
    _, _, ds = _ds(tmp_path, make_experiment, n_gen=8, samples=1)
    t = ds.tokens
    b = _b(ds, {(0, 4): 9})
    b["units"][(t.run[b["rows"]] == 0) & (t.pos[b["rows"]] == 4)] = 3
    c = _c(ds, {(1, 5): 9})
    at = (t.run[c["rows"]] == 1) & (t.pos[c["rows"]] == 5)
    c["count"][at] = 2; c["borrowed"][at] = True
    by = {(s["run"], s["start"]): s for s in span_list(ds, b, c, percentile=99.9)["spans"]}
    assert by[(1, 5)]["c_count"] == 2 and by[(1, 5)]["c_borrowed"] is True
    assert by[(0, 4)]["c_count"] == 11 and by[(0, 4)]["c_borrowed"] is False
    assert by[(0, 4)]["units"] == 3 and by[(1, 5)]["units"] == 6
    for s in span_list(ds, b, None, percentile=99.9)["spans"]:
        assert s["c_count"] is None and s["c_borrowed"] is False
    json.dumps(by[(1, 5)])
