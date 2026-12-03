import copy
import numpy as np
import pandas as pd
from ppl import build_signals, backtest, FeatureStore, load_dataset
from ppl.presets import preset_v3


def _spec(**b):
    s = preset_v3()
    s["period"].update(start="2018-01-02", is_end="2020-06-30")
    s["breadth"].update(on=True, min_obs=120, **b)
    return s


def test_breadth_range_and_no_lookahead(sample_dir):
    ds = load_dataset("sample", sample_dir)
    fs = FeatureStore(ds)
    mask = fs.tradable & fs.is_common
    for kind in ("trend", "net_adv", "above_ma", "hi_lo"):
        br = fs.breadth(kind, mask, "all")
        v = br.stack().dropna()
        assert len(v) > 100 and v.min() >= -100 and v.max() <= 100
    cut = ds.C.index[700]
    a = build_signals(fs, _spec(kind="trend", mode="gate", rule="quantile", off_below=0.3, on_above=0.5))
    ds2 = copy.deepcopy(ds)
    fut = ds2.C.index > cut
    for k in ("C", "H", "L", "TV"):
        df = getattr(ds2, k).astype("float64")          # 저메모리 모드의 float32 열에도 안전하게
        setattr(ds2, k, df)
        df.loc[fut] = df.loc[fut] * np.random.default_rng(3).uniform(0.5, 1.5, size=df.loc[fut].shape)
    b = build_signals(FeatureStore(ds2), _spec(kind="trend", mode="gate", rule="quantile", off_below=0.3, on_above=0.5))
    past = a.regime.index <= cut
    assert (a.regime.loc[past] == b.regime.loc[past]).all().all()
    assert (a.breadth.loc[past].fillna(-999) == b.breadth.loc[past].fillna(-999)).all().all()


def test_gate_and_scale_reduce_exposure(store):
    base = preset_v3()
    base["period"].update(start="2018-01-02", is_end="2020-06-30")
    r0, _ = backtest(store, build_signals(store, base), base)
    g = _spec(kind="above_ma", ma_n=50, mode="gate", rule="quantile", off_below=0.6, on_above=0.6)
    rg, _ = backtest(store, build_signals(store, g), g)
    sc = _spec(kind="above_ma", ma_n=50, mode="scale", scale_lo=0.5, scale_hi=0.9)
    sig = build_signals(store, sc)
    assert sig.exposure is not None and sig.exposure.min().min() >= 0 and sig.exposure.max().max() <= 1
    rs, _ = backtest(store, sig, sc)
    assert rg.gross.mean() <= r0.gross.mean() + 1e-9
    assert rs.gross.mean() <= r0.gross.mean() + 1e-9


def test_ratchet_and_new_blocks(store):
    s = preset_v3()
    s["period"].update(start="2018-01-02")
    s["exits"]["trailing_atr"].update(ratchet=True, atr_n=10, k=3.0)
    s["gates"]["ALL"]["rel_strength"].update(on=True, n=252, skip=21, top=20)
    s["gates"]["ALL"]["ema_trend"].update(on=True, n=50)
    for m in ("KOSPI", "KOSDAQ"):
        s["trigger"][m] = {"type": "breakout", "n": 60, "tv_lo": 0.0, "tv_hi": 1e9, "use_high": True}
    sig = build_signals(store, s)
    res, tr = backtest(store, sig, s)
    assert res.nav.notna().all() and len(res) > 200
    # 상대강도 상위 20 → 하루 진입 후보가 20개를 넘지 않음
    assert (sig.entry & sig.base).sum(axis=1).max() <= 20
