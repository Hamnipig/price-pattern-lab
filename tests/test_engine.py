import copy
import numpy as np
import pandas as pd
import pytest
from ppl import build_signals, backtest, perf_stats, FeatureStore, load_dataset
from ppl.presets import BUILTIN, merge_defaults
from ppl.strategy import tunable_params, set_path
from ppl.metrics import deflated_sharpe
from ppl.optimize import search, walk_forward


def _spec(name):
    s = BUILTIN[name]()
    s["period"].update(start="2018-01-02", is_end="2020-06-30")
    return s


@pytest.mark.parametrize("name", list(BUILTIN))
def test_presets_run(store, name):
    sp = _spec(name)
    res, tr = backtest(store, build_signals(store, sp), sp)
    assert len(res) > 200
    assert res.nav.notna().all() and (res.nav > 0).all()
    if sp["portfolio"]["max_gross"] <= 1.0:
        assert (res.gross <= sp["portfolio"]["max_gross"] + 1e-6).all()
    else:                                              # 차입 허용: 신규 매수는 한도 안, 보유분은 가격에 따라 움직임
        assert res.gross.max() < sp["portfolio"]["max_gross"] * 1.6
    assert (res.npos <= sp["portfolio"]["max_pos"]).all()


def test_no_lookahead(sample_dir):
    """미래 가격을 바꿔도 과거 신호는 변하지 않아야 한다."""
    ds = load_dataset("sample", sample_dir)
    sp = _spec("v3 추세추종 (최종안)")
    cut = ds.C.index[600]
    a = build_signals(FeatureStore(ds), sp)
    ds2 = copy.deepcopy(ds)
    rng = np.random.default_rng(1)
    fut = ds2.C.index > cut
    for k in ("C", "H", "L", "TV"):
        df = getattr(ds2, k).astype("float64")          # 저메모리 모드의 float32 열에도 안전하게
        setattr(ds2, k, df)
        df.loc[fut] = df.loc[fut] * rng.uniform(0.5, 1.5, size=df.loc[fut].shape)
    b = build_signals(FeatureStore(ds2), sp)
    past = a.entry.index <= cut
    assert (a.entry.loc[past] == b.entry.loc[past]).all().all()
    assert (a.state_exit.loc[past] == b.state_exit.loc[past]).all().all()


def test_costs_reduce_returns(store):
    sp = _spec("v3 추세추종 (최종안)")
    sig = build_signals(store, sp)
    r1, _ = backtest(store, sig, sp)
    sp0 = copy.deepcopy(sp)
    sp0["costs"] = {k: 0.0 for k in sp["costs"]}
    r0, _ = backtest(store, sig, sp0)
    assert r0.nav.iloc[-1] >= r1.nav.iloc[-1]


def test_tunable_and_search(store):
    sp = _spec("v3 추세추종 (최종안)")
    tp = tunable_params(sp)
    assert "exits.trailing_atr.k" in tp
    df, navs = search(store, sp, {"exits.trailing_atr.k": [2.0, 3.0], "exits.ma_break.n": [50, 100]}, store.ds.bench)
    assert len(df) == 4 and "IS Sharpe" in df and "OOS Sharpe" in df
    nav, log = walk_forward(df, navs, train_years=1, test_years=1)
    assert nav is None or nav.iloc[-1] > 0


def test_dsr_bounds():
    r = pd.Series(np.random.default_rng(0).normal(0.0005, 0.01, 1000))
    d1 = deflated_sharpe(r, 1, 0.0)["DSR"]
    d100 = deflated_sharpe(r, 100, 0.0004)["DSR"]
    assert 0 <= d100 <= d1 <= 1


def test_merge_defaults_keeps_weights():
    sp = merge_defaults({"name": "x", "rank": {"weights": {"liquidity": 1.0}}})
    assert sp["rank"]["weights"] == {"liquidity": 1.0}
    assert "trailing_atr" in sp["exits"]
