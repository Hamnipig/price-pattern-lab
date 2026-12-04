"""강의 6·7강 블록: 상승률 구간 경계, 시총∩거래대금 유니버스(t−1), 시점별 시장, 차입·피라미딩, 노출 맞추기, 독립 계좌 결합."""
import copy
import numpy as np
import pandas as pd
import pytest
from ppl import build_signals, backtest, FeatureStore, load_dataset
from ppl.data import Dataset
from ppl.presets import preset_qpi, preset_qpi_pyramid
from ppl.strategy import _gate, abs_trend
from ppl.analysis import target_exposure, combine_accounts, stress_tests, exposure_stats, contribution


def _qpi(kind, **per):
    s = preset_qpi(kind)
    s["period"].update(start="2018-01-02", is_end="2020-06-30", **per)
    return s


def _tiny(returns):
    """종목 하나의 일간 수익률을 정확히 지정한 데이터셋."""
    d = pd.bdate_range("2020-01-02", periods=len(returns) + 1)
    px = 10000 * np.cumprod(np.r_[1.0, 1 + np.array(returns)])
    C = pd.DataFrame({"A000010": px}, index=d)
    meta = pd.DataFrame({"name": ["t"], "market": ["KOSPI"]}, index=["A000010"])
    idx = pd.DataFrame({"KOSPI": 1000.0, "KOSDAQ": 1000.0, "BENCH": 1000.0}, index=d)
    return Dataset(name="t", C=C, H=C * 1.01, L=C * 0.99, TV=C * 0 + 100, meta=meta, index=idx)


def test_return_band_boundaries():
    """경계: 정확히 5% = Quality, 정확히 10% = Impulse (Power는 둘 다 제외)."""
    fs = FeatureStore(_tiny([0.05, 0.10, 0.07, 0.03]))
    R = fs.R["A000010"].round(12)
    got = {}
    for k in ("Quality", "Power", "Impulse"):
        g = preset_qpi(k)["gates"]["ALL"]["day_return_band"]
        fs.R = R.to_frame()                                     # 부동소수 오차 없이 경계 확인
        got[k] = _gate(fs, "day_return_band", g, None)["A000010"].values[1:].tolist()
    assert got["Quality"] == [True, False, False, True]
    assert got["Power"] == [False, False, True, False]
    assert got["Impulse"] == [False, True, False, False]


def test_universe_top_n_uses_prior_day_and_intersection(store):
    sp = _qpi("Quality")
    sp["universe"].update(top_cap=10, top_tv=10, markets=None)
    base = build_signals(store, sp).base
    cap_rk = store.ds.CAP.where(store.tradable & store.is_common).rank(axis=1, ascending=False).shift(1) <= 10
    tv_rk = store.tvma(20).where(store.tradable & store.is_common).rank(axis=1, ascending=False).shift(1) <= 10
    assert not (base & ~(cap_rk & tv_rk)).values.any()          # 교집합 밖은 하나도 없음
    assert base.sum(axis=1).max() <= 10


def test_point_in_time_market(sample_dir):
    ds = load_dataset("sample", sample_dir)
    ds = copy.deepcopy(ds)
    mkt = pd.DataFrame(np.where(ds.meta["market"].values == "KOSPI", 1.0, 2.0)[None, :].repeat(len(ds.C), 0),
                       index=ds.C.index, columns=ds.C.columns)
    moved = ds.meta.index[ds.meta.market == "KOSDAQ"][0]
    mkt.loc[mkt.index >= mkt.index[600], moved] = 1.0          # KOSDAQ → KOSPI 이전
    ds.MKT = mkt
    fs = FeatureStore(ds)
    sp = _qpi("Quality")
    sp["universe"].update(markets=["KOSPI"], top_cap=0, top_tv=0)
    base = build_signals(fs, sp).base[moved]
    assert not base.iloc[:600].any() and base.iloc[600:].any()


def test_abs_trend_exit_is_complement(store):
    sp = _qpi("Quality")
    sig = build_signals(store, sp)
    at = abs_trend(store, 20, 40)
    assert (sig.state_exit | at).values.all()


def test_leverage_borrow_and_pyramid(store):
    sp = _qpi("Quality")
    sp["universe"].update(top_cap=0, top_tv=0)
    sp["gates"]["ALL"]["rel_strength"]["on"] = False
    sp["sizing"]["nav_pct"] = 0.6
    r, t = backtest(store, build_signals(store, sp), sp)
    assert r.gross.max() > 1.0 and r.attrs["borrow_paid"] > 0
    assert (r.nav > 0).all()
    spp = copy.deepcopy(sp)
    spp["pyramid"].update(on=True, min_days=5, lookback=5)
    rp, tp = backtest(store, build_signals(store, spp), spp)
    assert tp.adds.max() == 1 and tp.adds.sum() > 0
    assert np.isfinite(tp.ret_net).all()


def test_target_exposure(store):
    sp = _qpi("Power")
    sp["universe"].update(top_cap=0, top_tv=0)
    sp["gates"]["ALL"]["rel_strength"]["on"] = False
    scale, r, t, hist = target_exposure(store, sp, 0.30, "mean", tol=0.01)
    assert abs(r.gross.mean() - 0.30) < 0.03 and len(hist) >= 1
    e = exposure_stats(r.gross)
    assert e["P80 노출"] >= 0 and e["최대 노출"] >= e["평균 노출"]


def test_combine_accounts_no_rebalance_equals_weighted_sum():
    d = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(0)
    a = pd.Series(np.cumprod(1 + rng.normal(0.001, 0.01, 300)), index=d)
    b = pd.Series(np.cumprod(1 + rng.normal(0.0, 0.02, 300)), index=d)
    c = combine_accounts({"a": a, "b": b}, {"a": 0.4, "b": 0.6}, rebalance=None)
    expect = 0.4 * a / a.iloc[0] + 0.6 * b / b.iloc[0]
    assert np.allclose(c.nav.values, expect.values)
    cy = combine_accounts({"a": a, "b": b}, {"a": 0.4, "b": 0.6}, rebalance="QE")
    first_q = cy.index[(cy.index.quarter != cy.index[0].quarter)][0]
    assert abs(cy.loc[first_q, "비중:a"] - 0.4) < 0.05          # 분기 말에 목표 비중으로 복귀


def test_stress_and_contribution(store):
    sp = _qpi("Quality")
    sp["universe"].update(top_cap=0, top_tv=0)
    sp["gates"]["ALL"]["rel_strength"]["on"] = False
    r, t = backtest(store, build_signals(store, sp), sp)
    tb = stress_tests(store, sp, r, t, store.ds.bench, top_n=3)
    assert "기준" in tb.index and len(tb) >= 4
    cb = contribution(t, store)
    assert len(cb) and cb["손익"].iloc[0] >= cb["손익"].iloc[-1]


def test_key_conditions_and_sensitivity(store):
    from ppl.insights import strategy_kind, key_paths, run_sensitivity, sensitivity_tests
    from ppl.presets import preset_v3, preset_mean_reversion
    assert strategy_kind(preset_v3()) == "trend" and strategy_kind(preset_mean_reversion()) == "mean_reversion"
    assert "regime" in key_paths(preset_v3()) and "gates.uptrend_only_long" in key_paths(preset_mean_reversion())
    for sp in (preset_v3(), preset_mean_reversion(), _qpi("Quality")):
        tests = sensitivity_tests(sp)
        assert len(tests) >= 6
        for _, lab, fn in tests:                                  # 각 변경이 실제로 스펙을 바꾸는지
            import copy, json
            s2 = copy.deepcopy(sp); fn(s2)
            assert json.dumps(s2, sort_keys=True, default=str) != json.dumps(sp, sort_keys=True, default=str), lab
    sp = preset_mean_reversion()
    sp["period"]["start"] = "2018-01-02"
    df, base = run_sensitivity(store, sp)
    assert len(df) >= 6 and {"ΔCAGR", "ΔMDD"} <= set(df.columns) and np.isfinite(base["CAGR"])
