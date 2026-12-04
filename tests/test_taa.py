"""자산배분(TAA): 서브모델 규칙, 결합·상한, 13612W, 강의 엑셀 형식 읽기, 페이지 실행."""
import os
import numpy as np
import pandas as pd
import pytest
from ppl import taa


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    p = tmp_path_factory.mktemp("taa") / "ra_raw1.xlsx"
    taa.make_sample_ra_raw(str(p))
    return str(p)


def _tiny():
    idx = pd.period_range("2020-01", periods=3, freq="M")
    ret = pd.DataFrame(0.01, index=idx, columns=["a", "b", "c", "cash"])
    score = pd.DataFrame({"a": [3, 3, -1], "b": [2, -2, -1], "c": [1, -3, -1], "cash": [0.5, 0.5, 0.5]}, index=idx, dtype=float)
    return ret, score


def test_fallback_and_breadth_rules():
    ret, sc = _tiny()
    w = taa.model_fallback(ret, sc, "cash", n=2, warmup=0)
    assert w.iloc[0][["a", "b"]].tolist() == [0.5, 0.5] and w.iloc[0]["cash"] == 0
    assert w.iloc[1]["a"] == 0.5 and w.iloc[1]["cash"] == 0.5           # 1개만 적격 → 빈 슬롯은 현금 (현금도 자기 자신과 같아 후보)
    assert w.iloc[2]["cash"] == 1.0
    wb = taa.model_breadth(ret, sc, "cash", n=2, B=2, breadth_assets=["a", "b", "c"], warmup=0)
    assert np.allclose(wb.sum(axis=1), 1.0)
    assert wb.iloc[1]["cash"] >= 1.0 - 1e-12                             # bad 2개 ≥ B → 100% 안전
    assert np.isclose(wb.iloc[0][["a", "b"]].sum(), 1.0)                  # bad 0개 → 위험 100%


def test_signal_rule():
    ret, sc = _tiny()
    sig = pd.DataFrame({"s1": [1, 1, -1], "s2": [1, -1, -1]}, index=ret.index, dtype=float)
    w = taa.model_signal(ret, sc, "cash", sig, n=2, warmup=0)
    risky = w[["a", "b", "c"]].sum(axis=1)
    assert np.allclose(risky.values, [1.0, 0.25, 0.0])                   # 둘 다 양수 100% / 하나 50%(적격 1개 → 25%) / 없음 0%
    assert np.allclose(w.sum(axis=1), 1.0)


def test_cap_and_overlay():
    idx = pd.period_range("2020-01", periods=2, freq="M")
    a = pd.DataFrame({"x": [1.0, 0.5], "cash": [0.0, 0.5]}, index=idx)
    b = pd.DataFrame({"y": [1.0, 1.0], "cash": [0.0, 0.0]}, index=idx)
    out, msk = taa.combine_conditional(a, b, ["x"], "eq1")
    assert msk.tolist() == [True, False] and out.loc[idx[0], "y"] == 1.0 and out.loc[idx[1], "x"] == 0.5
    c = taa.cap_risky(out, ["x", "y"], "cash", 0.7)
    assert np.allclose(c[["x", "y"]].sum(axis=1), [0.7, 0.5]) and np.allclose(c.sum(axis=1), 1.0)


def test_13612w():
    idx = pd.period_range("2020-01", periods=13, freq="M")
    r = pd.DataFrame({"a": [0.01] * 13}, index=idx)
    s = taa.momentum_13612w(r).iloc[-1, 0]
    rk = lambda k: 1.01 ** k - 1
    assert np.isclose(s, (12 * rk(1) + 4 * rk(3) + 2 * rk(6) + rk(12)) / 4)


def test_sector_plus_on_lecture_format(sample):
    d = taa.load_ra_raw(sample)
    assert set(d.universes) == {"base", "sector"} and list(d.ref.columns) == ["EM_equity", "EM_bond"]
    assert len(d.universes["base"]["ret"].columns) == 9 and len(d.universes["sector"]["ret"].columns) == 12
    res = taa.run_taa(d, taa.preset_sector_plus())
    w = res["weights"]
    inv = w.sum(axis=1) > 0
    assert np.allclose(w[inv].sum(axis=1), 1.0)
    risky = taa.preset_sector_plus()["risky"]["sector"]
    assert (w[[c for c in risky if c in w]].sum(axis=1) <= 0.7 + 1e-9).all()
    assert (w.iloc[:12].sum(axis=1) == 0).all()                         # 처음 12개월은 투자 전
    s = taa.stats(res["returns"])
    assert -1 < s["MDD"] <= 0 and np.isfinite(s["CAGR"])
    # 비용을 넣으면 수익률이 줄어든다
    sp = taa.preset_sector_plus(); sp["cost"] = 0.002
    assert taa.stats(taa.run_taa(d, sp)["returns"])["CAGR"] < s["CAGR"]


def test_generic_prices(tmp_path):
    idx = pd.bdate_range("2015-01-01", "2020-12-31")
    rng = np.random.default_rng(0)
    px_ = pd.DataFrame(np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(idx), 4)), axis=0)), index=idx,
                       columns=["eq1", "eq2", "bond", "cash"])
    px_["cash"] = np.linspace(100, 110, len(idx))
    p = tmp_path / "px.csv"
    px_.to_csv(p)
    ret = taa.load_prices(str(p), "price")
    d = taa.data_from_returns(ret, {"base": list(ret.columns)}, ["eq1"])
    sp = {"name": "t", "cash": "cash", "safe": ["bond", "cash"], "risky": {"base": ["eq1", "eq2"]}, "warmup": 12,
          "models": [{"id": "f", "type": "fallback", "universe": "base", "n": 2},
                     {"id": "b", "type": "breadth", "universe": "base", "n": 2, "B": 1, "breadth": "base"},
                     {"id": "s", "type": "signal", "universe": "base", "n": 2}],
          "overlays": [], "ensemble": {"f": 1, "b": 1, "s": 1}, "cap": None, "cap_universe": "base", "cost": 0}
    res = taa.run_taa(d, sp)
    assert np.allclose(res["weights"].iloc[13:].sum(axis=1), 1.0)
