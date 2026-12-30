"""2026-12 보완 옵션: 계좌 간 중복 금지(나란히 실행), 종목 비중 상한, 시장 폭 보유 축소, 수익 중 피라미딩, 스팩 판정."""
import copy
import re
import numpy as np
import pandas as pd
import pytest
from ppl import build_signals, backtest, FeatureStore, load_dataset
from ppl.engine import backtest_joint
from ppl.presets import preset_qpi, preset_qpi_pyramid, preset_qpi_plus
from ppl.analysis import combine_accounts, combined_exposure


@pytest.fixture(scope="module")
def fs(store):
    return store


def _loose(kind="Quality"):
    """합성 데이터에서도 거래가 충분히 나도록 조건을 푼 강의형 전략."""
    s = preset_qpi_pyramid(kind)
    s["universe"].update(top_cap=0, top_tv=0, markets=["KOSPI", "KOSDAQ"])
    s["gates"]["ALL"]["rel_strength"]["on"] = False
    s["gates"]["ALL"]["day_return_band"]["on"] = False
    s["trigger"] = {m: {**t, "tv_lo": 0.0, "n": 20} for m, t in s["trigger"].items()}
    s["period"].update(start="2018-01-02", end=None)
    return s


def test_joint_without_block_matches_independent(fs):
    specs = {"a": _loose(), "b": _loose("Power")}
    specs["b"]["sizing"]["nav_pct"] = 0.1
    sigs = {k: build_signals(fs, s) for k, s in specs.items()}
    J = backtest_joint(fs, sigs, specs, no_dup=False)
    for k in specs:
        r, t = backtest(fs, sigs[k], specs[k])
        assert np.allclose(J[k][0].nav.values, r.nav.values)
        assert len(J[k][1]) == len(t)


def test_joint_no_duplicates(fs):
    specs = {"a": _loose(), "b": _loose()}
    sigs = {k: build_signals(fs, s) for k, s in specs.items()}
    free = backtest_joint(fs, sigs, specs, no_dup=False)
    J = backtest_joint(fs, sigs, specs, no_dup=True)
    comb = combine_accounts({k: J[k][0].nav for k in J}, {"a": .5, "b": .5})
    ce = combined_exposure(J, comb)
    assert ce["dup_days"] == 0.0
    comb_f = combine_accounts({k: free[k][0].nav for k in free}, {"a": .5, "b": .5})
    assert combined_exposure(free, comb_f)["dup_days"] > 0.5         # 같은 전략 두 개면 원래 거의 매일 겹친다
    assert len(J["b"][1]) < len(free["b"][1])


def test_position_cap_trims(fs):
    s = _loose(); s["sizing"]["nav_pct"] = 0.3
    base = backtest(fs, build_signals(fs, s), s)[0]
    s2 = copy.deepcopy(s); s2["portfolio"]["pos_cap"] = 0.32
    r2 = backtest(fs, build_signals(fs, s2), s2)[0]
    w1, w2 = base.attrs["weights"].value, r2.attrs["weights"].value
    assert w1.w.max() > 0.40
    assert w2.w.max() < w1.w.max()
    # 상한을 넘은 다음 날에는 상한 근처로 내려와 있어야 한다 (하루 가격 변동만큼의 여유)
    over = w2[w2.w > 0.32 * 1.35]
    assert len(over) <= max(3, int(0.01 * len(w2)))


def test_breadth_trim_cuts_holdings(fs):
    s = _loose()
    sig = build_signals(fs, s)
    d = sig.entry.index
    e = pd.DataFrame(1.0, index=d, columns=["KOSPI", "KOSDAQ"])
    cut = d[d.get_loc(pd.Timestamp("2019-06-03")) if pd.Timestamp("2019-06-03") in d else 600]
    e.loc[cut:] = 0.0
    sig.exposure = e
    s["breadth"].update(on=True, trim=False)
    keep = backtest(fs, sig, s)[0]
    s["breadth"]["trim"] = True
    trim = backtest(fs, sig, s)[0]
    after = trim.gross[trim.index > cut]
    assert after.iloc[1:].max() < 1e-9                               # 한도 0 → 다음 날 전부 축소, 이후 매수 없음
    assert keep.gross[keep.index > cut].iloc[1:5].max() > 0          # 끄면 보유분은 남는다


def test_pyramid_only_in_profit(fs):
    s = _loose()
    r0, t0 = backtest(fs, build_signals(fs, s), s)
    s["pyramid"]["require_profit"] = True
    r1, t1 = backtest(fs, build_signals(fs, s), s)
    assert t1.adds.sum() <= t0.adds.sum()


def test_plus_preset():
    s = preset_qpi_plus("Power")
    assert s["portfolio"]["max_gross"] == 1.5 and s["pyramid"]["require_profit"] and s["pyramid"]["on"]


def test_spac_name_rule():
    pat = re.compile(r"스팩\s*\d*\s*호?$|스팩\d|기업인수목적")
    assert not pat.search("아인스팩씨엔에스") and not pat.search("아스팩오일")
    for n in ("하나머스트스팩", "엔에이치스팩10호", "IBKS제23호스팩", "DB금융스팩12호"):
        assert pat.search(n)


def test_rs_blocks_and_watchlist(fs):
    from ppl.presets import preset_rs_dip
    from ppl.live import live_orders
    s = preset_rs_dip()
    s["universe"].update(top_cap=0, tv_min_eok=0.0)
    s["gates"]["ALL"]["rs_excess"]["min_ex"] = -1.0
    sig = build_signals(fs, s)
    assert sig.setup is not None and (sig.entry <= sig.setup).all().all()        # 진입은 항상 '관문 통과' 안에서
    ex = fs.excess_ret(60)
    I = fs.mkt_index_panel()
    c = fs.C.columns[0]
    d = 300
    manual = (fs.C[c].iloc[d] / fs.C[c].iloc[d - 60] - 1) - (I[c].iloc[d] / I[c].iloc[d - 60] - 1)
    assert abs(ex[c].iloc[d] - manual) < 1e-9
    fip = fs.info_discreteness(20)
    assert fip.abs().max().max() <= 1.0 + 1e-9
    o = live_orders(fs, s, account=1e9)
    assert "watch" in o
    r, t = backtest(fs, sig, s)
    assert len(t) > 0


def test_cap_floor_and_lottery_gate(fs):
    from ppl.presets import preset_rs_dip_small
    s = preset_rs_dip_small()
    s["universe"]["tv_min_eok"] = 0.0
    sig = build_signals(fs, s)
    cap = fs.ds.CAP.shift(1)
    assert not (sig.base & ~(cap >= 1000).fillna(False)).any().any()            # 전일 시총 1,000억 미만은 제외
    s["gates"]["ALL"]["no_lottery"].update(on=True, n=20, max_r=0.15)
    sig2 = build_signals(fs, s)
    big = fs.R.rolling(20, min_periods=1).max() > 0.15
    assert not (sig2.setup & big).any().any()


def test_index_short_overlay_no_lookahead():
    """롱숏: t일 노출로 판단한 숏은 t+1일 수익부터 반영, 꺼져 있으면 NAV 불변."""
    import numpy as np
    import pandas as pd
    from ppl.data import make_sample_dataset
    from ppl.engine import backtest, index_short_signal
    from ppl.features import FeatureStore
    from ppl.presets import preset_qpi_ls
    from ppl.strategy import build_signals
    ds = make_sample_dataset(n_kospi=40, n_kosdaq=0, start="2019-01-02", end="2021-12-31")
    fs = FeatureStore(ds)
    spec = preset_qpi_ls("Quality"); spec["period"].update(start="2019-06-03", is_end="2020-12-31")
    sig = build_signals(fs, spec)
    res_ls, _ = backtest(fs, sig, spec)
    spec["index_short"]["on"] = False
    res_l, _ = backtest(fs, sig, spec)
    assert spec["index_short"]["mode"] == "trend"
    assert np.allclose(res_ls["nav_long"].values, res_l["nav"].values)
    ix = ds.index["KOSPI"].reindex(res_l.index).ffill()
    want = index_short_signal(res_l["gross"], ix, spec["index_short"])
    pos = (want.astype(float) * 0.2).shift(1).fillna(0)
    assert np.allclose(res_ls["short"].values, pos.values)
    r = res_l["nav"].pct_change().fillna(0) - pos * ix.pct_change().fillna(0) - pos * 0.01 / 252 - pos.diff().abs().fillna(pos) * 0.0005
    assert np.allclose(res_ls["nav"].values, (res_l["nav"].iloc[0] * (1 + r).cumprod()).values)


def test_index_rule_ma60_down():
    import pandas as pd
    from ppl.engine import _index_rule
    up = pd.Series(range(1, 301), dtype=float)
    assert not _index_rule(up, "ma60_down").any()
    dn = pd.Series(range(300, 0, -1), dtype=float)
    r = _index_rule(dn, "ma60_down")
    assert not r.iloc[:64].any() and r.iloc[70:].all()


def test_delete_user_strategy(tmp_path, monkeypatch):
    from ppl import presets
    monkeypatch.setattr(presets, "STRAT_DIR", str(tmp_path))
    spec = presets.BUILTIN["v3 추세추종 (최종안)"](); spec["name"] = "내 전략"
    presets.save_strategy(spec)
    assert "내 전략" in presets.list_user_strategies()
    assert presets.delete_strategy("내 전략") and "내 전략" not in presets.list_user_strategies()
    assert not presets.delete_strategy("v3 추세추종 (최종안)")


def test_bottom_alert4_no_lookahead_and_rule():
    """④ 20일선 돌파 후 추세 지속: 미래 데이터를 잘라도 과거 판정이 같고, 판정일엔 5일 전 돌파·6일 연속 20일선 위."""
    import dataclasses
    from ppl.data import make_sample_dataset
    from ppl.features import FeatureStore
    ds = make_sample_dataset(n_kospi=60, n_kosdaq=20, start="2018-01-02", end="2021-12-31")
    full = FeatureStore(ds).bottom_alert()
    cut = ds.C.index[700]
    tr = lambda x: x.loc[:cut] if isinstance(x, pd.DataFrame) and isinstance(x.index, pd.DatetimeIndex) else x
    ds2 = dataclasses.replace(ds, **{f.name: tr(getattr(ds, f.name)) for f in dataclasses.fields(ds) if f.name != "name"})
    part = FeatureStore(ds2).bottom_alert()
    assert (full.loc[:cut].values == part.values).all()
    C = ds.C; ma20 = C.rolling(20).mean(); above = C > ma20
    hits = np.argwhere((full == 4).values)
    for i, j in hits[:50]:
        assert above.iloc[i - 5:i + 1, j].all() and not above.iloc[i - 6, j]
        assert C.iloc[i, j] / ma20.iloc[i, j] - 1 <= 0.10 + 1e-6


def test_index_regime_confirm_and_regime_combine():
    from ppl.analysis import index_regime, combine_accounts_regime, combine_accounts
    idx = pd.bdate_range("2020-01-01", periods=400)
    ix = pd.Series(np.r_[np.linspace(100, 200, 200), np.linspace(200, 120, 100), np.linspace(120, 220, 100)], index=idx)
    r1, r5 = index_regime(ix, 50, 1), index_regime(ix, 50, 5)
    assert r1.iloc[:60].all() and not r1.iloc[260] and r1.iloc[-1]
    f1, f5 = r1.idxmin(), r5.idxmin()                    # 첫 하락 전환일: 확인 일수만큼 늦다
    assert (f5 - f1).days >= 4
    # 미래 참조 없음: t일 국면은 t+1일 비중에 반영
    rng = np.random.default_rng(0)
    a = pd.Series(np.cumprod(1 + rng.normal(0.001, 0.01, 400)), index=idx)
    b = pd.Series(np.cumprod(1 + rng.normal(0.0, 0.005, 400)), index=idx)
    c = combine_accounts_regime({"a": a, "b": b}, {"a": 1}, {"b": 0.5}, r1, rebalance=None, on_change=True, cost=0)
    sw = c.index[c["전환"]][0]
    assert sw == r1.index[r1.values != r1.shift(1, fill_value=True).values][0] + pd.offsets.BDay(1)
    assert abs(c.loc[sw, "비중:b"] - 0.5) < 1e-9 and abs(c.loc[sw, "비중:현금"] - 0.5) < 1e-9
    # 국면과 무관하게 같은 비중이면 기존 결합과 같다
    s = combine_accounts_regime({"a": a, "b": b}, {"a": .6, "b": .4}, {"a": .6, "b": .4}, r1, rebalance="ME", on_change=False, cost=0)
    assert np.allclose(s["nav"].values, combine_accounts({"a": a, "b": b}, {"a": .6, "b": .4}, "ME")["nav"].values)


def test_watch_dropouts_reasons():
    from ppl.data import make_sample_dataset
    from ppl.features import FeatureStore
    from ppl.presets import BUILTIN
    from ppl.live import live_orders, watch_dropouts
    ds = make_sample_dataset(n_kospi=60, n_kosdaq=40, start="2019-01-02", end="2021-12-31")
    fs = FeatureStore(ds)
    spec = BUILTIN["코스닥 중소형 RS 리더 · 눌림매수 (시총 1천억+)"]()
    spec["universe"]["cap_min_eok"] = 0; spec["universe"]["tv_min_eok"] = 0
    out = live_orders(fs, spec)
    now = list(out["watch"]["종목코드"]) if len(out["watch"]) else []
    others = [t for t in fs.C.columns if t not in now][:5]
    dr = watch_dropouts(fs, spec, out, now + others)
    assert len(dr) == len(others) and set(dr["종목코드"]) == set(others)
    assert dr["사유"].str.len().gt(0).all()
    assert watch_dropouts(fs, spec, out, now).empty            # 빠진 종목 없으면 빈 표


def test_themes_normalize_and_status():
    from ppl.data import make_sample_dataset
    from ppl.features import FeatureStore
    from ppl import themes as T
    ds = make_sample_dataset(n_kospi=30, n_kosdaq=10, start="2020-01-02", end="2021-12-31")
    fs = FeatureStore(ds)
    codes = list(fs.C.columns[:4])
    raw = pd.DataFrame({"테마": ["가", "가", "나", "나", "나"],
                        "종목코드": [codes[0].lstrip("A"), codes[1], "", codes[2], "999999"],
                        "종목명": ["", "", ds.meta["name"][codes[3]], "", ""], "비고": [""] * 5})
    ds.CAP.loc[:, :] = 5000.0                                  # 시총 조건은 따로 시험
    df, warn = T.normalize(raw, ds.meta)
    assert set(df["종목코드"]) >= set(codes[:4]) and any("999999" in w for w in warn)
    st_, mem = T.status(fs, df[df["종목코드"].isin(fs.C.columns)])
    assert set(st_["테마"]) == {"가", "나"} and len(mem) == 4
    ix = T.theme_index(fs, codes[:2])
    assert abs(ix.iloc[-1] - (1 + fs.R[codes[:2]].mean(axis=1).fillna(0)).prod()) < 1e-9
    # 편입일·제외일과 시총 1,000억 기준: t일 소속 → t+1일 수익률부터 반영, 미만인 날은 빠짐
    dts = fs.C.index
    rows = pd.DataFrame({"테마": ["다", "다"], "종목코드": codes[:2], "종목명": "", "편입일": [str(dts[100].date()), ""],
                         "제외일": ["", str(dts[300].date())], "비고": ""})
    m = T.membership(fs, rows)
    assert not m[codes[0]].iloc[99] and m[codes[0]].iloc[100] and m[codes[1]].iloc[299] and not m[codes[1]].iloc[300]
    ds.CAP.loc[dts[200]:dts[210], codes[0]] = 500.0
    m = T.membership(fs, rows)
    assert not m[codes[0]].loc[dts[200]:dts[210]].any() and m[codes[0]].iloc[211]
    r = T.theme_index(fs, rows).pct_change()
    exp = fs.R[codes[:2]].where(m.shift(1, fill_value=False).values).mean(axis=1).fillna(0)
    assert np.allclose(r.iloc[1:].values, exp.iloc[1:].values)
    bad, w = T.normalize(pd.DataFrame({"테마": ["라"], "종목코드": [codes[0]], "편입일": ["2021/03/02"], "제외일": ["2020-01-01"]}), ds.meta)
    assert bad["편입일"].iloc[0] == "2021-03-02" and any("제외일이 편입일" in x for x in w)


def test_theme_regime_states():
    from ppl import themes as T
    idx = pd.bdate_range("2020-01-01", periods=600)
    up = np.linspace(100, 200, 400)
    down = np.linspace(200, 150, 100)                       # −25%
    reb = np.linspace(150, 170, 30)                         # +13% → 반등 확인
    flat = np.full(70, 170.0)
    s = pd.Series(np.r_[up, down, reb, flat], index=idx)
    assert T.regime(s.iloc[:450])["state"] == "조정" and T.regime(s.iloc[:495])["state"] == "하락장"
    r = T.regime(s.iloc[:520])
    assert r["state"] == "반등초기" and r["days"] <= 20 and r["trough_dd"] <= -0.15
    assert T.regime(s.iloc[:560])["state"] == "반등지속"
    assert T.regime(s)["state"] in ("정상", "조정", "하락장")      # 60거래일 지나면 일반 판정
    s2 = s.copy(); s2.iloc[540:] = 140.0                     # 확인 뒤 저점 다시 깸
    assert T.regime(s2.iloc[:545])["state"] == "하락장"
    assert T.regime(pd.Series(np.linspace(100, 150, 300), index=idx[:300]))["state"] == "정상"


def test_macd_regtrend_no_lookahead_and_math(fs):
    """MACD·회귀 추세는 t까지의 종가만 쓴다 (미래 값을 바꿔도 과거 값 불변), 회귀 기울기·R²는 numpy polyfit과 같다."""
    from ppl.features import FeatureStore as FS
    c = fs.C.columns[0]; i = 260
    y = np.log(fs.C[c].iloc[i - 89:i + 1].values.astype(float)); x = np.arange(90)
    b, _ = np.polyfit(x, y, 1)
    sl, r2 = fs.reg_trend(90)
    assert abs(float(sl[c].iloc[i]) - (np.exp(b * 252) - 1)) < 1e-3
    assert abs(float(r2[c].iloc[i]) - np.corrcoef(x, y)[0, 1] ** 2) < 1e-3
    ds2 = copy.copy(fs.ds); C2 = fs.C.copy(); C2.iloc[i + 1:] *= 3.0; ds2.C = C2
    f2 = FS(ds2)
    m1, s1 = fs.macd(12, 26, 9); m2, s2 = f2.macd(12, 26, 9)
    assert np.allclose(m1.iloc[:i + 1].fillna(0), m2.iloc[:i + 1].fillna(0))
    assert np.allclose(fs.reg_trend(60)[1].iloc[:i + 1].fillna(0), f2.reg_trend(60)[1].iloc[:i + 1].fillna(0))


def test_macd_blocks_and_regime_exit_all(fs):
    from ppl.strategy import default_spec, _trigger, state_exit_parts
    m, sg = fs.macd(12, 26, 9)
    t1 = _trigger(fs, {"type": "macd_cross", "fast": 12, "slow": 26, "sig": 9, "within": 1, "above_zero": False})
    assert bool((t1 == ((m > sg) & (m.shift(1) <= sg.shift(1)))).all().all())
    t5 = _trigger(fs, {"type": "macd_cross", "fast": 12, "slow": 26, "sig": 9, "within": 5, "above_zero": False})
    assert bool((t5 | ~t1).all().all()) and bool((~t5 | (m > sg)).all().all())
    s = default_spec("t"); s["exits"]["macd_break"].update(on=True, below_zero=True)
    names = [n for n, _ in state_exit_parts(fs, s)]
    assert "MACD < 0" in names
    s["regime"].update(on=True, ma=60, exit_all=True)
    sig = build_signals(fs, s)
    assert bool((sig.state_exit | sig.regime).all().all())        # 국면 이탈일은 모두 청산 대상


def test_steady_uptrend_preset_entry_exit_consistent(fs):
    """꾸준한 우상향 프리셋: 진입 신호가 나는 날 종목별 청산 조건(60일선 이탈)이 켜져 있으면 안 된다."""
    from ppl.presets import BUILTIN
    s = BUILTIN["꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)"]()
    s["universe"].update(cap_min_eok=0, tv_min_eok=0.0)
    sig = build_signals(fs, s)
    assert not bool((sig.entry & (fs.C < fs.ma(60))).any().any())
    assert s["regime"]["exit_all"] and s["trigger"]["KOSDAQ"]["type"] == "none"
    res, tr = backtest(fs, sig, s)
    assert np.isfinite(res.nav.iloc[-1])


def test_trend_within_rules_and_score(fs):
    """테마 안 추세: 통과 = 5개 조건 모두 충족, 점수 0~100, 요약의 통과 수 = 종목 표 집계."""
    from ppl import themes as T
    codes = list(fs.C.columns)
    th = pd.DataFrame([{"테마": f"T{i}", "종목코드": c, "종목명": "", "편입일": "", "제외일": "", "비고": ""}
                       for i in range(4) for c in codes[i * 6:(i + 1) * 6]])
    th, _ = T.normalize(th, fs.ds.meta)
    df, sm = T.trend_within(fs, th)
    assert len(df) and len(sm)
    d = len(fs.C.index) - 1
    c = fs.C.iloc[d]; ma = lambda n: fs.C.rolling(n).mean().iloc[d]
    mx = fs.R.rolling(60, min_periods=1).max().iloc[d]
    exp = (c > ma(200)) & (ma(50) > ma(200)) & (c > ma(50)) & (c > ma(60)) & (mx <= 0.20)
    assert (df["_pass"] == df["종목코드"].map(exp)).all()
    assert df["추세 점수"].between(0, 100).all()
    a = sm.set_index("테마")["추세 통과"].sort_index(); b = df.groupby("테마")["_pass"].sum().sort_index()
    assert list(a.index) == list(b.index) and (a.values == b.values).all()
