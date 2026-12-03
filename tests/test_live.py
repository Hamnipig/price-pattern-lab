"""실전 신호: 과거 날짜로 계산한 주문이 백테스트의 다음 날 체결과 맞는지, 보유 점검이 동작하는지."""
import numpy as np
import pandas as pd
from ppl import build_signals, backtest
from ppl.presets import preset_v3, preset_qpi
from ppl.live import live_orders, check_holdings


def test_live_orders_match_next_day_trades(store):
    sp = preset_v3()
    sp["period"]["start"] = "2017-01-02"
    r, t = backtest(store, build_signals(store, sp), sp)
    dates = store.C.index
    n_b = n_s = 0
    for D in range(400, len(dates) - 2, 150):
        o = live_orders(store, sp, account=1e8, asof=dates[D])
        nx = dates[D + 1]
        lb = set(o["buys"]["종목코드"]) if len(o["buys"]) else set()
        ls = set(o["sells"]["종목코드"]) if len(o["sells"]) else set()
        assert set(t[t.date_in == nx].ticker) <= lb
        assert set(t[(t.date_out == nx) & (t.reason != "delist")].ticker) <= ls
        n_b += len(lb); n_s += len(ls)
        assert o["summary"]["asof"] == dates[D].date()
        if len(o["buys"]):
            assert (o["buys"]["한도 내 비중"] <= o["buys"]["목표 비중"] + 1e-12).all()
            assert o["buys"]["매수 금액(원)"].notna().all()
    assert n_b > 0 and n_s > 0


def test_live_holds_have_stop_and_sell_reason(store):
    sp = preset_qpi("Quality")
    sp["universe"].update(top_cap=0, top_tv=0, markets=None)
    sp["gates"]["ALL"]["rel_strength"]["on"] = False
    dates = store.C.index
    found = False
    for D in range(500, len(dates) - 1, 60):
        o = live_orders(store, sp, asof=dates[D])
        if len(o["holds"]):
            assert o["holds"]["손절선"].notna().all()
        if len(o["sells"]):
            assert o["sells"]["매도 사유"].str.len().gt(0).all()
            found = True
    assert found


def test_check_holdings(store):
    sp = preset_qpi("Quality")
    codes = list(store.C.columns[:3])
    d0 = str(store.C.index[-60].date())
    h = pd.DataFrame({"종목": codes + ["없는종목"], "진입일": [d0] * 4, "진입가": [None] * 4})
    out = check_holdings(store, sp, h)
    assert len(out) == 4
    assert set(out["판정"].iloc[:3]) <= {"매도", "보유", "마지막 날 시세 없음(거래정지 등)"}
    assert out["판정"].iloc[3] == "종목을 찾지 못함"
