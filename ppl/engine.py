"""일간 이벤트 백테스트 엔진.

t일 종가로 신호·청산을 판정하고 t+1일에 체결한다.
  - 체결가: 시가(O) 또는 (고+저+종)/3 VWAP 근사
  - 거래정지(거래대금 0)는 체결 이월, 상한가 잠김 매수 불가, 하한가 잠김 매도 이월
  - 자료가 끊긴 종목(상장폐지)은 마지막 유효 종가로 청산
  - 비중은 진입 시점에 고정 (정기 리밸런싱 없음)
  - 총 노출 한도(max_gross)가 100%를 넘으면 차입을 허용하고, 음수 현금에 연 borrow_rate 이자를 매일 부과
  - 피라미딩(선택): 보유 min_days 이상 + 종가가 직전 lookback일 고가 돌파 시 진입 비중의 add_frac만큼 1회 추가
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .features import FeatureStore
from .strategy import Signals


class _Box:
    """res.attrs에 큰 표를 넣되, pandas가 attrs를 비교할 때 표 내용을 비교하지 않도록 감싼다."""
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__


def _index_rule(ix: pd.Series, rule: str) -> pd.Series:
    ma = lambda n: ix.rolling(n, min_periods=n).mean()
    down = lambda n: (ix < ma(n)) & (ma(n) < ma(n).shift(5))
    if rule == "ma60_down":
        return down(60)
    if rule == "ma120_down":
        return down(120)
    if rule == "ma40_down":
        return down(40)
    if rule == "ma20_40_down":
        return (ma(20) < ma(40)) & (ma(20) < ma(20).shift(1)) & (ma(40) < ma(40).shift(1))
    if rule == "align_5_20_60":
        return (ma(5) < ma(20)) & (ma(20) < ma(60)) & (ma(60) < ma(60).shift(5))
    if rule == "ma200":
        return ix < ma(200)
    if rule == "ma60":
        return ix < ma(60)
    if rule == "ma20_60":
        return ma(20) < ma(60)
    return pd.Series(True, index=ix.index)


def index_short_signal(gross: pd.Series, ix: pd.Series, cfg) -> pd.Series:
    """t일 종가 기준 '지수 숏을 걸 상태'인지 (bool).
    mode=trend: 지수 이평선 하락 추세(rule) & 롱 노출 ≥ min_exposure — 추세추종 중 들고 있는 롱의 하락을 헤지.
    mode=low_exposure: 롱 노출 < below & (선택) confirm 추세 조건."""
    if cfg.get("mode", "low_exposure") == "trend":
        on = _index_rule(ix, cfg.get("rule", "ma60_down")) & (gross >= float(cfg.get("min_exposure", 0.5)))
    else:
        on = (gross < float(cfg.get("below", 0.30))) & _index_rule(ix, cfg.get("confirm", "none"))
    return on.fillna(False)


def _index_short_overlay(res, fs, spec):
    """롱숏: 조건(index_short_signal)을 만족한 날 다음 날부터 지수를 NAV의 size만큼 숏한다.
    지수 선물·인버스 ETF처럼 매일 재조정되는 숏으로 보고, 롱 계좌 일간 수익률에 −size × 지수 수익률을 더한다.
    비용: 숏 금액에 연 fee_year(인버스 ETF 보수·선물 롤 근사)를 매일 나눠 부과, 숏 크기가 바뀐 만큼 trade_cost.
    근사: 롱 종목 비중은 롱만의 NAV 기준으로 정해진 그대로 둔다 (숏 손익이 롱 매수 금액을 바꾸지는 않음)."""
    cfg = spec.get("index_short") or {}
    if not cfg.get("on") or not len(res):
        return
    ixs = fs.ds.index
    col = cfg.get("index", "KOSPI")
    if ixs is None or col not in ixs.columns:
        res.attrs["index_short_error"] = f"지수 {col}이(가) 데이터셋에 없음"
        return
    ix = ixs[col].reindex(res.index).ffill()
    size = float(cfg.get("size", 0.30))
    want = index_short_signal(res["gross"], ix, cfg)
    pos = (want.astype(float) * size).shift(1).fillna(0.0)          # t일 판단 → t+1일 숏 보유 (룩어헤드 없음)
    ri = ix.pct_change().fillna(0.0)
    trade = pos.diff().abs().fillna(pos.abs())
    s_ret = -pos * ri - pos * float(cfg.get("fee_year", 0.01)) / 252 - trade * float(cfg.get("trade_cost", 0.0005))
    r_long = res["nav"].pct_change().fillna(0.0)
    nav0 = res["nav"].iloc[0]
    res["nav_long"] = res["nav"].values
    res["short"] = pos.values
    res["short_ret"] = s_ret.values
    res["nav"] = nav0 * (1 + r_long + s_ret).cumprod()
    res.attrs.update(index_short=dict(cfg), short_days=float((pos > 0).mean()), short_pnl_year=float(s_ret.mean() * 252))
    if "live" in res.attrs:
        res.attrs["live"]["short_next"] = size if bool(want.iloc[-1]) else 0.0
        res.attrs["live"]["short_now"] = float(pos.iloc[-1])
        res.attrs["live"]["short_index"] = col


def backtest(fs: FeatureStore, sig: Signals, spec, progress=None, live=False):
    """live=True: 마지막 날까지 신호 판정을 마치고, 다음 거래일 주문(매수·매도·추가매수)과 보유 현황을 res.attrs['live']에 담는다."""
    g = _backtest_iter(fs, sig, spec, progress, live, None)
    try:
        while True:
            next(g)
    except StopIteration as e:
        return e.value


def backtest_joint(fs: FeatureStore, sigs: dict, specs: dict, no_dup=True, progress=None):
    """여러 독립 계좌를 같은 날짜로 나란히 돌린다. no_dup=True면 다른 계좌가 보유 중인 종목은 신규 매수하지 않는다
    (같은 날은 dict 순서가 앞선 계좌가 먼저 체결). 반환 {계좌: (res, tr)}."""
    shared = {}
    gens = {k: _backtest_iter(fs, sigs[k], specs[k], None, False, {"name": k, "held": shared, "block": no_dup})
            for k in specs}
    out, alive = {}, dict(gens)
    for g in alive.values():                    # 첫 거래일 직전까지 준비
        try:
            next(g)
        except StopIteration as e:
            raise RuntimeError("계좌 기간이 비어 있습니다") from e
    step = 0
    while alive:
        for k in list(alive):
            try:
                next(alive[k])
            except StopIteration as e:
                out[k] = e.value; alive.pop(k)
        step += 1
        if progress is not None and step % 250 == 0:
            progress(min(0.99, step / 3000))
    return {k: out[k] for k in specs}


def _backtest_iter(fs: FeatureStore, sig: Signals, spec, progress=None, live=False, ctx=None):
    C = fs.C
    dates = C.index
    per = spec["period"]
    t0 = max(1, dates.searchsorted(pd.Timestamp(per["start"])))
    t1 = len(dates) if not per.get("end") else dates.searchsorted(pd.Timestamp(per["end"]), side="right")
    tick = np.array(C.columns)
    N = len(tick)
    mk = fs.market.reindex(tick).fillna("KOSPI").values
    ex, sz, pf, xc, co = spec["exits"], spec["sizing"], spec["portfolio"], spec["execution"], spec["costs"]

    Cv = C.values
    Cff = C.ffill().values
    Hv, Lv = fs.H.values, fs.L.values
    use_open = xc.get("price", "O") == "O" and fs.O is not None
    Pex = (fs.O.fillna(fs.HLC3) if use_open else fs.HLC3).values   # 시가 없는 종목·날짜는 HLC3로 대체
    TRD = fs.tradable.values
    ATR20 = fs.atr(20).values
    tr_on = ex["trailing_atr"]["on"]
    ATRt = fs.atr(int(ex["trailing_atr"]["atr_n"])).values if tr_on else None
    ENT = (sig.entry & sig.regime).values
    RNK = sig.rank.values
    STX = sig.state_exit.values
    SEC = fs.ds.sector.values if (fs.ds.sector is not None and pf.get("sector_max")) else None
    last_idx = np.array([C[c].notna().values.nonzero()[0].max() for c in tick])
    end_ix = int(last_idx.max())

    tax = np.where(mk == "KOSDAQ", co["tax_KOSDAQ"], co["tax_KOSPI"])
    slip = np.where(mk == "KOSDAQ", co["slip_KOSDAQ"], co["slip_KOSPI"])
    sell_c = co["commission"] + tax + slip
    buy_c = co["commission"] + slip
    stop_k = ex["trailing_atr"]["k"] if tr_on else sz.get("stop_k", 2.5)
    mcap = {"KOSPI": max(1.0, pf["max_gross"]), "KOSDAQ": pf.get("kosdaq_cap", 1.0)}   # KOSPI는 총 한도만 적용

    ratchet = tr_on and bool(ex["trailing_atr"].get("ratchet", False))
    lev = pf["max_gross"] > 1.0 + 1e-9
    borrow_d = co.get("borrow_rate", 0.04) / 252.0
    scale = float(sz.get("scale", 1.0))
    py = spec.get("pyramid", {}) or {}
    py_on = bool(py.get("on"))
    if py_on:
        PYL = (fs.hh_high_prev(int(py.get("lookback", 10))) if py.get("use_high", True) else fs.hh_prev(int(py.get("lookback", 10)))).values
    EXPO = sig.exposure.reindex(dates).fillna(1.0) if sig.exposure is not None else None
    sh = np.zeros(N); epx = np.zeros(N); eatr = np.zeros(N); peak = np.zeros(N); ent_t = np.full(N, -1)
    stop = np.full(N, -np.inf)
    w_in = np.zeros(N); adds = np.zeros(N, dtype=int); basis = np.zeros(N)
    rpnl = np.zeros(N); binv = np.zeros(N)            # 부분 매도 실현손익, 누적 투입금
    pos_cap = pf.get("pos_cap") or None
    br_trim = bool((spec.get("breadth") or {}).get("on") and (spec.get("breadth") or {}).get("trim"))
    if ctx is not None:
        ctx["held"][ctx["name"]] = set()
    pend_add = {}
    borrow_paid = 0.0
    cash = 1.0
    navs, gross_h, npos_h, cost_h = [], [], [], []
    trades = []
    pos_log = []
    pend_buy, pend_sell = {}, {}
    cost_paid = turnover = 0.0
    nav_prev = 1.0

    def _sell(i, px, d, why):
        nonlocal cash, cost_paid, turnover
        val = sh[i] * px
        c = val * sell_c[i]
        cash += val - c; cost_paid += c; turnover += val
        trades.append((tick[i], ent_t[i], d, epx[i], px, why, basis[i] / sh[i], val - c - basis[i] + rpnl[i], int(adds[i]), binv[i]))
        sh[i] = 0; basis[i] = 0.0; adds[i] = 0; rpnl[i] = 0.0; binv[i] = 0.0

    def _trim(i, frac, px):
        """보유 수량의 frac만큼 일부 매도 (평균단가 유지, 실현손익은 청산 때 합산)."""
        nonlocal cash, cost_paid, turnover
        val = sh[i] * frac * px
        c = val * sell_c[i]
        cash += val - c; cost_paid += c; turnover += val
        rpnl[i] += val - c - basis[i] * frac
        basis[i] *= (1 - frac); sh[i] *= (1 - frac)

    for d in range(t0, t1):
        if ctx is not None:
            yield d
        if progress is not None and (d - t0) % 250 == 0:
            progress((d - t0) / max(1, t1 - t0))
        c_day = cost_paid
        if cash < 0:                                              # 차입 이자 (일할)
            intr = -cash * borrow_d
            cash -= intr; cost_paid += intr; borrow_paid += intr
        # (1) 상장폐지 강제 청산
        for i in np.nonzero(sh > 0)[0]:
            if d > last_idx[i] and last_idx[i] < end_ix:
                _sell(i, Cff[last_idx[i], i], d, "delist"); pend_sell.pop(i, None)
        # (2) 매도 체결
        for i, why in list(pend_sell.items()):
            if sh[i] <= 0:
                pend_sell.pop(i); continue
            px = Pex[d, i]
            if not TRD[d, i] or not np.isfinite(px):
                continue
            if Hv[d, i] == Lv[d, i] and Cv[d, i] / Cff[d - 1, i] - 1 <= -xc["limit"]:
                continue
            _sell(i, px, d, why); pend_sell.pop(i)
        # (2-1) 비중 축소: 종목 비중 상한 / 시장 폭 악화 시 보유분을 한도까지 (t−1 종가 판정 → t 체결)
        if (pos_cap or (br_trim and EXPO is not None)) and (sh > 0).any():
            hold_i = [i for i in np.nonzero(sh > 0)[0] if i not in pend_sell and TRD[d, i] and np.isfinite(Pex[d, i])]
            mv_prev = sh * np.nan_to_num(Cff[d - 1])
            if pos_cap:
                for i in hold_i:
                    w_i = mv_prev[i] / nav_prev
                    if w_i > pos_cap + 1e-9:
                        _trim(i, 1 - pos_cap / w_i, Pex[d, i])
                mv_prev = sh * np.nan_to_num(Cff[d - 1])
            if br_trim and EXPO is not None:
                cap_b = pf["max_gross"] * max(float(EXPO[m].iloc[d - 1]) for m in mcap if m in EXPO)
                g_now = mv_prev.sum() / nav_prev
                if g_now > cap_b + 1e-9 and hold_i:
                    frac = 1 - cap_b / g_now
                    for i in hold_i:
                        _trim(i, frac, Pex[d, i])
        # (3) 매수 체결
        blocked = set()
        if ctx is not None and ctx.get("block"):
            for k_, v_ in ctx["held"].items():
                if k_ != ctx["name"]:
                    blocked |= v_
        if pend_buy or pend_add:
            mv_prev = sh * np.nan_to_num(Cff[d - 1])
            gross_now = mv_prev.sum() / nav_prev
            mkt_w = {m: mv_prev[mk == m].sum() / nav_prev for m in mcap}
            if EXPO is not None:                                  # 신호일(t−1) 시장 폭 노출 배수
                e_m = {m: float(EXPO[m].iloc[d - 1]) if m in EXPO else 1.0 for m in mcap}
                cap_m = {m: mcap[m] * e_m[m] for m in mcap}
                gross_cap = pf["max_gross"] * max(e_m.values())
            else:
                cap_m, gross_cap = mcap, pf["max_gross"]
            for i, (w, _) in sorted(pend_buy.items(), key=lambda kv: -kv[1][1]):
                px = Pex[d, i]
                if sh[i] > 0 or not TRD[d, i] or not np.isfinite(px) or i in blocked:
                    continue
                pc = Cv[d - 1, i]
                if xc.get("gap_max") is not None and px / pc - 1 > xc["gap_max"]:
                    continue
                if Hv[d, i] == Lv[d, i] and Cv[d, i] / pc - 1 >= xc["limit"]:
                    continue
                w = min(w, gross_cap - gross_now, cap_m[mk[i]] - mkt_w[mk[i]])
                if w < 0.0025:
                    continue
                val = w * nav_prev if lev else min(w * nav_prev, cash / (1 + buy_c[i]))
                if val <= 0:
                    continue
                c = val * buy_c[i]
                cash -= val + c; cost_paid += c; turnover += val
                sh[i] = val / px; epx[i] = px; eatr[i] = ATR20[d - 1, i]
                peak[i] = max(px, Cv[d, i]) if np.isfinite(Cv[d, i]) else px; ent_t[i] = d
                stop[i] = -np.inf
                w_in[i] = w; basis[i] = val + c; adds[i] = 0; binv[i] = val + c; rpnl[i] = 0.0
                gross_now += w; mkt_w[mk[i]] += w
            # 피라미딩 추가 (신규 진입 다음 순서, 같은 한도 안에서)
            for i, w in list(pend_add.items()):
                px = Pex[d, i]
                if sh[i] <= 0 or not TRD[d, i] or not np.isfinite(px):
                    continue
                w = min(w, gross_cap - gross_now, cap_m[mk[i]] - mkt_w[mk[i]])
                if w < 0.0025:
                    continue
                val = w * nav_prev if lev else min(w * nav_prev, cash / (1 + buy_c[i]))
                if val <= 0:
                    continue
                c = val * buy_c[i]
                cash -= val + c; cost_paid += c; turnover += val
                sh[i] += val / px; basis[i] += val + c; binv[i] += val + c; adds[i] += 1
                gross_now += w; mkt_w[mk[i]] += w
            pend_buy, pend_add = {}, {}
        if ctx is not None:
            ctx["held"][ctx["name"]] = set(np.nonzero(sh > 0)[0].tolist())
        # (4) 평가
        held = sh > 0
        mv = (sh[held] * np.nan_to_num(Cff[d, held])).sum()
        nav = cash + mv
        navs.append(nav); gross_h.append(mv / nav if nav > 0 else 0); npos_h.append(int(held.sum()))
        if nav > 0:
            for i in np.nonzero(held)[0]:                          # 종목별 비중 기록 (집중도 점검용, 희소 형식)
                pos_log.append((d, i, sh[i] * np.nan_to_num(Cff[d, i]) / nav))
        cost_h.append(cost_paid - c_day)
        nav_prev = nav
        if d == t1 - 1 and not live:
            break
        # (5) 청산 판정
        for i in np.nonzero(held)[0]:
            if i in pend_sell:
                continue
            c_ = Cv[d, i]
            if not np.isfinite(c_):
                continue
            peak[i] = max(peak[i], c_)
            trail_hit = False
            if tr_on:
                lvl = peak[i] - ex["trailing_atr"]["k"] * ATRt[d, i]
                if ratchet:                                   # 손절선은 올라가기만 한다
                    stop[i] = max(stop[i], lvl) if np.isfinite(lvl) else stop[i]
                    lvl = stop[i]
                trail_hit = c_ < lvl
            why = None
            if STX[d, i]:
                why = "rule"
            elif trail_hit:
                why = "trail"
            elif ex["fixed_stop_atr"]["on"] and c_ < epx[i] - ex["fixed_stop_atr"]["k"] * eatr[i]:
                why = "stop"
            elif ex["fixed_stop_pct"]["on"] and c_ < epx[i] * (1 - ex["fixed_stop_pct"]["pct"]):
                why = "stop"
            elif ex["take_profit_pct"]["on"] and c_ > epx[i] * (1 + ex["take_profit_pct"]["pct"]):
                why = "target"
            elif ex["time_stop"]["on"] and d - ent_t[i] + 1 >= ex["time_stop"]["days"]:
                why = "time"
            if why:
                pend_sell[i] = why
            elif py_on and adds[i] < int(py.get("max_adds", 1)) and d - ent_t[i] >= int(py.get("min_days", 10)) \
                    and np.isfinite(PYL[d, i]) and c_ > PYL[d, i] \
                    and (not py.get("require_profit") or c_ > basis[i] / sh[i]):
                pend_add[i] = float(py.get("add_frac", 0.5)) * w_in[i]
        # (6) 진입 후보
        slots = pf["max_pos"] - (int(held.sum()) - len(pend_sell))
        if slots > 0:
            cand = np.nonzero(ENT[d] & ~held)[0]
            if len(cand):
                order = cand[np.argsort(-RNK[d, cand], kind="stable")]
                sec_cnt = {}
                if SEC is not None:
                    for j in np.nonzero(held)[0]:
                        if j not in pend_sell:
                            sec_cnt[SEC[d, j]] = sec_cnt.get(SEC[d, j], 0) + 1
                for i in order:
                    if slots <= 0:
                        break
                    if SEC is not None:
                        s_ = SEC[d, i]
                        if sec_cnt.get(s_, 0) >= pf["sector_max"]:
                            continue
                        sec_cnt[s_] = sec_cnt.get(s_, 0) + 1
                    atrp = ATR20[d, i] / Cv[d, i]
                    if not np.isfinite(atrp) or atrp <= 0:
                        continue
                    if sz["method"] == "risk":
                        w = min(sz["w_cap"], sz["risk_per_trade"] / (stop_k * atrp))
                    elif sz["method"] == "atr_inverse":
                        w = min(sz["w_cap"], sz["atr_target"] / atrp)
                    elif sz["method"] == "nav_pct":
                        w = sz.get("nav_pct", 0.04)
                    else:
                        w = sz["w_equal"]
                    pend_buy[i] = (w * scale, RNK[d, i])
                    slots -= 1

    idx = dates[t0:t0 + len(navs)]
    res = pd.DataFrame({"nav": navs, "gross": gross_h, "npos": npos_h, "cost": cost_h}, index=idx)
    tr = pd.DataFrame(trades, columns=["ticker", "t_in", "t_out", "px_in", "px_out", "reason", "avg_in", "pnl", "adds", "basis"])
    if len(tr):
        tr["date_in"] = dates[tr.t_in.values]
        tr["date_out"] = dates[tr.t_out.values]
        tr["hold_days"] = tr.t_out - tr.t_in
        tr["ret"] = tr.px_out / tr.px_in - 1
        tr["ret_net"] = tr.pnl / tr.basis                # 비용·추가매수 반영 실현 수익률
        tr["market"] = fs.market.reindex(tr.ticker).values
        names = fs.ds.meta["name"] if "name" in fs.ds.meta else None
        tr["name"] = names.reindex(tr.ticker).values if names is not None else ""
    if pos_log:
        pl = np.array(pos_log)
        res.attrs["weights"] = _Box(pd.DataFrame({"date": dates[pl[:, 0].astype(int)], "ticker": tick[pl[:, 1].astype(int)], "w": pl[:, 2]}))
    else:
        res.attrs["weights"] = _Box(pd.DataFrame(columns=["date", "ticker", "w"]))
    res.attrs.update(cost_paid=cost_paid, turnover=turnover, exec_price="O" if use_open else "HLC3",
                     borrow_paid=borrow_paid)
    # 현재 보유
    open_pos = [(tick[i], dates[ent_t[i]], epx[i], Cff[t0 + len(navs) - 1, i]) for i in np.nonzero(sh > 0)[0]]
    res.attrs["open_positions"] = open_pos
    if live and navs:
        d = t0 + len(navs) - 1
        k_tr = ex["trailing_atr"]["k"] if tr_on else None
        pos = []
        for i in np.nonzero(sh > 0)[0]:
            c_ = Cff[d, i]
            lvl = None
            if tr_on:
                lvl = stop[i] if ratchet else peak[i] - k_tr * ATRt[d, i]
            pos.append(dict(ticker=tick[i], entry_date=dates[ent_t[i]], entry_px=epx[i], avg_px=basis[i] / sh[i],
                            close=c_, weight=sh[i] * c_ / nav_prev, peak=peak[i], stop=lvl, hold_days=d - ent_t[i],
                            adds=int(adds[i]), sell=pend_sell.get(i), add_w=pend_add.get(i)))
        buys = [dict(ticker=tick[i], weight=w, score=r) for i, (w, r) in sorted(pend_buy.items(), key=lambda kv: -kv[1][1])]
        cap = pf["max_gross"] * (float(EXPO.iloc[d]) if EXPO is not None else 1.0)
        res.attrs["live"] = dict(asof=dates[d], nav=nav_prev, gross=gross_h[-1], gross_cap=cap,
                                 regime_on=bool(sig.regime.iloc[d].any()) if hasattr(sig.regime, "iloc") else True,
                                 positions=pos, buys=buys, cash=cash)
    _index_short_overlay(res, fs, spec)
    return res, tr
