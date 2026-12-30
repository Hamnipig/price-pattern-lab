"""실전 신호: 전략을 데이터 마지막 날까지 돌려 '다음 거래일에 할 주문'과 현재 모델 보유 현황을 정리한다.

- 모델 포트폴리오: 전략 시작일부터 규칙대로 운용했다고 가정한 보유 종목 (백테스트 엔진과 같은 로직, live=True)
- 내 보유 종목 점검: 실제 계좌 보유 종목(진입일·진입가)을 넣으면 같은 청산 규칙으로 오늘 매도 여부를 판정
신호는 마지막 날 종가로 판정하고, 주문은 다음 거래일 체결(시가 또는 HLC3)을 전제로 한다.
"""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
from .features import FeatureStore
from .strategy import build_signals, state_exit_parts, regime_mask
from .engine import backtest
from .krx import normalize_code

REASON = {"trail": "추적 손절 (종가 < 손절선)", "stop": "고정 손절", "target": "목표 수익 도달", "time": "보유 기간 상한",
          "delist": "상장폐지·자료 종료"}


def _names(fs):
    return fs.ds.meta["name"] if "name" in fs.ds.meta else pd.Series(dtype=str)


def _rule_reasons(fs, spec, sig, d, ticker):
    out = [lab for lab, part in state_exit_parts(fs, spec) if bool(part[ticker].iloc[d])]
    if spec.get("breadth", {}).get("on") and spec["breadth"].get("exit_all") and not bool(sig.regime[ticker].iloc[d]):
        out.append("시장 폭 악화 (전량 매도)")
    if spec["regime"].get("on") and spec["regime"].get("exit_all") and not bool(regime_mask(fs, spec)[ticker].iloc[d]):
        out.append(f"지수 {int(spec['regime']['ma'])}일선 아래 (국면 이탈 · 전량 매도)")
    return ", ".join(out) or "청산 규칙"


ALERT_MIN_CAP = 1000   # 바닥 반등 알림 최소 시가총액(억원)


def live_orders(fs: FeatureStore, spec, account: float | None = None, asof=None):
    """반환: dict(summary, buys, sells, adds, holds, candidates). account(원)를 주면 주문 금액·대략 수량을 붙인다.
    asof: 이 날짜 종가 기준으로 계산 (기본: 데이터 마지막 날). 과거 날짜로 넣으면 그날 냈을 주문을 재현한다."""
    sp = copy.deepcopy(spec)
    sp["period"]["end"] = str(pd.Timestamp(asof).date()) if asof is not None else None
    sig = build_signals(fs, sp)
    res, tr = backtest(fs, sig, sp, live=True)
    L = res.attrs["live"]
    dates = fs.C.index
    d = int(dates.get_loc(L["asof"]))
    names, mkt = _names(fs), fs.market
    C = fs.C.iloc[d]
    R = fs.R.iloc[d]
    tvr = (fs.TV / fs.tvma(20).shift(1)).iloc[d]
    cap = fs.ds.CAP.iloc[d] if getattr(fs.ds, "CAP", None) is not None else None
    nav_won = account

    def money(w, px):
        if not nav_won or not np.isfinite(px) or px <= 0:
            return np.nan, np.nan
        amt = w * nav_won
        return amt, np.floor(amt / px)

    # 매도·보유
    sells, holds, adds = [], [], []
    for p in L["positions"]:
        t = p["ticker"]
        base = {"종목코드": t, "종목명": names.get(t, ""), "시장": mkt.get(t, ""), "진입일": p["entry_date"].date(),
                "보유일": p["hold_days"], "평균단가": p["avg_px"], "종가": p["close"],
                "수익률": p["close"] / p["avg_px"] - 1 if p["avg_px"] else np.nan, "비중": p["weight"]}
        if p["sell"]:
            why = _rule_reasons(fs, sp, sig, d, t) if p["sell"] == "rule" else REASON.get(p["sell"], p["sell"])
            amt, q = money(p["weight"], p["close"])
            sells.append({**base, "매도 사유": why, "매도 금액(원)": amt, "수량(대략)": q})
        else:
            stop = p["stop"]
            holds.append({**base, "손절선": stop, "손절까지": (stop / p["close"] - 1) if stop and np.isfinite(stop) else np.nan,
                          "추가매수 횟수": p["adds"]})
            if p["add_w"]:
                amt, q = money(p["add_w"], p["close"])
                adds.append({**base, "추가 비중": p["add_w"], "매수 금액(원)": amt, "수량(대략)": q})
    # 매수
    k_tr = sp["exits"]["trailing_atr"]["k"] if sp["exits"]["trailing_atr"]["on"] else None
    atr = fs.atr(int(sp["exits"]["trailing_atr"]["atr_n"])).iloc[d] if k_tr else None
    gross_after = L["gross"] - sum(p["weight"] for p in L["positions"] if p["sell"]) + sum(a["추가 비중"] for a in adds)
    ba = fs.bottom_alert()
    ba_rec = fs.bottom_alert_recent(60).iloc[d]
    buys = []
    for j, b in enumerate(L["buys"], 1):
        t, w = b["ticker"], b["weight"]
        room = max(0.0, L["gross_cap"] - gross_after)
        fill = min(w, room)
        gross_after += fill
        amt, q = money(fill, C[t])
        buys.append({"순위": j, "종목코드": t, "종목명": names.get(t, ""), "시장": mkt.get(t, ""), "목표 비중": w,
                     "한도 내 비중": fill, "종가": C[t], "당일 등락률": R[t], "거래대금(억)": fs.TV.iloc[d][t],
                     "거래대금/20일평균": tvr[t], "시가총액(억)": cap[t] if cap is not None else np.nan,
                     "참고 손절선": C[t] - k_tr * atr[t] if k_tr else np.nan, "순위 점수": b["score"],
                     "매수 금액(원)": amt, "수량(대략)": q, "⚠ 60일 내 바닥 알림": bool(ba_rec.get(t, False))})
    # 후보 전체 (슬롯·한도로 못 산 것 포함)
    ent = (sig.entry & sig.regime).iloc[d]
    cand = ent[ent].index
    picked = {b["ticker"] for b in L["buys"]}
    held = {p["ticker"] for p in L["positions"]}
    cands = pd.DataFrame({"종목코드": cand, "종목명": [names.get(t, "") for t in cand], "시장": [mkt.get(t, "") for t in cand],
                          "순위 점수": sig.rank.iloc[d][cand].values, "종가": C[cand].values, "당일 등락률": R[cand].values,
                          "거래대금/20일평균": tvr[cand].values, "⚠ 60일 내 바닥 알림": ba_rec[cand].values,
                          "상태": ["매수" if t in picked else ("보유 중" if t in held else "슬롯·한도 초과") for t in cand]})
    cands = cands.sort_values("순위 점수", ascending=False).reset_index(drop=True)
    # 바닥 반등 알림 (검토 대상): 최근 5거래일 안에 새로 뜬 알림, 전략 유니버스와 무관하게 거래대금 10억+·시가총액 1,000억+ 보통주
    lo = max(0, d - 4)
    win = ba.iloc[lo:d + 1]
    ic = fs.is_common
    elig = (fs.tvma(20).iloc[d] >= 10) & (ic.iloc[d] if isinstance(ic, pd.DataFrame) else ic) & (C >= 1000)
    if fs.ds.admin is not None:
        elig &= ~fs.ds.admin.iloc[d].fillna(False).astype(bool)
    if cap is not None:
        elig &= cap.reindex(elig.index) >= ALERT_MIN_CAP
    hit = [t for t in win.columns[(win > 0).any().values] if elig.get(t, False)]
    alerts = pd.DataFrame()
    if hit:
        last_day = {t: win[t][win[t] > 0].index[-1] for t in hit}
        kind = {t: int(win[t][win[t] > 0].iloc[-1]) for t in hit}
        hi252 = fs.ds.H.iloc[max(0, d - 251):d + 1].max()
        alerts = pd.DataFrame({"종목코드": hit, "종목명": [names.get(t, "") for t in hit], "시장": [mkt.get(t, "") for t in hit],
                               "알림": [{1: "급락 뒤 급반등", 2: "50일선 회복", 3: "20일선 돌파·안착", 4: "20일선 돌파 후 추세 지속"}[kind[t]] for t in hit],
                               "알림일": [last_day[t].date() for t in hit], "종가": C[hit].values,
                               "52주 고점 대비": (C[hit] / hi252[hit] - 1).values,
                               "5일 수익률": (C[hit] / fs.C.iloc[max(0, d - 5)][hit] - 1).values,
                               "시장 대비 5일 초과": fs.excess_ret(5).iloc[d][hit].values,
                               "거래대금/20일평균": tvr[hit].values,
                               "시가총액(억)": cap[hit].values if cap is not None else np.nan})
        alerts = alerts.sort_values(["알림일", "시가총액(억)"], ascending=[False, False]).reset_index(drop=True)
    # 감시 목록: 관문은 모두 통과했고 진입 사건(트리거)만 남은 종목
    watch = pd.DataFrame()
    if getattr(sig, "setup", None) is not None:
        su = sig.setup.iloc[d]
        wl = [t for t in su[su].index if t not in set(cand) and t not in held]
        if wl:
            rsi2 = fs.rsi(2).iloc[d]
            exr = fs.excess_ret(60).iloc[d]
            rs = fs.rs_line()
            rs_off = (rs.iloc[d] / rs.iloc[max(0, d - 59):d + 1].max() - 1)
            watch = pd.DataFrame({"종목코드": wl, "종목명": [names.get(t, "") for t in wl], "시장": [mkt.get(t, "") for t in wl],
                                  "순위 점수": sig.rank.iloc[d][wl].values, "종가": C[wl].values, "당일 등락률": R[wl].values,
                                  "시장 대비 60일 초과": exr[wl].values, "상대강도선 60일 고점 대비": rs_off[wl].values,
                                  "RSI(2)": rsi2[wl].values, "시가총액(억)": cap[wl].values if cap is not None else np.nan})
            watch = watch.sort_values("순위 점수", ascending=False).head(60).reset_index(drop=True)
    # 국면
    reg = {}
    for m in sorted(mkt.unique()):
        cols = mkt.index[mkt == m]
        reg[m] = bool(sig.regime[cols].iloc[d].any()) if len(cols) else None
    nxt = dates[d] + pd.offsets.BDay(1)
    summary = dict(asof=dates[d].date(), next_day=nxt.date(), exec_price="시가" if res.attrs["exec_price"] == "O" else "HLC3(일중 평균 근사)",
                   n_hold=len(L["positions"]), n_sell=len(sells), n_buy=len(buys), n_add=len(adds), n_cand=len(cands),
                   gross=L["gross"], gross_cap=L["gross_cap"], gross_after=gross_after, regime=reg,
                   nav=float(res.nav.iloc[-1]), cagr_since_start=None, start=sp["period"]["start"],
                   short_now=L.get("short_now"), short_next=L.get("short_next"), short_index=L.get("short_index"))
    return dict(summary=summary, buys=pd.DataFrame(buys), sells=pd.DataFrame(sells), adds=pd.DataFrame(adds),
                holds=pd.DataFrame(holds), candidates=cands, watch=watch, alerts=alerts, res=res, trades=tr,
                _ctx=dict(sig=sig, d=d, cand=set(cand), held=held, picked=picked))


def watch_dropouts(fs, spec, out, prev_codes, top=60) -> pd.DataFrame:
    """전에 감시 목록에 있다가 이번에 빠진 종목과 그 이유.
    이유: 진입 신호 발생(매수 후보로 이동) / 모델 보유 중 / 순위 밖(조건은 유지) / 조건 이탈(어떤 관문·유니버스 조건을 못 넘었는지)."""
    from .strategy import _gate, GATES
    ctx = out["_ctx"]; sig, d = ctx["sig"], ctx["d"]
    now = set(out["watch"]["종목코드"]) if len(out["watch"]) else set()
    gone = [t for t in prev_codes if t not in now]
    if not gone:
        return pd.DataFrame()
    C = fs.C; dt = C.index[d]
    names = fs.ds.meta["name"] if "name" in fs.ds.meta else pd.Series(dtype=str)
    setup_now = sig.setup.iloc[d] if sig.setup is not None else pd.Series(False, index=C.columns)
    u = spec["universe"]
    cap = fs.ds.CAP.iloc[max(0, d - 1)] if getattr(fs.ds, "CAP", None) is not None else None   # 유니버스는 전일 시총 기준
    tvma = fs.tvma(20).iloc[d]
    gate_rows = {}
    for scope, gates in spec["gates"].items():
        for k, b in gates.items():
            if b.get("on"):
                gate_rows[(scope, k)] = _gate(fs, k, b, sig.base).iloc[d]
    exr = fs.excess_ret(60).iloc[d]
    rs = fs.rs_line(); rs_off = rs.iloc[d] / rs.iloc[max(0, d - 59):d + 1].max() - 1
    rows = []
    for t in gone:
        px = C[t].iloc[d] if t in C.columns else np.nan
        if t in ctx["held"] or t in ctx["picked"]:
            why = "진입 신호 발생 → 모델 매수/보유"
        elif t in ctx["cand"]:
            why = "진입 신호 발생 → 매수 후보(한도·슬롯 때문에 미매수)"
        elif bool(setup_now.get(t, False)):
            why = f"순위 밖으로 밀림(조건은 유지, 상위 {top}개만 표시)"
        elif t not in C.columns or not np.isfinite(px):
            why = "거래 정지·상장폐지 등으로 시세 없음"
        else:
            bad = []
            if not bool(sig.base.iloc[d].get(t, False)):
                if cap is not None and u.get("cap_min_eok") and not (cap.get(t, np.nan) >= u["cap_min_eok"]):
                    bad.append(f"시가총액 {u['cap_min_eok']:,.0f}억 미만")
                if not (tvma.get(t, np.nan) >= u["tv_min_eok"]):
                    bad.append(f"20일 평균 거래대금 {u['tv_min_eok']:,.0f}억 미만")
                if getattr(fs.ds, "admin", None) is not None and bool(fs.ds.admin.iloc[d].get(t, False)):
                    bad.append("관리종목 지정")
                if not bad:
                    bad.append("유니버스 조건(시장·거래 가능 여부 등)")
            for (scope, k), g in gate_rows.items():
                if not bool(g.get(t, False)):
                    bad.append(GATES.get(k, {}).get("label", k))
            why = "조건 이탈: " + (", ".join(bad) if bad else "확인 불가")
        rows.append({"종목코드": t, "종목명": names.get(t, ""), "사유": why, "종가": px,
                     "당일 등락률": fs.R[t].iloc[d] if t in fs.R.columns else np.nan,
                     "시장 대비 60일 초과": exr.get(t, np.nan), "상대강도선 60일 고점 대비": rs_off.get(t, np.nan)})
    return pd.DataFrame(rows)


def _resolve(fs, key):
    key = str(key).strip()
    if not key:
        return None
    names = _names(fs)
    code = normalize_code(key) if any(ch.isdigit() for ch in key) else None
    if code and code in fs.C.columns:
        return code
    hit = names[names == key]
    return hit.index[0] if len(hit) else None


def check_holdings(fs: FeatureStore, spec, holdings: pd.DataFrame) -> pd.DataFrame:
    """실제 보유 종목 점검. holdings 열: 종목(코드 또는 이름), 진입일, 진입가(선택).
    전략의 청산 규칙을 마지막 날 종가로 판정한다 (추적 손절은 진입일 이후 최고 종가 기준)."""
    sp = copy.deepcopy(spec)
    sig = build_signals(fs, sp)
    parts = state_exit_parts(fs, sp)
    ex = sp["exits"]
    C = fs.C
    d = len(C.index) - 1
    while d > 0 and C.iloc[d].notna().sum() == 0:
        d -= 1
    names = _names(fs)
    rows = []
    for _, h in holdings.iterrows():
        t = _resolve(fs, h.get("종목", ""))
        if t is None:
            rows.append({"입력": h.get("종목", ""), "판정": "종목을 찾지 못함"})
            continue
        s = C[t]
        c_ = s.iloc[d]
        e_date = pd.Timestamp(h.get("진입일")) if pd.notna(h.get("진입일")) and str(h.get("진입일")).strip() else None
        e_ix = C.index.searchsorted(e_date) if e_date is not None else max(0, d - 1)
        e_px = float(h.get("진입가")) if pd.notna(h.get("진입가")) and str(h.get("진입가")).strip() not in ("", "nan") else float(s.iloc[e_ix]) if np.isfinite(s.iloc[e_ix]) else np.nan
        why, stop = [], np.nan
        if not np.isfinite(c_):
            rows.append({"입력": h.get("종목", ""), "종목코드": t, "종목명": names.get(t, ""), "판정": "마지막 날 시세 없음(거래정지 등)"})
            continue
        why += [lab for lab, part in parts if bool(part[t].iloc[d])]
        if sp.get("breadth", {}).get("on") and sp["breadth"].get("exit_all") and not bool(sig.regime[t].iloc[d]):
            why.append("시장 폭 악화 (전량 매도)")
        if sp["regime"].get("on") and sp["regime"].get("exit_all") and not bool(regime_mask(fs, sp)[t].iloc[d]):
            why.append(f"지수 {int(sp['regime']['ma'])}일선 아래 (국면 이탈 · 전량 매도)")
        if ex["trailing_atr"]["on"]:
            k = ex["trailing_atr"]["k"]
            atr = fs.atr(int(ex["trailing_atr"]["atr_n"]))[t]
            seg = s.iloc[e_ix:d + 1]
            pk = np.maximum.accumulate(np.r_[e_px if np.isfinite(e_px) else -np.inf, seg.fillna(-np.inf).values])[1:]
            lv = pk - k * atr.iloc[e_ix:d + 1].values
            stop = np.nanmax(lv) if ex["trailing_atr"].get("ratchet") else lv[-1]
            if c_ < stop:
                why.append("추적 손절 (종가 < 손절선)")
        if ex["fixed_stop_atr"]["on"] and np.isfinite(e_px):
            lvl = e_px - ex["fixed_stop_atr"]["k"] * fs.atr(20)[t].iloc[max(e_ix - 1, 0)]
            stop = lvl if not np.isfinite(stop) else max(stop, lvl)
            if c_ < lvl:
                why.append("고정 손절 (ATR)")
        if ex["fixed_stop_pct"]["on"] and np.isfinite(e_px) and c_ < e_px * (1 - ex["fixed_stop_pct"]["pct"]):
            why.append("고정 손절 (%)")
        if ex["take_profit_pct"]["on"] and np.isfinite(e_px) and c_ > e_px * (1 + ex["take_profit_pct"]["pct"]):
            why.append("목표 수익 도달")
        if ex["time_stop"]["on"] and d - e_ix + 1 >= ex["time_stop"]["days"]:
            why.append("보유 기간 상한")
        rows.append({"입력": h.get("종목", ""), "종목코드": t, "종목명": names.get(t, ""), "시장": fs.market.get(t, ""),
                     "진입일": C.index[min(e_ix, d)].date(), "진입가": e_px, "종가": c_,
                     "수익률": c_ / e_px - 1 if np.isfinite(e_px) and e_px else np.nan,
                     "손절선": stop, "손절까지": stop / c_ - 1 if np.isfinite(stop) else np.nan,
                     "판정": "매도" if why else "보유", "사유": ", ".join(why)})
    return pd.DataFrame(rows)
