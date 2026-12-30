"""테마 전략 — 월말 재배분 바스켓 (2026-12-29 논문 기반 검토 결과).

A. 테마 52주 고가 로테이션 (Hong·Jordan·Liu 2015 산업 52주 고가, George·Hwang 2004):
   매월 마지막 거래일 종가 기준 테마 지수(동일가중)의 '52주 최고치 대비 위치' 상위 K 테마 →
   각 테마 소속 종목 동일가중, 테마마다 1/K.
B. 주도 테마 × 52주 고가 주도주: 같은 상위 K 테마에서 종목별 '종가 ÷ 52주 최고가' 상위 n종목, 모두 동일가중
   (여러 테마에 겹치면 한 번만).
공통: 소속 종목 3개 이상인 테마만, 후보 테마 8개 미만이면 현금. t일 종가로 정하고 t+1일부터 수익.
비용 = 편도 cost × 비중 변화 합 (회전율 기준, 비중 드리프트 무시). 비교 기준 = 테마 소속 전 종목 동일가중.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import themes as T

KINDS = {
    "A": "A · 테마 52주 고가 로테이션 (상위 테마 전 종목)",
    "B": "B · 주도 테마 × 52주 고가 주도주",
}


def prepare(fs, themes: pd.DataFrame) -> dict:
    """테마별 소속표·지수·52주 고가 위치. 테마 목록이 바뀌면 다시 만든다."""
    C = fs.C
    cols = C.columns
    M, tix = {}, {}
    for k, g in themes.groupby("테마"):
        m = T.membership(fs, g).reindex(columns=cols, fill_value=False)
        if not m.values.any():
            continue
        M[k] = m
        tix[k] = T.theme_index(fs, g)
    tix = pd.DataFrame(tix).reindex(C.index)
    tn = pd.DataFrame({k: m.sum(axis=1) for k, m in M.items()}).reindex(C.index)
    anym = np.zeros(C.shape, bool)
    for m in M.values():
        anym |= m.values
    R = fs.R.fillna(0.0).values
    prev = np.r_[np.zeros((1, C.shape[1]), bool), anym[:-1]]
    with np.errstate(invalid="ignore"):
        cnt = prev.sum(axis=1)
        uni = np.where(cnt > 0, np.where(prev, R, 0.0).sum(axis=1) / np.maximum(cnt, 1), 0.0)
    h252 = fs.ds.H.rolling(252, min_periods=120).max()
    return dict(M=M, tix=tix, tn=tn, prox=tix / tix.rolling(252, min_periods=120).max(),
                sprox=C / h252, uni=pd.Series(uni, index=C.index), R=R, cols=cols, dates=C.index)


def _month_done(d: pd.Timestamp) -> bool:
    """d 다음 영업일이 다른 달이면(또는 12월 30일 이후 — 연말 휴장) 그 달은 끝난 것으로 본다."""
    nxt = d + pd.offsets.BDay(1)
    return nxt.month != d.month or (d.month == 12 and d.day >= 30)


def month_ends(dates: pd.DatetimeIndex, drop_partial=True) -> pd.DatetimeIndex:
    """달마다 마지막 거래일. 데이터 마지막 달이 아직 안 끝났으면 그 달은 뺀다."""
    s = pd.Series(dates, index=dates)
    me = pd.DatetimeIndex(s.groupby(dates.to_period("M")).max().values)
    if drop_partial and len(me) and me[-1] == dates[-1] and not _month_done(dates[-1]):
        me = me[:-1]
    return me


def top_themes(P: dict, t, K=3, min_n=3) -> pd.Series:
    """t일 테마 52주 고가 위치 상위 K (후보 8개 미만이면 빈 Series)."""
    p = P["prox"].loc[t].where(P["tn"].loc[t] >= min_n).dropna()
    if len(p) < 8:
        return pd.Series(dtype=float)
    return p.nlargest(K)


def weights(P: dict, t, kind="A", K=3, per=5) -> pd.Series:
    """t일 종가 기준 바스켓 비중 (종목코드 → 비중, 합 1). 조건 미달이면 빈 Series(현금)."""
    w: dict = {}
    top = top_themes(P, t, K)
    if top.empty:
        return pd.Series(dtype=float)
    if kind == "A":
        for k in top.index:
            m = P["M"][k].loc[t]
            xs = m.index[m.values]
            for x in xs:
                w[x] = w.get(x, 0.0) + 1.0 / len(top) / len(xs)
        return pd.Series(w)
    picks = []
    for k in top.index:
        m = P["M"][k].loc[t]
        xs = m.index[m.values]
        picks += list(P["sprox"].loc[t, xs].dropna().nlargest(int(per)).index)
    picks = list(dict.fromkeys(picks))
    return pd.Series(1.0 / len(picks), index=picks) if picks else pd.Series(dtype=float)


def backtest(P: dict, kind="A", K=3, per=5, cost=0.0025, start="2017-01-01", step=1) -> dict:
    """월말 재배분 시뮬레이션. step=3이면 3개월마다. 반환: 일간 수익률 r, 기준 uni, 재배분 기록, 연 비용."""
    dates, cols, R = P["dates"], P["cols"], P["R"]
    rb = month_ends(dates)
    rb = rb[rb >= pd.Timestamp(start) - pd.Timedelta(days=40)][::max(1, int(step))]
    rbs = set(rb)
    w = np.zeros(len(cols))
    out = np.zeros(len(dates))
    tc = np.zeros(len(dates))
    log = []
    for i, t in enumerate(dates):
        if i > 0:
            out[i] = float(np.dot(w, R[i]))
        if t in rbs:
            s = weights(P, t, kind, K, per)
            nw = np.zeros(len(cols))
            if len(s):
                nw[cols.get_indexer(s.index)] = s.values
            tc[i] = cost * np.abs(nw - w).sum()
            log.append(dict(날짜=t.date(), 테마=", ".join(top_themes(P, t, K).index), 종목수=int(len(s)),
                            회전율=float(np.abs(nw - w).sum() / 2)))
            w = nw
    r = pd.Series(out, index=dates) - pd.Series(tc, index=dates).shift(1).fillna(0.0)
    r = r.loc[start:]
    yrs = max(len(r) / 252, 1e-9)
    return dict(r=r, uni=P["uni"].loc[start:], log=pd.DataFrame(log),
                cost_yr=float(pd.Series(tc, index=dates).loc[start:].sum() / yrs))


def stats(r: pd.Series, bench: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 20:
        return {}
    yrs = len(r) / 252
    nav = (1 + r).cumprod()
    ex = (r - bench.reindex(r.index).fillna(0.0))
    sd = r.std()
    return {"CAGR %": 100 * (nav.iloc[-1] ** (1 / yrs) - 1),
            "Sharpe": float(r.mean() / sd * np.sqrt(252)) if sd > 0 else np.nan,
            "MDD %": 100 * float((nav / nav.cummax() - 1).min()),
            "기준 대비 연 초과 %": 100 * float(ex.mean() * 252),
            "IR": float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan}


def basket_table(fs, P: dict, t, kind="A", K=3, per=5) -> pd.DataFrame:
    """t일 종가 기준 바스켓 표 (테마·종목·비중·52주 고가 대비)."""
    w = weights(P, t, kind, K, per)
    if w.empty:
        return pd.DataFrame()
    top = top_themes(P, t, K)
    names = fs.ds.meta["name"] if "name" in fs.ds.meta else pd.Series(dtype=str)
    rows = []
    for x, wt in w.items():
        ths = [k for k in top.index if bool(P["M"][k].at[t, x])]
        rows.append({"테마": ", ".join(ths), "종목코드": x, "종목명": names.get(x, ""), "비중 %": 100 * wt,
                     "종가": float(fs.C.at[t, x]), "52주 고가 대비 %": 100 * (float(P["sprox"].at[t, x]) - 1),
                     "시가총액(억)": float(fs.ds.CAP.at[t, x]) if getattr(fs.ds, "CAP", None) is not None else np.nan})
    df = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(top.index)}
    df["_o"] = df["테마"].map(lambda s: order.get(s.split(", ")[0], 99))
    return df.sort_values(["_o", "52주 고가 대비 %"], ascending=[True, False]).drop(columns="_o").reset_index(drop=True)


def last_rebalance(dates: pd.DatetimeIndex, asof=None):
    """asof(기본 마지막 날) 이전의 가장 최근 월말 재배분일 (끝나지 않은 달 제외)."""
    asof = dates[-1] if asof is None else pd.Timestamp(asof)
    me = month_ends(dates[dates <= asof])
    return me[-1] if len(me) else None
