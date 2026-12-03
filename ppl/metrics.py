"""성과 지표, 다중검정 보정(Deflated Sharpe Ratio)."""
from __future__ import annotations
from statistics import NormalDist
import numpy as np
import pandas as pd

_N = NormalDist()


def perf_stats(nav: pd.Series, bench: pd.Series | None = None, trades: pd.DataFrame | None = None,
               gross: pd.Series | None = None, turnover: float | None = None) -> dict:
    nav = nav.dropna()
    if len(nav) < 20:
        return {}
    r = nav.pct_change().dropna()
    yrs = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    dd = nav / nav.cummax() - 1
    out = {"CAGR": cagr, "변동성": vol, "Sharpe": (r.mean() * 252) / vol if vol > 0 else np.nan,
           "MDD": dd.min(), "Calmar": cagr / -dd.min() if dd.min() < 0 else np.nan,
           "Sortino": (r.mean() * 252) / (r[r < 0].std() * np.sqrt(252)) if (r < 0).any() else np.nan}
    if bench is not None:
        b = bench.reindex(nav.index).ffill()
        br = b.pct_change()
        rr = pd.concat([r, br], axis=1, sort=True).dropna()
        if len(rr) > 20 and rr.iloc[:, 1].var() > 0:
            beta = np.cov(rr.iloc[:, 0], rr.iloc[:, 1])[0, 1] / rr.iloc[:, 1].var()
            out["벤치 CAGR"] = (b.iloc[-1] / b.iloc[0]) ** (1 / yrs) - 1
            out["베타"] = beta
            out["연 알파"] = (rr.iloc[:, 0].mean() - beta * rr.iloc[:, 1].mean()) * 252
            act = rr.iloc[:, 0] - rr.iloc[:, 1]
            out["정보비율"] = act.mean() / act.std() * np.sqrt(252) if act.std() > 0 else np.nan
    if gross is not None:
        g = gross.reindex(nav.index)
        out["평균 노출"] = g.mean()
        out["P80 노출"] = g.quantile(0.8)
        out["최대 노출"] = g.max()
        out["100% 초과일"] = (g > 1.0 + 1e-9).mean()
        if out["평균 노출"] > 0:
            out["노출 환산 CAGR"] = out["CAGR"] / out["평균 노출"]      # 자금 효율 지표 (실제 계좌 수익률 아님)
    if turnover is not None:
        out["연 회전율(편도)"] = turnover / 2 / yrs / nav.mean()
    if trades is not None and len(trades):
        t = trades
        rt = t["ret_net"] if "ret_net" in t else t.ret                 # 비용·추가매수 반영 수익률 우선
        w, l = rt[rt > 0], rt[rt <= 0]
        out.update({"연간 거래 수": len(t) / yrs, "승률": (rt > 0).mean(),
                    "평균 이익": w.mean() if len(w) else np.nan, "평균 손실": l.mean() if len(l) else np.nan,
                    "손익비": -w.mean() / l.mean() if len(w) and len(l) and l.mean() < 0 else np.nan,
                    "평균 보유일": t.hold_days.mean()})
    return out


def split_stats(res: pd.DataFrame, trades: pd.DataFrame, bench: pd.Series, is_end: str | None):
    """같은 실행 결과를 표본 내 / 표본 외로 잘라 지표 계산."""
    out = {"전체": perf_stats(res.nav, bench, trades, res.gross, res.attrs.get("turnover"))}
    if is_end:
        ie = pd.Timestamp(is_end)
        for lab, sl, tm in (("표본 내", res.loc[:ie], trades[trades.date_out <= ie] if len(trades) else trades),
                            ("표본 외", res.loc[ie + pd.Timedelta(days=1):], trades[trades.date_out > ie] if len(trades) else trades)):
            if len(sl) > 20:
                out[lab] = perf_stats(sl.nav / sl.nav.iloc[0], bench, tm, sl.gross)
    return out


def yearly(nav: pd.Series, bench: pd.Series | None = None, gross: pd.Series | None = None):
    def yr(s):
        y = s.resample("YE").last()
        y = pd.concat([s.iloc[:1], y]).pct_change().dropna()
        y.index = y.index.year
        return y
    out = pd.DataFrame({"전략": yr(nav)})
    if bench is not None:
        out["벤치"] = yr(bench.reindex(nav.index).ffill())
        out["초과"] = out["전략"] - out["벤치"]
    if gross is not None:
        out["평균 노출"] = gross.groupby(gross.index.year).mean()
    return out


def drawdown(nav: pd.Series):
    return nav / nav.cummax() - 1


def deflated_sharpe(returns: pd.Series, n_trials: int, sr_trials_var: float) -> dict:
    """Bailey & López de Prado (2014) Deflated Sharpe Ratio.
    returns: 선택된 전략의 일간 수익률, n_trials: 시도한 조합 수,
    sr_trials_var: 시도한 조합들의 (일간) Sharpe 분산.
    반환 DSR = 다중검정을 감안해 '진짜 Sharpe > 0'일 확률."""
    r = returns.dropna()
    T = len(r)
    if T < 30 or r.std() == 0:
        return {"DSR": np.nan}
    sr = r.mean() / r.std()
    sk = ((r - r.mean()) ** 3).mean() / r.std() ** 3
    ku = ((r - r.mean()) ** 4).mean() / r.std() ** 4
    g = 0.5772156649
    n = max(int(n_trials), 1)
    if n > 1 and sr_trials_var > 0:
        sr0 = np.sqrt(sr_trials_var) * ((1 - g) * _N.inv_cdf(1 - 1 / n) + g * _N.inv_cdf(1 - 1 / (n * np.e)))
    else:
        sr0 = 0.0
    denom = np.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-12))
    z = (sr - sr0) * np.sqrt(T - 1) / denom
    return {"DSR": _N.cdf(z), "SR(연)": sr * np.sqrt(252), "기준 SR0(연)": sr0 * np.sqrt(252),
            "왜도": sk, "첨도": ku, "시도 수": n}
