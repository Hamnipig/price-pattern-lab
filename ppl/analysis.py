"""강의 6·7강 방법론 도구: 노출 KPI, 노출을 맞춘 공정 비교, 강건성 스트레스, 독립 계좌 결합."""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd
from .features import FeatureStore
from .strategy import build_signals
from .engine import backtest
from .metrics import perf_stats


# ----------------------------------------------------------------------------- 노출 KPI
def exposure_stats(gross: pd.Series) -> dict:
    g = gross.dropna()
    if g.empty:
        return {}
    return {"평균 노출": g.mean(), "P80 노출": g.quantile(0.8), "최대 노출": g.max(),
            "100% 초과일 비율": (g > 1.0 + 1e-9).mean(), "무포지션일 비율": (g < 1e-9).mean()}


# ----------------------------------------------------------------------------- 공정 비교
def target_exposure(fs: FeatureStore, spec, target=0.70, kind="mean", sig=None, lo=0.1, hi=4.0, tol=0.01,
                    max_iter=9, progress=None):
    """진입 비중 배수(sizing.scale)를 이분 탐색해 평균(또는 P80) 노출을 target에 맞춘다.
    신호는 비중과 무관하므로 한 번만 만들고 NAV만 다시 계산한다 (강의: '평균노출 70% 운용', 'P80 = 100%').
    반환: (scale, res, trades, 탐색 기록)"""
    sig = sig if sig is not None else build_signals(fs, spec)
    hist = []
    best = None

    def run(scale):
        sp = copy.deepcopy(spec)
        sp["sizing"]["scale"] = float(scale) * float(spec["sizing"].get("scale", 1.0))
        r, t = backtest(fs, sig, sp)
        g = r.gross
        val = g.mean() if kind == "mean" else g.quantile(0.8)
        hist.append({"배수": scale, "노출": val, "CAGR": perf_stats(r.nav).get("CAGR")})
        return val, r, t, sp

    a, b = lo, hi
    for j in range(max_iter):
        m = (a * b) ** 0.5 if j else 1.0
        val, r, t, sp = run(m)
        if best is None or abs(val - target) < abs(best[0] - target):
            best = (val, m, r, t, sp)
        if progress:
            progress((j + 1) / max_iter)
        if abs(val - target) <= tol:
            break
        if val < target:
            a = m
        else:
            b = m
    val, m, r, t, sp = best
    return sp["sizing"]["scale"], r, t, pd.DataFrame(hist)


def efficiency_cagr(stats: dict) -> float | None:
    """평균노출 환산 CAGR = 실제 CAGR ÷ 평균 노출. 실제 계좌 수익률이 아닌 자금 효율 지표."""
    if stats.get("평균 노출"):
        return stats["CAGR"] / stats["평균 노출"]
    return None


# ----------------------------------------------------------------------------- 강건성
def cagr_excluding_year(nav: pd.Series, year: int) -> float:
    r = nav.pct_change().dropna()
    r = r[r.index.year != year]
    if r.empty:
        return np.nan
    yrs = len(r) / 252.0
    return float((1 + r).prod() ** (1 / yrs) - 1)


def stress_tests(fs: FeatureStore, spec, res, tr, bench=None, top_n=5, progress=None):
    """강의 F14 '무엇을 제거해야 성과가 줄어드는가' 재현:
    기준 / 비용 상향(매수 0.3%·매도 0.5%) / 최고 수익 연도 제외(연환산) / 최대 기여 1종목 제외 / 상위 기여 N종목 제외."""
    rows = {}

    def summ(r, label, note=""):
        s = perf_stats(r.nav, bench)
        rows[label] = {"CAGR": s.get("CAGR"), "MDD": s.get("MDD"), "Sharpe": s.get("Sharpe"), "비고": note}

    summ(res, "기준")
    steps = 4
    # 1) 비용 상향
    sp = copy.deepcopy(spec)
    sp["costs"].update(commission=0.0, slip_KOSPI=0.003, slip_KOSDAQ=0.003, tax_KOSPI=0.002, tax_KOSDAQ=0.002)
    r1, _ = backtest(fs, build_signals(fs, sp), sp)
    summ(r1, "비용 상향 (매수 0.3%·매도 0.5%)")
    if progress: progress(1 / steps)
    # 2) 최고 수익 연도 제외
    yr = res.nav.resample("YE").last()
    yret = pd.concat([res.nav.iloc[:1], yr]).pct_change().dropna()
    yret.index = yret.index.year
    best_y = int(yret.idxmax())
    rows[f"{best_y}년 제외 (연환산)"] = {"CAGR": cagr_excluding_year(res.nav, best_y), "MDD": None, "Sharpe": None,
                                     "비고": f"그해 수익률 {yret.max():.1%}"}
    if progress: progress(2 / steps)
    # 3) 상위 기여 종목 제외 (실현 손익 기준)
    if len(tr) and "pnl" in tr:
        contrib = tr.groupby("ticker")["pnl"].sum().sort_values(ascending=False)
        names = fs.ds.meta["name"] if "name" in fs.ds.meta else pd.Series(dtype=str)
        top1 = list(contrib.index[:1])
        sp = copy.deepcopy(spec)
        sp["universe"]["exclude"] = list(spec["universe"].get("exclude") or []) + top1
        r2, _ = backtest(fs, build_signals(fs, sp), sp)
        summ(r2, f"최대 기여 1종목 제외", ", ".join(f"{names.get(c, c)}" for c in top1))
        if progress: progress(3 / steps)
        topn = list(contrib.index[:top_n])
        sp = copy.deepcopy(spec)
        sp["universe"]["exclude"] = list(spec["universe"].get("exclude") or []) + topn
        r3, _ = backtest(fs, build_signals(fs, sp), sp)
        summ(r3, f"상위 기여 {top_n}종목 제외", ", ".join(f"{names.get(c, c)}" for c in topn))
    if progress: progress(1.0)
    if bench is not None:
        b = bench.reindex(res.index).ffill()
        s = perf_stats(b / b.iloc[0])
        rows["벤치마크 (참고)"] = {"CAGR": s.get("CAGR"), "MDD": s.get("MDD"), "Sharpe": s.get("Sharpe"), "비고": ""}
    return pd.DataFrame(rows).T


def contribution(tr: pd.DataFrame, fs: FeatureStore, top=15) -> pd.DataFrame:
    """종목별 실현 손익 기여 (NAV 시작값 1 기준)."""
    if not len(tr) or "pnl" not in tr:
        return pd.DataFrame()
    g = tr.groupby("ticker").agg(손익=("pnl", "sum"), 거래수=("pnl", "size"), 평균수익률=("ret_net", "mean"))
    g["이름"] = fs.ds.meta["name"].reindex(g.index).values if "name" in fs.ds.meta else ""
    g["시장"] = fs.market.reindex(g.index).values
    g["손익 비중"] = g["손익"] / g["손익"].clip(lower=0).sum()
    return g.sort_values("손익", ascending=False).head(top)


# ----------------------------------------------------------------------------- 독립 계좌 결합
def combine_accounts(navs: dict[str, pd.Series], weights: dict[str, float], rebalance="YE") -> pd.DataFrame:
    """독립 계좌 결합 (강의: '계좌를 나누는 것이 모델 분산이다').
    각 계좌는 자기 NAV대로 굴러가고, rebalance 주기(YE·QE·ME, None=재배분 없음) 말에만 목표 비중으로 재배분.
    재배분이 없으면 결합 NAV = Σ(초기비중 × 독립 NAV)와 매일 일치한다."""
    names = [k for k in navs if weights.get(k, 0) > 0]
    df = pd.DataFrame({k: navs[k] for k in names}).dropna(how="all").ffill()
    df = df.loc[df.notna().all(axis=1)]
    r = df.pct_change().fillna(0.0)
    w = np.array([weights[k] for k in names], dtype=float)
    w = w / w.sum()
    v = w.copy()
    out, sleeves = [], []
    for dt, row in r.iterrows():
        v = v * (1 + row.values)
        tot = v.sum()
        out.append(tot); sleeves.append(v / tot)
        if rebalance and _period_end(dt, r.index, rebalance):      # 주기의 마지막 거래일 종가에 재배분
            v = tot * w
    res = pd.DataFrame({"nav": out}, index=r.index)
    res[[f"비중:{k}" for k in names]] = np.array(sleeves)
    return res


def index_regime(ix: pd.Series, ma: int = 120, confirm: int = 1) -> pd.Series:
    """지수 국면: True=상승(지수 > ma일선), False=하락. confirm일 연속으로 반대편에 있어야 국면이 바뀐다(잦은 전환 방지).
    t일 값은 t일 종가까지만 쓴다. 이평선이 아직 없는 초기에는 상승으로 둔다."""
    ix = ix.astype(float)
    raw = (ix > ix.rolling(int(ma), min_periods=int(ma)).mean()).where(ix.rolling(int(ma)).mean().notna())
    state, run, out = True, 0, []
    for v in raw.values:
        if v != v:                                   # NaN
            out.append(state); continue
        v = bool(v)
        run = run + 1 if v != state else 0
        if run >= max(1, int(confirm)):
            state, run = v, 0
        out.append(state)
    return pd.Series(out, index=ix.index, dtype=bool)


def combine_accounts_regime(navs: dict[str, pd.Series], w_up: dict[str, float], w_down: dict[str, float],
                            regime: pd.Series, rebalance="ME", on_change=True, cost=0.003) -> pd.DataFrame:
    """국면에 따라 목표 비중이 바뀌는 독립 계좌 결합.
    - regime: True=상승 국면(w_up), False=하락 국면(w_down). t일 종가로 판정한 국면은 t+1일 종가에 재배분(미래 참조 없음).
    - 재배분 시점: rebalance 주기 말(YE·QE·ME, None=없음) + on_change면 국면이 바뀐 다음 날.
    - 비중 합이 1보다 작으면 나머지는 현금(수익 0), 1보다 크면 1로 정규화.
    - 재배분 비용 = 옮긴 금액 × cost (계좌 안 종목을 비율대로 사고판다고 가정)."""
    names = [k for k in navs if (w_up.get(k, 0) > 0 or w_down.get(k, 0) > 0)]
    df = pd.DataFrame({k: navs[k] for k in names}).dropna(how="all").ffill()
    df = df.loc[df.notna().all(axis=1)]
    r = df.pct_change().fillna(0.0)
    def tgt(w):
        a = np.array([max(0.0, float(w.get(k, 0))) for k in names])
        return a / a.sum() if a.sum() > 1 else a
    W = {True: tgt(w_up), False: tgt(w_down)}
    reg = regime.reindex(r.index).ffill().fillna(True).astype(bool)
    use = reg.shift(1).fillna(reg.iloc[0]).astype(bool)          # 어제 종가 국면 → 오늘 종가에 실행
    cur = bool(use.iloc[0])
    v = W[cur].copy(); cash = 1.0 - v.sum()
    out, sleeves, regs, costs, sw = [], [], [], [], []
    for i, (dt, row) in enumerate(r.iterrows()):
        v = v * (1 + row.values)
        tot = v.sum() + cash
        st_ = bool(use.iloc[i])
        changed = st_ != cur
        do = bool((on_change and changed) or (rebalance and _period_end(dt, r.index, rebalance)))
        c = 0.0
        if do:
            t = W[st_]
            c = cost * float(np.abs(t * tot - v).sum())
            tot -= c
            v = t * tot; cash = tot - v.sum()
            cur = st_
        out.append(tot); sleeves.append(v / tot); regs.append(st_); costs.append(c / (tot + c)); sw.append(do and changed)
    res = pd.DataFrame({"nav": out}, index=r.index)
    res[[f"비중:{k}" for k in names]] = np.array(sleeves)
    res["비중:현금"] = 1 - np.array(sleeves).sum(axis=1)
    res["국면"] = regs
    res["재배분비용"] = costs
    res["전환"] = sw
    return res


def _period_end(dt, idx, freq):
    """dt가 해당 주기의 마지막 거래일인지."""
    pos = idx.get_loc(dt)
    if pos == len(idx) - 1:
        return False
    nxt = idx[pos + 1]
    if freq == "YE":
        return nxt.year != dt.year
    if freq == "QE":
        return (nxt.quarter != dt.quarter) or (nxt.year != dt.year)
    if freq == "ME":
        return (nxt.month != dt.month) or (nxt.year != dt.year)
    return False


def combined_exposure(results: dict, comb: pd.DataFrame) -> dict:
    """독립 계좌 결합 기준 총 노출과 종목 집중도.
    results: {계좌: (res, tr)} — res.attrs['weights'](날짜·종목·계좌 내 비중) 필요. comb: combine_accounts 결과(비중:계좌 열)."""
    idx = comb.index
    gross = sum(comb[f"비중:{k}"] * results[k][0]["gross"].reindex(idx).fillna(0) for k in results)
    parts = []
    for k, (res, _) in results.items():
        w = res.attrs.get("weights")
        w = getattr(w, "value", w)
        if w is None or not len(w):
            continue
        w = w.copy()
        w["cw"] = w["w"].values * comb[f"비중:{k}"].reindex(w["date"]).values
        w["acct"] = k
        parts.append(w)
    if not parts:
        return {"gross": gross, "max_name": pd.Series(0.0, index=idx), "dup_days": 0.0, "by_name": pd.DataFrame()}
    allw = pd.concat(parts)
    by = allw.groupby(["date", "ticker"]).agg(cw=("cw", "sum"), n=("acct", "nunique"))
    max_name = by["cw"].groupby(level=0).max().reindex(idx).fillna(0.0)
    dup = (by["n"] >= 2).groupby(level=0).any().reindex(idx).fillna(False)
    return {"gross": gross, "max_name": max_name, "dup_days": float(dup.mean()), "by_name": by}
