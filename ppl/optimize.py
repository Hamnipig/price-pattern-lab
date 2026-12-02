"""파라미터 탐색: 그리드 / 랜덤, 표본 내 선택 → 표본 외 확인, 워크포워드, DSR.

과최적화 방지 원칙
  1) 선택은 표본 내(IS) 지표로만 한다. 표본 외(OOS)는 확인용.
  2) 시도한 조합 수를 기록하고 Deflated Sharpe Ratio로 보정한다.
  3) 최적점 하나보다 '주변도 좋은 평탄한 구간'을 고른다 (plateau 점수 제공).
"""
from __future__ import annotations
import copy, itertools, time
import numpy as np
import pandas as pd
from .features import FeatureStore
from .strategy import build_signals, set_path
from .engine import backtest
from .metrics import perf_stats, deflated_sharpe

OBJECTIVES = {"Sharpe": "Sharpe", "Calmar": "Calmar", "CAGR": "CAGR", "Sortino": "Sortino", "연 알파": "연 알파"}


def make_grid(space: dict, mode="grid", n_random=30, seed=0):
    """space: {경로: [값들]}"""
    keys = list(space)
    if mode == "grid":
        combos = list(itertools.product(*[space[k] for k in keys]))
    else:
        rng = np.random.default_rng(seed)
        allc = list(itertools.product(*[space[k] for k in keys]))
        idx = rng.choice(len(allc), size=min(n_random, len(allc)), replace=False)
        combos = [allc[i] for i in sorted(idx)]
    return [dict(zip(keys, c)) for c in combos]


def run_one(fs: FeatureStore, spec, bench, is_end):
    sig = build_signals(fs, spec)
    res, tr = backtest(fs, sig, spec)
    ie = pd.Timestamp(is_end) if is_end else None
    full = perf_stats(res.nav, bench, tr, res.gross)
    out = {f"전체 {k}": v for k, v in full.items() if k in ("CAGR", "Sharpe", "MDD", "Calmar", "Sortino", "연 알파", "평균 노출", "연간 거래 수", "평균 보유일")}
    if ie is not None:
        a, b = res.loc[:ie], res.loc[ie + pd.Timedelta(days=1):]
        for lab, sl in (("IS", a), ("OOS", b)):
            if len(sl) > 60:
                st = perf_stats(sl.nav / sl.nav.iloc[0], bench)
                for k in ("CAGR", "Sharpe", "MDD", "Calmar", "Sortino", "연 알파"):
                    out[f"{lab} {k}"] = st.get(k, np.nan)
    return out, res.nav


def search(fs: FeatureStore, base_spec, space: dict, bench, mode="grid", n_random=30, progress=None):
    combos = make_grid(space, mode, n_random)
    rows, navs = [], {}
    t0 = time.time()
    for j, c in enumerate(combos):
        spec = copy.deepcopy(base_spec)
        for p, v in c.items():
            set_path(spec, p, v)
        m, nav = run_one(fs, spec, bench, spec["period"].get("is_end"))
        rows.append({**{f"p:{k}": v for k, v in c.items()}, **m})
        navs[j] = nav
        if progress:
            progress((j + 1) / len(combos), f"{j + 1}/{len(combos)} 조합 · {time.time() - t0:.0f}초")
    return pd.DataFrame(rows), navs


def plateau_score(df: pd.DataFrame, params: list[str], col: str):
    """각 조합과 격자상 이웃(각 파라미터 ±1칸)의 지표 평균. 높고 평탄한 구간일수록 큼."""
    vals = {p: sorted(df[f"p:{p}"].unique()) for p in params}
    pos = {p: {v: i for i, v in enumerate(vals[p])} for p in params}
    key = {tuple(pos[p][r[f"p:{p}"]] for p in params): r[col] for _, r in df.iterrows()}
    out = []
    for _, r in df.iterrows():
        me = tuple(pos[p][r[f"p:{p}"]] for p in params)
        neigh = [key[n] for n in itertools.product(*[(i - 1, i, i + 1) for i in me]) if n in key]
        out.append(np.nanmean(neigh))
    return pd.Series(out, index=df.index)


def dsr_for_best(df: pd.DataFrame, navs: dict, objective_col: str, is_end):
    """IS 기준 최고 조합의 IS 일간 수익률에 대해 DSR 계산 (시도 수 = 조합 수)."""
    if objective_col not in df or df[objective_col].isna().all():
        return {}
    best = int(df[objective_col].idxmax())
    ie = pd.Timestamp(is_end) if is_end else None

    def is_ret(nav):
        s = nav.loc[:ie] if ie is not None else nav
        return s.pct_change().dropna()
    srs = [is_ret(n).mean() / is_ret(n).std() for n in navs.values() if is_ret(n).std() > 0]
    out = deflated_sharpe(is_ret(navs[best]), len(navs), float(np.var(srs)) if len(srs) > 1 else 0.0)
    out["best_index"] = best
    return out


def walk_forward(df: pd.DataFrame, navs: dict, train_years=3, test_years=1, objective="Sharpe"):
    """미리 계산한 조합별 NAV로 롤링 선택: 직전 train_years 성과 1위 조합을 다음 test_years에 사용.
    반환: 이어 붙인 표본 외 NAV, 구간별 선택 기록."""
    rets = pd.DataFrame({j: n.pct_change() for j, n in navs.items()}).dropna(how="all")
    years = sorted(set(rets.index.year))
    pieces, log = [], []
    for y in years[train_years::test_years]:
        tr = rets[(rets.index.year >= y - train_years) & (rets.index.year < y)]
        te = rets[(rets.index.year >= y) & (rets.index.year < y + test_years)]
        if len(tr) < 120 or te.empty:
            continue
        if objective == "CAGR":
            score = (1 + tr).prod() - 1
        elif objective == "Calmar":
            nav_ = (1 + tr.fillna(0)).cumprod()
            score = ((1 + tr).prod() - 1) / -(nav_ / nav_.cummax() - 1).min()
        else:
            score = tr.mean() / tr.std()
        j = int(score.idxmax())
        pieces.append(te[j])
        log.append({"검증 시작": te.index[0].date(), "검증 끝": te.index[-1].date(), "선택 조합": j,
                    **{c: df.loc[j, c] for c in df.columns if c.startswith("p:")},
                    "검증 구간 수익률": (1 + te[j]).prod() - 1})
    if not pieces:
        return None, pd.DataFrame()
    r = pd.concat(pieces).fillna(0)
    return (1 + r).cumprod(), pd.DataFrame(log)
