"""블록형 전략 스펙 -> 신호.

스펙은 JSON으로 저장 가능한 dict다. 구조:
    universe   유니버스 필터
    regime     시장 국면 (지수 > N일선일 때만 신규 매수)
    gates      필수 관문. 'ALL' + 시장별('KOSPI','KOSDAQ') 블록 dict, 각 블록 {"on": bool, ...파라미터}
    trigger    시장별 진입 트리거 {"type": ..., ...파라미터}
    rank       동시 신호 순위 = 요인별 횡단면 백분위의 가중합 {"weights": {...}, "params": {...}}
    exits      청산 블록 dict, 각 {"on": bool, ...}
    sizing / portfolio / execution / costs / period

새 로직은 GATES / TRIGGERS / RANK_FACTORS / EXITS 에 함수 하나와 메타데이터를 추가하면
대시보드와 최적화기에 자동으로 나타난다.
"""
from __future__ import annotations
import copy, json, hashlib
from dataclasses import dataclass
import numpy as np
import pandas as pd
from .features import FeatureStore

# ---------------------------------------------------------------------------
# 블록 카탈로그 (label, 설명, 파라미터 메타: (기본값, 최소, 최대, 단계))
# ---------------------------------------------------------------------------
GATES = {
    "trend": dict(label="장기 상승 추세", desc="P>MA장기, MA중기>MA장기, (선택) P>MA중기",
                  params=dict(ma_long=(200, 50, 300, 10), ma_mid=(50, 10, 150, 5), price_above_mid=(True,))),
    "vol_cap": dict(label="변동성 상한", desc="σn < 같은 시장 유니버스의 q분위 (극단 변동 종목 제외)",
                    params=dict(n=(20, 10, 120, 5), q=(0.9, 0.5, 0.99, 0.01))),
    "no_chase": dict(label="당일 급등 추격 금지", desc="당일 수익률 < max_ret",
                     params=dict(max_ret=(0.10, 0.03, 0.30, 0.01))),
    "ma_align": dict(label="이동평균 정배열", desc="MA빠름 > MA중간 > MA느림",
                     params=dict(fast=(20, 5, 60, 5), mid=(60, 20, 120, 5), slow=(120, 60, 250, 10))),
    "momentum": dict(label="최근 수익률 하한", desc="n일 수익률 > min_ret",
                     params=dict(n=(60, 20, 252, 5), min_ret=(0.05, -0.2, 0.5, 0.01))),
    "near_high": dict(label="52주 고가 근접", desc="P / n일 최고가 > min_ratio",
                      params=dict(n=(252, 60, 252, 12), min_ratio=(0.85, 0.5, 1.0, 0.01))),
    "min_price": dict(label="최저 주가", desc="P ≥ min_px 원 (동전주 제외)",
                      params=dict(min_px=(1000, 0, 10000, 500))),
    "uptrend_only_long": dict(label="장기 추세 위 (역추세용)", desc="P > MA n (상승 추세 안의 눌림만)",
                              params=dict(n=(200, 50, 300, 10))),
}

TRIGGERS = {
    "breakout": dict(label="N일 신고가 돌파 + 거래대금", desc="P > 직전 n일 최고 종가, tv_lo < TV/TVMA < tv_hi",
                     params=dict(n=(20, 5, 120, 5), tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 50.0, 0.5))),
    "breakout_confirm": dict(label="돌파 후 안착 확인", desc="t-1 돌파(+거래대금 급증) → t 돌파선 위 & TV ≥ 20일 평균",
                             params=dict(n=(20, 5, 120, 5), tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 50.0, 0.5))),
    "volume_surge": dict(label="거래대금 급증", desc="tv_lo < TV/TVMA < tv_hi, (선택) 양봉",
                         params=dict(tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 50.0, 0.5), require_up=(True,))),
    "ma_cross": dict(label="이동평균 골든크로스", desc="MA빠름이 MA느림을 오늘 상향 돌파",
                     params=dict(fast=(20, 5, 60, 5), slow=(60, 20, 200, 5))),
    "rsi_oversold": dict(label="RSI 과매도 (역추세)", desc="RSI(n) < th",
                         params=dict(n=(2, 2, 14, 1), th=(10.0, 1.0, 40.0, 1.0))),
    "zscore_low": dict(label="볼린저 하단 이탈 (역추세)", desc="(P−MA n)/σ < th",
                       params=dict(n=(20, 10, 60, 5), th=(-2.0, -3.5, -0.5, 0.1))),
    "n_day_low": dict(label="N일 신저가 종가 (역추세)", desc="P < 직전 n일 최저 종가",
                      params=dict(n=(5, 3, 20, 1))),
    "none": dict(label="트리거 없음 (관문만)", desc="관문 통과 상태면 매일 후보", params={}),
}

RANK_FACTORS = {
    "near_high": dict(label="52주 고가 근접도", n=252),
    "risk_adj_mom": dict(label="위험조정 모멘텀 (n일)", n=60),
    "mom": dict(label="수익률 모멘텀 (n일)", n=120),
    "low_vol": dict(label="저변동성 (n일)", n=60),
    "tv_ratio": dict(label="거래대금 급증도", n=20),
    "oversold": dict(label="과매도 깊이 (RSI 낮을수록)", n=2),
    "liquidity": dict(label="유동성 (20일 평균 거래대금)", n=20),
    "m1_score": dict(label="모델1 이진 점수", n=0),
}

EXITS = {
    "ma_break": dict(label="이동평균 이탈", desc="P < MA n", params=dict(n=(50, 5, 200, 5))),
    "trailing_atr": dict(label="추적 손절 (ATR)", desc="P < 보유 중 최고 종가 − k·ATR",
                         params=dict(k=(2.5, 1.0, 6.0, 0.25), atr_n=(20, 10, 60, 5))),
    "fixed_stop_atr": dict(label="고정 손절 (ATR)", desc="P < 진입가 − k·ATR", params=dict(k=(2.0, 1.0, 6.0, 0.25))),
    "fixed_stop_pct": dict(label="고정 손절 (%)", desc="P < 진입가 × (1 − pct)", params=dict(pct=(0.08, 0.02, 0.3, 0.01))),
    "take_profit_pct": dict(label="목표 수익 (%)", desc="P > 진입가 × (1 + pct)", params=dict(pct=(0.2, 0.02, 1.0, 0.01))),
    "time_stop": dict(label="보유 기간 상한", desc="보유 거래일 ≥ days", params=dict(days=(60, 1, 250, 1))),
    "ma_revert": dict(label="평균 회귀 도달 (역추세)", desc="P > MA n", params=dict(n=(5, 3, 50, 1))),
    "rsi_above": dict(label="RSI 과열 (역추세)", desc="RSI(n) > th", params=dict(n=(2, 2, 14, 1), th=(70.0, 50.0, 95.0, 1.0))),
    "ma_atr_band": dict(label="MA−k·ATR 이탈", desc="P < MA n − k·ATR20", params=dict(n=(20, 5, 100, 5), k=(2.0, 0.5, 5.0, 0.25))),
    "m1_score_below": dict(label="모델1 점수 하락", desc="모델1 점수 < th", params=dict(th=(5, 1, 9, 1))),
}

MARKETS = ("KOSPI", "KOSDAQ")


def default_spec(name="새 전략"):
    return {
        "name": name,
        "universe": {"tv_min_eok": 50.0, "common_only": True, "exclude_admin": True},
        "regime": {"on": True, "ma": 200, "source": "own"},
        "gates": {"ALL": {k: {"on": False, **{p: v[0] for p, v in m["params"].items()}} for k, m in GATES.items()},
                  "KOSPI": {}, "KOSDAQ": {}},
        "trigger": {m: {"type": "breakout", **{p: v[0] for p, v in TRIGGERS["breakout"]["params"].items()}} for m in MARKETS},
        "rank": {"weights": {"near_high": 0.5, "risk_adj_mom": 0.5}, "params": {k: v["n"] for k, v in RANK_FACTORS.items()}},
        "exits": {k: {"on": False, **{p: v[0] for p, v in m["params"].items()}} for k, m in EXITS.items()},
        "sizing": {"method": "risk", "risk_per_trade": 0.0025, "stop_k": 2.5, "w_cap": 0.05, "w_equal": 0.02,
                   "atr_target": 0.005},
        "portfolio": {"max_pos": 30, "max_gross": 1.0, "kosdaq_cap": 0.4, "sector_max": 3},
        "execution": {"price": "O", "gap_max": 0.07, "limit": 0.295},
        "costs": {"commission": 0.00015, "tax_KOSPI": 0.0020, "tax_KOSDAQ": 0.0020,
                  "slip_KOSPI": 0.00075, "slip_KOSDAQ": 0.0015},
        "period": {"start": "2016-12-01", "end": None, "is_end": "2021-12-31"},
    }


def spec_hash(spec) -> str:
    s = json.dumps({k: v for k, v in spec.items() if k != "name"}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def get_path(spec, path):
    cur = spec
    for p in path.split("."):
        cur = cur[p]
    return cur


def set_path(spec, path, value):
    parts = path.split(".")
    cur = spec
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def tunable_params(spec) -> dict:
    """현재 켜져 있는 블록의 숫자 파라미터 경로 -> (현재값, 최소, 최대, 단계)."""
    out = {}
    for scope, blocks in spec["gates"].items():
        for k, b in blocks.items():
            if b.get("on"):
                for p, meta in GATES[k]["params"].items():
                    if len(meta) == 4:
                        out[f"gates.{scope}.{k}.{p}"] = (b[p],) + meta[1:]
    for m, t in spec["trigger"].items():
        for p, meta in TRIGGERS[t["type"]]["params"].items():
            if len(meta) == 4:
                out[f"trigger.{m}.{p}"] = (t[p],) + meta[1:]
    for k, b in spec["exits"].items():
        if b.get("on"):
            for p, meta in EXITS[k]["params"].items():
                out[f"exits.{k}.{p}"] = (b[p],) + meta[1:]
    if spec["regime"]["on"]:
        out["regime.ma"] = (spec["regime"]["ma"], 50, 300, 10)
    out["universe.tv_min_eok"] = (spec["universe"]["tv_min_eok"], 0, 500, 10)
    s = spec["sizing"]
    if s["method"] == "risk":
        out["sizing.risk_per_trade"] = (s["risk_per_trade"], 0.001, 0.01, 0.0005)
        out["sizing.w_cap"] = (s["w_cap"], 0.01, 0.2, 0.01)
    out["portfolio.max_pos"] = (spec["portfolio"]["max_pos"], 5, 100, 5)
    return out


# ---------------------------------------------------------------------------
# 신호 생성
# ---------------------------------------------------------------------------
@dataclass
class Signals:
    entry: pd.DataFrame
    rank: pd.DataFrame
    state_exit: pd.DataFrame
    regime: pd.DataFrame
    base: pd.DataFrame


def _gate(fs: FeatureStore, k, p, base):
    C = fs.C
    if k == "trend":
        g = (C > fs.ma(p["ma_long"])) & (fs.ma(p["ma_mid"]) > fs.ma(p["ma_long"]))
        if p.get("price_above_mid", True):
            g &= C > fs.ma(p["ma_mid"])
        return g
    if k == "vol_cap":
        sd = fs.std_ret(int(p["n"]))
        return sd < fs.xs_quantile_by_market(sd, base, float(p["q"]))
    if k == "no_chase":
        return fs.R < p["max_ret"]
    if k == "ma_align":
        return (fs.ma(p["fast"]) > fs.ma(p["mid"])) & (fs.ma(p["mid"]) > fs.ma(p["slow"]))
    if k == "momentum":
        return fs.mom(int(p["n"])) > p["min_ret"]
    if k == "near_high":
        return fs.near_high(int(p["n"])) > p["min_ratio"]
    if k == "min_price":
        return C >= p["min_px"]
    if k == "uptrend_only_long":
        return C > fs.ma(int(p["n"]))
    raise KeyError(k)


def _trigger(fs: FeatureStore, t):
    C, typ = fs.C, t["type"]
    if typ in ("breakout", "breakout_confirm"):
        n = int(t["n"])
        tvr = fs.tv_ratio(20)
        surge = (tvr > t["tv_lo"]) & (tvr < t["tv_hi"])
        if typ == "breakout":
            return (C > fs.hh_prev(n)) & surge
        lvl = fs.hh_prev(n).shift(1)
        brk = (C.shift(1) > lvl) & surge.shift(1, fill_value=False)
        return brk & (C > lvl) & (fs.TV >= fs.tvma(20).shift(1))
    if typ == "volume_surge":
        tvr = fs.tv_ratio(20)
        g = (tvr > t["tv_lo"]) & (tvr < t["tv_hi"])
        return g & (fs.R > 0) if t.get("require_up", True) else g
    if typ == "ma_cross":
        f, s = fs.ma(int(t["fast"])), fs.ma(int(t["slow"]))
        return (f > s) & (f.shift(1) <= s.shift(1))
    if typ == "rsi_oversold":
        return fs.rsi(int(t["n"])) < t["th"]
    if typ == "zscore_low":
        return fs.zscore(int(t["n"])) < t["th"]
    if typ == "n_day_low":
        return C < fs.ll_prev(int(t["n"]))
    if typ == "none":
        return pd.DataFrame(True, index=C.index, columns=C.columns)
    raise KeyError(typ)


def m1_score(fs: FeatureStore):
    C = fs.C
    CA = (C > fs.ma(200)) & (fs.ma(50) > fs.ma(200))
    CB = (fs.ma(20) > fs.ma(60)) & (fs.ma(60) > fs.ma(120))
    CC = fs.mom(60) > 0.05
    CD = fs.near_high(252) > 0.85
    CE = fs.tv_ratio(20) > 1.5
    CF = C > fs.hh_prev(20)
    sd = fs.std_ret(20)
    base = fs.tradable
    CG = sd < fs.xs_quantile_by_market(sd, base, 0.9)
    return (2 * CA.astype(int) + CB + CC + CD + 2 * CE.astype(int) + CF + CG).astype(float)


def _factor(fs: FeatureStore, k, n):
    if k == "near_high":
        return fs.near_high(int(n))
    if k == "risk_adj_mom":
        return fs.risk_adj_mom(int(n))
    if k == "mom":
        return fs.mom(int(n))
    if k == "low_vol":
        return -fs.std_ret(int(n))
    if k == "tv_ratio":
        return fs.tv_ratio(int(n))
    if k == "oversold":
        return -fs.rsi(int(n))
    if k == "liquidity":
        return fs.tvma(int(n))
    if k == "m1_score":
        return m1_score(fs)
    raise KeyError(k)


def regime_mask(fs: FeatureStore, spec):
    C = fs.C
    out = pd.DataFrame(True, index=C.index, columns=C.columns)
    r = spec["regime"]
    if not r["on"]:
        return out
    for m in fs.market.unique():
        key = m if r.get("source", "own") == "own" else r["source"]
        s = fs.ds.index_for(key)
        ok = (s > s.rolling(int(r["ma"]), min_periods=int(r["ma"])).mean()).values
        cols = fs.market.index[fs.market == m]
        out[cols] = np.repeat(ok[:, None], len(cols), axis=1)
    return out


def build_signals(fs: FeatureStore, spec) -> Signals:
    C = fs.C
    u = spec["universe"]
    base = (fs.tvma(20) >= u["tv_min_eok"]) & fs.tradable
    if u.get("common_only", True):
        base &= fs.is_common
    if u.get("markets"):
        allowed = fs.market.isin(u["markets"])
        base &= pd.DataFrame(np.repeat(allowed.values[None, :], len(C), 0), index=C.index, columns=C.columns)
    if u.get("exclude_admin", True) and fs.ds.admin is not None:
        base &= ~fs.ds.admin.fillna(False).astype(bool)
    gate_all = pd.DataFrame(True, index=C.index, columns=C.columns)
    for k, b in spec["gates"].get("ALL", {}).items():
        if b.get("on"):
            gate_all &= _gate(fs, k, b, base).fillna(False)
    entry = pd.DataFrame(False, index=C.index, columns=C.columns)
    for m in MARKETS:
        mcols = fs.market.index[fs.market == m]
        if len(mcols) == 0:
            continue
        g = gate_all[mcols].copy()
        for k, b in spec["gates"].get(m, {}).items():
            if b.get("on"):
                g &= _gate(fs, k, b, base)[mcols].fillna(False)
        trig = _trigger(fs, spec["trigger"][m])[mcols].fillna(False)
        entry[mcols] = g & trig
    entry &= base
    # 순위
    w = {k: v for k, v in spec["rank"]["weights"].items() if v}
    rank = pd.DataFrame(0.0, index=C.index, columns=C.columns)
    for k, wt in w.items():
        n = spec["rank"]["params"].get(k, RANK_FACTORS[k]["n"])
        rank += wt * fs.pct_rank(_factor(fs, k, n), base).fillna(0)
    rank += 1e-6 * fs.pct_rank(fs.tvma(20), base).fillna(0)          # 동점 처리
    # 상태형 청산
    st = pd.DataFrame(False, index=C.index, columns=C.columns)
    ex = spec["exits"]
    if ex["ma_break"]["on"]:
        st |= C < fs.ma(int(ex["ma_break"]["n"]))
    if ex["ma_revert"]["on"]:
        st |= C > fs.ma(int(ex["ma_revert"]["n"]))
    if ex["rsi_above"]["on"]:
        st |= fs.rsi(int(ex["rsi_above"]["n"])) > ex["rsi_above"]["th"]
    if ex["ma_atr_band"]["on"]:
        st |= C < fs.ma(int(ex["ma_atr_band"]["n"])) - ex["ma_atr_band"]["k"] * fs.atr(20)
    if ex["m1_score_below"]["on"]:
        st |= m1_score(fs) < ex["m1_score_below"]["th"]
    return Signals(entry=entry.fillna(False).astype(bool), rank=rank, state_exit=st.fillna(False),
                   regime=regime_mask(fs, spec), base=base)
