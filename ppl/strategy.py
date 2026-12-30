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
import json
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
    "rel_strength": dict(label="상대강도 상위 N (Skip-1M 모멘텀)", desc="전일(t−1) 기준 C(t−skip)/C(t−n)−1 순위가 유니버스 상위 top 안",
                         params=dict(n=(252, 60, 252, 21), skip=(21, 0, 63, 1), top=(60, 10, 300, 10))),
    "ema_trend": dict(label="EMA 추세", desc="P > EMA n (지연이 짧은 지수이동평균)", params=dict(n=(50, 5, 250, 5))),
    "abs_trend": dict(label="절대추세 3조건 (강의 6·7강)", desc="MA빠름 > MA느림 & MA빠름 전일 대비 상승 & MA느림 전일 대비 상승",
                      params=dict(fast=(20, 5, 60, 5), slow=(40, 10, 120, 5))),
    "rs_excess": dict(label="시장 대비 초과수익 하한", desc="n일 수익률 − 소속 시장 지수 n일 수익률 > min_ex (국면과 무관하게 시장을 이기는 종목)",
                      params=dict(n=(60, 20, 252, 5), min_ex=(0.20, -0.2, 2.0, 0.05))),
    "rs_line_high": dict(label="상대강도선 신고가 근접", desc="(종가 ÷ 시장 지수)가 n일 최고치의 (1 − tol) 이상 — 시장보다 강한 상태가 지금도 유지",
                         params=dict(n=(60, 20, 252, 5), tol=(0.05, 0.0, 0.3, 0.01))),
    "smooth_trend": dict(label="꾸준한 상승 (정보 연속성)", desc="Da·Gurun·Warachka(2014) ID ≤ max_id — 하루 급등보다 작은 상승이 쌓인 추세",
                         params=dict(n=(60, 20, 252, 5), max_id=(0.0, -0.5, 0.5, 0.05))),
    "macd": dict(label="MACD 상승 국면", desc="MACD(빠름·느림 EMA 차) > 신호선 (above_signal), MACD > 0 (above_zero). 둘 다 켜면 둘 다 만족",
                 params=dict(fast=(12, 5, 30, 1), slow=(26, 10, 60, 1), sig=(9, 3, 20, 1), above_signal=(True,), above_zero=(True,))),
    "trend_r2": dict(label="꾸준한 우상향 (회귀 R²)", desc="로그 종가 n일 직선 회귀: 연율 기울기 > min_slope & R² ≥ min_r2 — 직선에 가깝게 오른 종목 (Clenow 2015)",
                     params=dict(n=(90, 20, 252, 10), min_r2=(0.6, 0.0, 0.99, 0.05), min_slope=(0.0, -0.5, 5.0, 0.05))),
    "no_bottom_alert": dict(label="최근 바닥 반등 알림 종목 제외",
                            desc="최근 n일 안에 '급락 뒤 급반등'·'깊은 이격 뒤 50일선 회복' 알림이 있었던 종목은 신규 진입 안 함 "
                                 "(알림 종목은 추세 확인 신호가 나도 60일 성과가 나빴음)",
                            params=dict(n=(60, 10, 250, 10))),
    "no_lottery": dict(label="복권형 급등 이력 제외", desc="최근 n일 중 하루라도 max_r 넘게 오른 날이 있으면 제외 — 한국 MAX 효과(하루 급등 종목의 이후 저조한 수익)",
                       params=dict(n=(20, 5, 60, 5), max_r=(0.15, 0.05, 0.30, 0.01))),
    "max_runup": dict(label="단기 과열 제외", desc="최근 n일 수익률 ≤ max_ret — 며칠 새 급등한 종목은 단기 반전 위험으로 제외",
                      params=dict(n=(5, 2, 20, 1), max_ret=(0.25, 0.05, 1.0, 0.05))),
    "day_return_band": dict(label="신호일 상승률 구간 (Quality·Power·Impulse 분류)",
                            desc="lo < R ≤ hi (lo_incl·hi_incl로 경계 포함 여부). 예: Quality R ≤ 5%, Power 5% < R < 10%, Impulse R ≥ 10%",
                            params=dict(lo=(-1.0, -1.0, 0.3, 0.01), hi=(0.05, 0.0, 10.0, 0.01), lo_incl=(False,), hi_incl=(True,))),
}

TRIGGERS = {
    "breakout": dict(label="N일 신고가 돌파 + 거래대금", desc="P > 직전 n일 최고 종가(또는 고가: use_high), tv_lo < TV/TVMA < tv_hi (tv_lo=0이면 거래대금 조건 없음, tv_prev=전일까지 20일 평균 대비)",
                     params=dict(n=(20, 5, 120, 5), tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 1e9, 0.5), use_high=(False,), tv_prev=(False,))),
    "breakout_confirm": dict(label="돌파 후 안착 확인", desc="t-1 돌파(+거래대금 급증) → t 돌파선 위 & TV ≥ 20일 평균",
                             params=dict(n=(20, 5, 120, 5), tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 50.0, 0.5))),
    "volume_surge": dict(label="거래대금 급증", desc="tv_lo < TV/TVMA < tv_hi, (선택) 양봉",
                         params=dict(tv_lo=(1.5, 0.0, 5.0, 0.1), tv_hi=(5.0, 1.5, 50.0, 0.5), require_up=(True,))),
    "ma_cross": dict(label="이동평균 골든크로스", desc="MA빠름이 MA느림을 오늘 상향 돌파",
                     params=dict(fast=(20, 5, 60, 5), slow=(60, 20, 200, 5))),
    "macd_cross": dict(label="MACD 신호선 상향 돌파", desc="MACD가 신호선을 최근 within일 안에 상향 돌파했고 지금도 위 (above_zero 켜면 돌파일에 MACD > 0 — 상승 추세 안의 재가속)",
                       params=dict(fast=(12, 5, 30, 1), slow=(26, 10, 60, 1), sig=(9, 3, 20, 1), within=(1, 1, 20, 1), above_zero=(False,))),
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
    "mom_skip": dict(label="12-1 모멘텀 (최근 1개월 제외)", n=252),
    "rs_excess": dict(label="시장 대비 초과수익 (n일)", n=60),
    "fip": dict(label="추세 연속성 (−ID, n일)", n=60),
    "reg_slope_r2": dict(label="조정 기울기 (연율 회귀 기울기 × R², n일)", n=90),
    "reg_r2": dict(label="추세 직선성 (로그 종가 회귀 R², n일)", n=90),
}

EXITS = {
    "ma_break": dict(label="이동평균 이탈", desc="P < MA n", params=dict(n=(50, 5, 200, 5))),
    "trailing_atr": dict(label="추적 손절 (ATR)", desc="P < 보유 중 최고 종가 − k·ATR (ratchet: 손절선 하향 금지)",
                         params=dict(k=(2.5, 1.0, 6.0, 0.25), atr_n=(20, 5, 60, 5), ratchet=(False,))),
    "fixed_stop_atr": dict(label="고정 손절 (ATR)", desc="P < 진입가 − k·ATR", params=dict(k=(2.0, 1.0, 6.0, 0.25))),
    "fixed_stop_pct": dict(label="고정 손절 (%)", desc="P < 진입가 × (1 − pct)", params=dict(pct=(0.08, 0.02, 0.3, 0.01))),
    "take_profit_pct": dict(label="목표 수익 (%)", desc="P > 진입가 × (1 + pct)", params=dict(pct=(0.2, 0.02, 1.0, 0.01))),
    "time_stop": dict(label="보유 기간 상한", desc="보유 거래일 ≥ days", params=dict(days=(60, 1, 250, 1))),
    "ma_revert": dict(label="평균 회귀 도달 (역추세)", desc="P > MA n", params=dict(n=(5, 3, 50, 1))),
    "rsi_above": dict(label="RSI 과열 (역추세)", desc="RSI(n) > th", params=dict(n=(2, 2, 14, 1), th=(70.0, 50.0, 95.0, 1.0))),
    "ma_atr_band": dict(label="MA−k·ATR 이탈", desc="P < MA n − k·ATR20", params=dict(n=(20, 5, 100, 5), k=(2.0, 0.5, 5.0, 0.25))),
    "m1_score_below": dict(label="모델1 점수 하락", desc="모델1 점수 < th", params=dict(th=(5, 1, 9, 1))),
    "trend_break": dict(label="추세 이탈 (절대추세 3조건 미충족)", desc="MA빠름>MA느림·두 선 상승 중 하나라도 깨지면 청산 (강의 6·7강)",
                        params=dict(fast=(20, 5, 60, 5), slow=(40, 10, 120, 5))),
    "rs_break": dict(label="상대강도선 이탈", desc="(종가 ÷ 시장 지수)가 n일 이동평균 아래로 — 시장보다 약해지기 시작하면 청산",
                     params=dict(n=(20, 5, 60, 5))),
    "macd_break": dict(label="MACD 하락 전환", desc="MACD < 신호선 (below_zero 켜면 MACD < 0일 때만)",
                       params=dict(fast=(12, 5, 30, 1), slow=(26, 10, 60, 1), sig=(9, 3, 20, 1), below_zero=(False,))),
    "r2_break": dict(label="우상향 붕괴 (회귀)", desc="로그 종가 n일 회귀 기울기 ≤ 0 이거나 R² < min_r2",
                     params=dict(n=(60, 20, 252, 10), min_r2=(0.3, 0.0, 0.95, 0.05))),
}

MARKETS = ("KOSPI", "KOSDAQ")

BREADTH_KINDS = {
    "trend": "추세 폭: (추세 상승 − 추세 하락) ÷ 판정 종목. 상승 = MA빠름>MA느림 & 두 선 모두 전일보다 상승",
    "net_adv": "순상승비율: (상승 종목 − 하락 종목) ÷ 유효 종목",
    "above_ma": "N일선 위 종목 비중",
    "hi_lo": "신고가 − 신저가: (N일 신고가 종목 − N일 신저가 종목) ÷ 유효 종목",
    "trend_pos": "추세 유지 비율: 절대추세 3조건(MA빠름>MA느림 & 두 선 상승)을 만족하는 종목 ÷ 판정 종목",
}

DEFAULT_BREADTH = {"on": False, "kind": "trend", "fast": 20, "slow": 40, "ma_n": 200, "hl_n": 252, "smooth": 1,
                   "universe": "all", "source": "own", "mode": "gate", "rule": "quantile",
                   "off_below": 0.2, "on_above": 0.2, "scale_lo": 0.1, "scale_hi": 0.5, "scale_floor": 0.0,
                   "min_obs": 252, "exit_all": False, "trim": False}


DEFAULT_INDEX_SHORT = {"on": False, "mode": "trend", "rule": "ma60_down", "min_exposure": 0.50, "below": 0.30, "confirm": "none",
                       "size": 0.20, "index": "KOSPI", "fee_year": 0.01, "trade_cost": 0.0005}
INDEX_SHORT_MODES = {"trend": "지수 이평선 하락 추세 (롱을 들고 있을 때 헤지)", "low_exposure": "롱 노출이 낮을 때 (모델 약세 판단)"}
INDEX_SHORT_RULES = {"ma60_down": "지수 < 60일선 & 60일선 하락 (5일 전보다 낮음)",
                     "ma120_down": "지수 < 120일선 & 120일선 하락",
                     "ma40_down": "지수 < 40일선 & 40일선 하락",
                     "ma20_40_down": "20일선 < 40일선 & 두 선 모두 하락 (모델 추세 조건의 반대)",
                     "align_5_20_60": "5일 < 20일 < 60일선 역배열 & 60일선 하락",
                     "ma200": "지수 < 200일선", "ma60": "지수 < 60일선", "ma20_60": "20일선 < 60일선", "none": "추가 조건 없음"}
INDEX_SHORT_CONFIRM = {k: INDEX_SHORT_RULES[k] for k in ("none", "ma200", "ma20_60", "ma60")}


def default_spec(name="새 전략"):
    return {
        "name": name,
        "universe": {"tv_min_eok": 50.0, "common_only": True, "exclude_admin": True, "top_cap": 0, "top_tv": 0, "exclude": []},
        "regime": {"on": True, "ma": 200, "source": "own"},
        "breadth": dict(DEFAULT_BREADTH),
        "gates": {"ALL": {k: {"on": False, **{p: v[0] for p, v in m["params"].items()}} for k, m in GATES.items()},
                  "KOSPI": {}, "KOSDAQ": {}},
        "trigger": {m: {"type": "breakout", **{p: v[0] for p, v in TRIGGERS["breakout"]["params"].items()}} for m in MARKETS},
        "rank": {"weights": {"near_high": 0.5, "risk_adj_mom": 0.5}, "params": {k: v["n"] for k, v in RANK_FACTORS.items()}},
        "exits": {k: {"on": False, **{p: v[0] for p, v in m["params"].items()}} for k, m in EXITS.items()},
        "sizing": {"method": "risk", "risk_per_trade": 0.0025, "stop_k": 2.5, "w_cap": 0.05, "w_equal": 0.02,
                   "atr_target": 0.005, "nav_pct": 0.04, "scale": 1.0},
        "pyramid": {"on": False, "min_days": 10, "lookback": 10, "use_high": True, "add_frac": 0.5, "max_adds": 1, "require_profit": False},
        "index_short": dict(DEFAULT_INDEX_SHORT),
        "portfolio": {"max_pos": 30, "max_gross": 1.0, "kosdaq_cap": 0.4, "sector_max": 3, "pos_cap": 0.0},
        "execution": {"price": "O", "gap_max": 0.07, "limit": 0.295},
        "costs": {"commission": 0.00015, "tax_KOSPI": 0.0020, "tax_KOSDAQ": 0.0020,
                  "slip_KOSPI": 0.00075, "slip_KOSDAQ": 0.0015, "borrow_rate": 0.04},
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
    b = spec.get("breadth", {})
    if b.get("on"):
        if b["mode"] == "gate":
            q = b["rule"] == "quantile"
            out["breadth.off_below"] = (b["off_below"], 0.0 if q else -100.0, 1.0 if q else 100.0, 0.05 if q else 5.0)
            out["breadth.on_above"] = (b["on_above"], 0.0 if q else -100.0, 1.0 if q else 100.0, 0.05 if q else 5.0)
        else:
            out["breadth.scale_lo"] = (b["scale_lo"], 0.0, 1.0, 0.05)
            out["breadth.scale_hi"] = (b["scale_hi"], 0.0, 1.0, 0.05)
        if b["kind"] == "trend":
            out["breadth.fast"] = (b["fast"], 5, 60, 5)
            out["breadth.slow"] = (b["slow"], 10, 120, 5)
        out["breadth.smooth"] = (b["smooth"], 1, 60, 1)
    out["universe.tv_min_eok"] = (spec["universe"]["tv_min_eok"], 0, 500, 10)
    s = spec["sizing"]
    if s["method"] == "risk":
        out["sizing.risk_per_trade"] = (s["risk_per_trade"], 0.001, 0.01, 0.0005)
        out["sizing.w_cap"] = (s["w_cap"], 0.01, 0.2, 0.01)
    out["portfolio.max_pos"] = (spec["portfolio"]["max_pos"], 5, 100, 5)
    if s["method"] == "nav_pct":
        out["sizing.nav_pct"] = (s.get("nav_pct", 0.04), 0.01, 0.5, 0.01)
    out["sizing.scale"] = (s.get("scale", 1.0), 0.25, 3.0, 0.05)
    if spec.get("pyramid", {}).get("on"):
        out["pyramid.min_days"] = (spec["pyramid"]["min_days"], 1, 60, 1)
        out["pyramid.add_frac"] = (spec["pyramid"]["add_frac"], 0.1, 1.0, 0.1)
    u = spec["universe"]
    if u.get("top_cap"):
        out["universe.top_cap"] = (u["top_cap"], 50, 1000, 50)
    if u.get("cap_min_eok"):
        out["universe.cap_min_eok"] = (u["cap_min_eok"], 0, 50000, 500)
    if u.get("top_tv"):
        out["universe.top_tv"] = (u["top_tv"], 50, 1000, 50)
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
    exposure: pd.DataFrame | None = None      # 날짜 × 시장, 0~1 (시장 폭 '노출 조절' 모드)
    breadth: pd.DataFrame | None = None       # 날짜 × 시장, 시장 폭 값(%)
    setup: pd.DataFrame | None = None         # 유니버스·관문은 통과, 트리거(진입 사건)만 남은 상태 (감시 목록용)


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
    if k == "rel_strength":
        r = fs.mom_skip(int(p["n"]), int(p["skip"])).where(base).rank(axis=1, ascending=False)
        return r.shift(1) <= p["top"]                       # 필터는 t−1 확정
    if k == "ema_trend":
        return C > fs.ema(int(p["n"]))
    if k == "abs_trend":
        return abs_trend(fs, int(p["fast"]), int(p["slow"]))
    if k == "rs_excess":
        return fs.excess_ret(int(p["n"])) > p["min_ex"]
    if k == "rs_line_high":
        rs = fs.rs_line()
        return rs >= (1 - p["tol"]) * rs.rolling(int(p["n"]), min_periods=int(p["n"])).max()
    if k == "smooth_trend":
        return fs.info_discreteness(int(p["n"])) <= p["max_id"]
    if k == "macd":
        m, sg = fs.macd(int(p["fast"]), int(p["slow"]), int(p["sig"]))
        g = pd.DataFrame(True, index=C.index, columns=C.columns)
        if p.get("above_signal", True):
            g &= m > sg
        if p.get("above_zero", True):
            g &= m > 0
        return g
    if k == "trend_r2":
        sl, r2 = fs.reg_trend(int(p["n"]))
        return (sl > p["min_slope"]) & (r2 >= p["min_r2"])
    if k == "no_bottom_alert":
        return ~fs.bottom_alert_recent(int(p["n"]))
    if k == "no_lottery":
        return fs.R.rolling(int(p["n"]), min_periods=1).max() <= p["max_r"]
    if k == "max_runup":
        return fs.mom(int(p["n"])) <= p["max_ret"]
    if k == "day_return_band":
        R = fs.R
        lo_ok = (R >= p["lo"]) if p.get("lo_incl") else (R > p["lo"])
        hi_ok = (R <= p["hi"]) if p.get("hi_incl", True) else (R < p["hi"])
        return lo_ok & hi_ok
    raise KeyError(k)


def state_exit_parts(fs: FeatureStore, spec):
    """켜진 상태형 청산 규칙을 (이름, 조건 DataFrame) 목록으로. 실전 신호표에서 매도 사유 설명에 쓴다."""
    C, ex, out = fs.C, spec["exits"], []
    if ex["ma_break"]["on"]:
        out.append((f"MA{int(ex['ma_break']['n'])} 이탈", C < fs.ma(int(ex["ma_break"]["n"]))))
    if ex["ma_revert"]["on"]:
        out.append((f"MA{int(ex['ma_revert']['n'])} 회귀 도달", C > fs.ma(int(ex["ma_revert"]["n"]))))
    if ex["rsi_above"]["on"]:
        out.append((f"RSI{int(ex['rsi_above']['n'])} > {ex['rsi_above']['th']}", fs.rsi(int(ex["rsi_above"]["n"])) > ex["rsi_above"]["th"]))
    if ex["ma_atr_band"]["on"]:
        out.append(("MA−k·ATR 이탈", C < fs.ma(int(ex["ma_atr_band"]["n"])) - ex["ma_atr_band"]["k"] * fs.atr(20)))
    if ex["m1_score_below"]["on"]:
        out.append(("모델1 점수 하락", m1_score(fs) < ex["m1_score_below"]["th"]))
    if ex.get("rs_break", {}).get("on"):
        n = int(ex["rs_break"]["n"]); rs = fs.rs_line()
        out.append((f"상대강도선 MA{n} 이탈", rs < rs.rolling(n, min_periods=n).mean()))
    if ex.get("macd_break", {}).get("on"):
        q = ex["macd_break"]; m, sg = fs.macd(int(q["fast"]), int(q["slow"]), int(q["sig"]))
        out.append(("MACD < 0" if q.get("below_zero") else "MACD 신호선 하향", (m < 0) if q.get("below_zero") else (m < sg)))
    if ex.get("r2_break", {}).get("on"):
        q = ex["r2_break"]; sl, r2 = fs.reg_trend(int(q["n"]))
        out.append((f"{int(q['n'])}일 우상향 붕괴", (sl <= 0) | (r2 < q["min_r2"])))
    if ex.get("trend_break", {}).get("on"):
        t = ex["trend_break"]
        out.append((f"추세 이탈(MA{int(t['fast'])}/{int(t['slow'])})", ~abs_trend(fs, int(t["fast"]), int(t["slow"]))))
    return out


def abs_trend(fs: FeatureStore, fast=20, slow=40):
    mf, ms = fs.ma(fast), fs.ma(slow)
    return (mf > ms) & (mf > mf.shift(1)) & (ms > ms.shift(1))


def _trigger(fs: FeatureStore, t):
    C, typ = fs.C, t["type"]
    if typ in ("breakout", "breakout_confirm"):
        n = int(t["n"])
        tvr = (fs.TV / fs.tvma(20).shift(1)) if t.get("tv_prev") else fs.tv_ratio(20)
        surge = (tvr > t["tv_lo"]) & (tvr < t["tv_hi"])
        if t.get("tv_lo", 0) <= 0:
            surge = pd.DataFrame(True, index=C.index, columns=C.columns)
        if typ == "breakout":
            lvl = fs.hh_high_prev(n) if t.get("use_high") else fs.hh_prev(n)
            return (C > lvl) & surge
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
    if typ == "macd_cross":
        m, sg = fs.macd(int(t["fast"]), int(t["slow"]), int(t["sig"]))
        up = (m > sg) & (m.shift(1) <= sg.shift(1))
        if t.get("above_zero"):
            up &= m > 0
        k = int(t.get("within", 1))
        if k > 1:
            up = up.astype("float32").rolling(k, min_periods=1).max() > 0
        return up & (m > sg)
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
    if k == "mom_skip":
        return fs.mom_skip(int(n), 21)
    if k == "rs_excess":
        return fs.excess_ret(int(n))
    if k == "fip":
        return -fs.info_discreteness(int(n))
    if k == "reg_slope_r2":
        sl, r2 = fs.reg_trend(int(n))
        return sl * r2
    if k == "reg_r2":
        sl, r2 = fs.reg_trend(int(n))
        return r2.where(sl > 0, 0.0)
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


def _hysteresis(b: pd.Series, off_th: pd.Series, on_th: pd.Series) -> pd.Series:
    """b ≤ off_th 이면 꺼짐, 꺼진 뒤에는 b ≥ on_th 가 돼야 다시 켜짐. 임계값이 아직 없으면 켜짐."""
    state, out = True, []
    for v, lo, hi in zip(b.values, off_th.values, on_th.values):
        if np.isnan(v) or np.isnan(lo):
            out.append(state if not np.isnan(v) else True)
            continue
        if state and v <= lo:
            state = False
        elif not state and v >= hi:
            state = True
        out.append(state)
    return pd.Series(out, index=b.index)


def breadth_signals(fs: FeatureStore, spec, base):
    """시장 폭 → (신규 매수 허용 mask[날짜×종목], 노출 배수[날짜×시장], 폭 값[날짜×시장]).
    분위수는 그날까지의 값만 쓰는 확장 윈도우(min_obs 이후)로 계산해 미래 정보를 쓰지 않는다."""
    b = {**DEFAULT_BREADTH, **spec.get("breadth", {})}
    C = fs.C
    mask = base if b["universe"] == "liquid" else (fs.tradable & fs.is_common)
    mkey = ("liquid:" + json.dumps(spec["universe"], sort_keys=True, ensure_ascii=False, default=str)) if b["universe"] == "liquid" else "all"
    br = fs.breadth(b["kind"], mask, mkey, int(b["fast"]), int(b["slow"]), int(b["ma_n"]), int(b["hl_n"]), int(b["smooth"]))
    allow = pd.DataFrame(True, index=C.index, columns=C.columns)
    expo = pd.DataFrame(1.0, index=C.index, columns=br.columns)
    for m in br.columns:
        src = m if b.get("source", "own") == "own" or b["source"] not in br.columns else b["source"]
        s = br[src]
        mo = int(b["min_obs"])
        if b["mode"] == "gate":
            if b["rule"] == "quantile":
                ex = s.expanding(min_periods=mo)
                lo, hi = ex.quantile(float(b["off_below"])), ex.quantile(max(float(b["on_above"]), float(b["off_below"])))
            else:
                lo = pd.Series(float(b["off_below"]), index=s.index)
                hi = pd.Series(max(float(b["on_above"]), float(b["off_below"])), index=s.index)
            ok = _hysteresis(s, lo, hi)
            cols = fs.market.index[fs.market == m]
            allow[cols] = np.repeat(ok.values[:, None], len(cols), axis=1)
        else:
            pr = s.expanding(min_periods=mo).rank(pct=True)
            lo, hi = float(b["scale_lo"]), max(float(b["scale_hi"]), float(b["scale_lo"]) + 1e-6)
            e = ((pr - lo) / (hi - lo)).clip(0, 1)
            e = e.clip(lower=float(b.get("scale_floor", 0.0))).fillna(1.0)
            expo[m] = e
    return allow, expo, br


def build_signals(fs: FeatureStore, spec) -> Signals:
    C = fs.C
    u = spec["universe"]
    base = (fs.tvma(20) >= u["tv_min_eok"]) & fs.tradable
    if u.get("common_only", True):
        base &= fs.is_common
    if u.get("markets"):                                      # 시장 선택을 먼저 (순위는 선택한 시장 안에서)
        mkt_pit = getattr(fs.ds, "MKT", None)
        if mkt_pit is not None:                             # 시점별 소속 시장 (시장 이전 종목은 그날 시장 기준)
            codes = [c for m, c in (("KOSPI", 1), ("KOSDAQ", 2)) if m in u["markets"]]
            base &= mkt_pit.reindex_like(C).isin(codes)
        else:
            allowed = fs.market.isin(u["markets"])
            base &= pd.DataFrame(np.repeat(allowed.values[None, :], len(C), 0), index=C.index, columns=C.columns)
    pre = base
    cap = getattr(fs.ds, "CAP", None)
    if u.get("top_cap") and cap is not None:          # 전일(t−1) 시가총액 상위 N
        rk = cap.where(pre).rank(axis=1, ascending=False)
        base = base & (rk.shift(1) <= u["top_cap"]).fillna(False)
    if u.get("cap_min_eok") and cap is not None:              # 전일(t−1) 시가총액 하한 (억원)
        base = base & (cap.shift(1) >= float(u["cap_min_eok"])).fillna(False)
    if u.get("top_tv"):                                       # 전일(t−1) 20일 평균 거래대금 상위 N (시총 순위와 독립 → 교집합)
        rk = fs.tvma(20).where(pre).rank(axis=1, ascending=False)
        base = base & (rk.shift(1) <= u["top_tv"]).fillna(False)
    if u.get("exclude"):
        ex_cols = [c for c in u["exclude"] if c in C.columns]
        if ex_cols:
            base.loc[:, ex_cols] = False
    if u.get("exclude_admin", True) and fs.ds.admin is not None:
        base &= ~fs.ds.admin.fillna(False).astype(bool)
    gate_all = pd.DataFrame(True, index=C.index, columns=C.columns)
    for k, b in spec["gates"].get("ALL", {}).items():
        if b.get("on"):
            gate_all &= _gate(fs, k, b, base).fillna(False)
    entry = pd.DataFrame(False, index=C.index, columns=C.columns)
    setup = pd.DataFrame(False, index=C.index, columns=C.columns)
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
        setup[mcols] = g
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
    for _, part in state_exit_parts(fs, spec):
        st |= part
    regime = regime_mask(fs, spec)
    if spec["regime"].get("on") and spec["regime"].get("exit_all"):
        st |= ~regime                                      # 국면 이탈 시 보유 종목도 다음 날 전량 매도
    expo = brv = None
    if spec.get("breadth", {}).get("on"):
        allow, expo, brv = breadth_signals(fs, spec, base)
        regime = regime & allow
        if spec["breadth"].get("exit_all") and spec["breadth"]["mode"] == "gate":
            st |= ~allow                                   # 폭 악화 시 보유 종목도 다음 날 전량 매도
        if spec["breadth"]["mode"] != "scale":
            expo = None
    return Signals(entry=entry.fillna(False).astype(bool), rank=rank, state_exit=st.fillna(False),
                   regime=regime, base=base, exposure=expo, breadth=brv, setup=(setup & base).fillna(False))
