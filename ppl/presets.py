"""기본 제공 전략 프리셋. 사용자 전략은 strategies/*.json 으로 저장·불러오기."""
from __future__ import annotations
import copy, json, os, glob
from .strategy import default_spec

STRAT_DIR = os.environ.get("PPL_STRATEGIES", "./strategies")


def _on(spec, scope, key, **kw):
    if scope == "exits":
        spec["exits"][key].update(on=True, **kw)
    else:
        spec["gates"].setdefault(scope, {})
        base = copy.deepcopy(spec["gates"]["ALL"][key])
        base.update(on=True, **kw)
        spec["gates"][scope][key] = base


def preset_v3():
    s = default_spec("v3 추세추종 (최종안)")
    for k, kw in (("trend", dict(ma_long=200, ma_mid=50, price_above_mid=True)), ("vol_cap", dict(n=20, q=0.9)),
                  ("no_chase", dict(max_ret=0.10))):
        s["gates"]["ALL"][k].update(on=True, **kw)
    _on(s, "KOSDAQ", "near_high", n=252, min_ratio=0.85)
    s["trigger"]["KOSPI"] = {"type": "breakout", "n": 20, "tv_lo": 1.5, "tv_hi": 5.0}
    s["trigger"]["KOSDAQ"] = {"type": "breakout_confirm", "n": 20, "tv_lo": 1.5, "tv_hi": 5.0}
    _on(s, "exits", "ma_break", n=50)
    _on(s, "exits", "trailing_atr", k=2.5, atr_n=20)
    return s


def preset_v3_kospi():
    """KOSDAQ 실데이터(상폐 포함) 검증에서 KOSDAQ 규칙이 성과를 낮춘 결과를 반영한 KOSPI 전용판."""
    s = preset_v3()
    s["name"] = "v3 추세추종 (KOSPI 전용)"
    s["universe"]["markets"] = ["KOSPI"]
    return s


def preset_model2():
    s = default_spec("모델2 (원문)")
    s["gates"]["ALL"]["trend"].update(on=True, price_above_mid=False)
    s["gates"]["ALL"]["vol_cap"].update(on=True)
    s["gates"]["ALL"]["no_chase"].update(on=True)
    _on(s, "KOSPI", "ma_align", fast=20, mid=60, slow=120)
    _on(s, "KOSPI", "momentum", n=60, min_ret=0.05)
    _on(s, "KOSDAQ", "near_high", n=252, min_ratio=0.85)
    s["trigger"]["KOSPI"] = {"type": "volume_surge", "tv_lo": 1.5, "tv_hi": 5.0, "require_up": False}
    s["trigger"]["KOSDAQ"] = {"type": "breakout_confirm", "n": 20, "tv_lo": 1.5, "tv_hi": 5.0}
    s["regime"]["source"] = "KOSPI"
    s["rank"]["weights"] = {"liquidity": 1.0}
    _on(s, "exits", "ma_break", n=50)
    _on(s, "exits", "trailing_atr", k=2.5, atr_n=20)
    s["sizing"].update(method="atr_inverse", atr_target=0.005, w_cap=0.02)
    s["portfolio"].update(max_pos=50, kosdaq_cap=1.0)
    s["execution"]["gap_max"] = None
    return s


def preset_model1():
    s = default_spec("모델1 (원문 최종 권장안)")
    s["regime"]["on"] = False
    s["gates"]["ALL"]["trend"].update(on=True, price_above_mid=False)
    s["gates"]["ALL"]["vol_cap"].update(on=True)
    _on(s, "KOSPI", "momentum", n=60, min_ret=0.05)
    _on(s, "KOSDAQ", "near_high", n=252, min_ratio=0.85)
    for m in ("KOSPI", "KOSDAQ"):
        s["trigger"][m] = {"type": "breakout", "n": 20, "tv_lo": 1.5, "tv_hi": 1e9}
    s["rank"]["weights"] = {"m1_score": 1.0}
    _on(s, "exits", "ma_break", n=50)
    _on(s, "exits", "fixed_stop_atr", k=2.0)
    _on(s, "exits", "m1_score_below", th=5)
    s["sizing"].update(method="equal", w_equal=0.02)
    s["portfolio"].update(max_pos=50, kosdaq_cap=1.0, sector_max=None)
    s["execution"]["gap_max"] = None
    return s


def preset_mean_reversion():
    """역추세 예시: 장기 상승 추세 안의 단기 과매도 매수 → 단기 평균 회귀 시 청산."""
    s = default_spec("역추세 예시 (추세 내 단기 과매도)")
    s["gates"]["ALL"]["uptrend_only_long"].update(on=True, n=200)
    s["gates"]["ALL"]["min_price"].update(on=True, min_px=1000)
    for m in ("KOSPI", "KOSDAQ"):
        s["trigger"][m] = {"type": "rsi_oversold", "n": 2, "th": 10.0}
    s["rank"]["weights"] = {"oversold": 1.0}
    _on(s, "exits", "ma_revert", n=5)
    _on(s, "exits", "time_stop", days=10)
    _on(s, "exits", "fixed_stop_pct", pct=0.10)
    s["sizing"].update(method="equal", w_equal=0.05)
    s["portfolio"].update(max_pos=20)
    s["execution"]["gap_max"] = None
    return s


BUILTIN = {
    "v3 추세추종 (최종안)": preset_v3,
    "v3 추세추종 (KOSPI 전용)": preset_v3_kospi,
    "모델2 (원문)": preset_model2,
    "모델1 (원문 최종 권장안)": preset_model1,
    "역추세 예시 (추세 내 단기 과매도)": preset_mean_reversion,
}


def list_user_strategies():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(STRAT_DIR, "*.json")))


def load_strategy(name):
    if name in BUILTIN:
        return BUILTIN[name]()
    with open(os.path.join(STRAT_DIR, f"{name}.json"), encoding="utf-8") as f:
        return merge_defaults(json.load(f))


def save_strategy(spec, name=None):
    os.makedirs(STRAT_DIR, exist_ok=True)
    name = name or spec["name"]
    safe = "".join(ch for ch in name if ch not in '\\/:*?"<>|').strip() or "strategy"
    with open(os.path.join(STRAT_DIR, f"{safe}.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    return safe


def merge_defaults(spec):
    """오래된 JSON에 새 블록 기본값을 채워 넣는다."""
    base = default_spec(spec.get("name", "전략"))

    def rec(b, s):
        for k, v in s.items():
            if isinstance(v, dict) and isinstance(b.get(k), dict):
                rec(b[k], v)
            else:
                b[k] = v
    rec(base, spec)
    if "weights" in spec.get("rank", {}):
        base["rank"]["weights"] = dict(spec["rank"]["weights"])     # 가중치는 덮어쓰기 (병합 아님)
    return base
