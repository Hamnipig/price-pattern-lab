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
    """모델1 원문 '8. 최종 권장 모델' 재현 (2026-12-24 불러올 전략 목록에서 제거, 함수만 참고용으로 유지).
    코스피+코스닥 CAGR −4.2%·MDD −60.8% (코스피만 +3.2%, 코스닥만 −8.3%). 개선판은 v3 추세추종."""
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


def preset_mr_rs():
    """역추세 개선 (RS 강세 종목 과매도) — 2026-12-24 진단 결과 반영.
    역추세 예시는 연 670회 매매로 비용이 수익을 다 먹고(거래당 +0.33% → −0.11%), −10% 손절이 갭으로 −12.7%에 체결돼
    평균회귀 이익을 상쇄했다. 바꾼 점: ① 고정 손절 제거 ② 과매도 기준 RSI(2) < 5 ③ 시가총액 상위 200
    ④ 최근 60일 시장 대비 초과수익 ≥ 0 (시장보다 강한 종목의 일시적 눌림만).
    2017~2026: CAGR 6.2%·Sharpe 0.67·MDD −11.2% (2017~21 8.8%, 2022~26 3.6%), 평균 노출 18%."""
    s = preset_mean_reversion()
    s["name"] = "역추세 개선 (RS 강세 종목 과매도)"
    for m in ("KOSPI", "KOSDAQ"):
        s["trigger"][m]["th"] = 5.0
    s["exits"]["fixed_stop_pct"]["on"] = False
    s["universe"]["top_cap"] = 200
    s["gates"]["ALL"]["rs_excess"].update(on=True, n=60, min_ex=0.0)
    return s


# ---------------------------------------------------------------- 강의 6·7강 GPT v2 잠정 확정 사양 (표 22)
QPI = {
    "Quality": dict(nav=0.2476, lo=-1.0, lo_incl=False, hi=0.05, hi_incl=True, tv=2.0, top=40),
    "Power": dict(nav=0.1957, lo=0.05, lo_incl=False, hi=0.10, hi_incl=False, tv=2.0, top=40),
    "Impulse": dict(nav=0.1751, lo=0.10, lo_incl=True, hi=10.0, hi_incl=True, tv=0.0, top=60),
}


def preset_qpi(kind="Quality"):
    """유니버스 전일 시총300 ∩ 거래대금300(20일 평균) / Skip-1M 12M 모멘텀 상위 40(I 60, t−1) /
    절대추세 3조건(MA20>MA40, 두 선 상승) + 직전 60일 고가 돌파 / 신호일 상승률 구간 + 거래대금 > 전일까지 20일 평균의 2배(I 없음) /
    청산: 당일 ATR10×3 추적손절(하향 금지) OR 추세 이탈 / 익일 HLC3 체결, 매수 10bp·매도 30bp, 차입 연 4% /
    진입 비중 NAV 대비 고정(Q 24.76%·P 19.57%·I 17.51%), 신규 매수 한도 200%."""
    q = QPI[kind]
    s = default_spec(f"Jarvis v2 · {kind}")
    s["universe"].update(tv_min_eok=0.0, top_cap=300, top_tv=300, common_only=True, exclude_admin=True,
                         markets=["KOSPI"])          # 강의 연구 표본 = 코스피(상폐 포함). KOSDAQ 포함 시 성과가 크게 낮아짐
    s["regime"]["on"] = False
    s["gates"]["ALL"]["rel_strength"].update(on=True, n=252, skip=21, top=q["top"])
    s["gates"]["ALL"]["abs_trend"].update(on=True, fast=20, slow=40)
    s["gates"]["ALL"]["day_return_band"].update(on=True, lo=q["lo"], lo_incl=q["lo_incl"], hi=q["hi"], hi_incl=q["hi_incl"])
    trig = {"type": "breakout", "n": 60, "tv_lo": q["tv"], "tv_hi": 1e9, "use_high": True, "tv_prev": True}
    s["trigger"] = {m: dict(trig) for m in s["trigger"]}
    s["rank"]["weights"] = {"mom_skip": 1.0}
    s["exits"]["trailing_atr"].update(on=True, k=3.0, atr_n=10, ratchet=True)
    s["exits"]["trend_break"].update(on=True, fast=20, slow=40)
    s["sizing"].update(method="nav_pct", nav_pct=q["nav"], scale=1.0)
    s["portfolio"].update(max_pos=40, max_gross=2.0, kosdaq_cap=2.0, sector_max=0)
    s["execution"].update(price="HLC3", gap_max=None)
    s["costs"].update(commission=0.0, tax_KOSPI=0.002, tax_KOSDAQ=0.002, slip_KOSPI=0.001, slip_KOSDAQ=0.001, borrow_rate=0.04)
    s["period"].update(start="2017-01-02", is_end="2021-12-31")
    return s


def preset_qpi_pyramid(kind="Quality"):
    """7·8강 피라미딩: 보유 10거래일 이상 & 종가 > 직전 10일 고가면 원 진입의 50%를 1회 추가, 기본 진입 ×0.87."""
    s = preset_qpi(kind)
    s["name"] = f"Jarvis v2 · {kind} + 피라미딩"
    s["sizing"]["scale"] = 0.87
    s["pyramid"].update(on=True, min_days=10, lookback=10, use_high=True, add_frac=0.5, max_adds=1)
    return s


def preset_qpi_plus(kind="Quality"):
    """보완안(2026-12 검토): 피라미딩은 수익 중일 때만, 총 노출 한도 200% → 150%.
    같은 데이터에서 4:4:2 결합 CAGR 25.4% → 26.0%, MDD −40.3% → −34.8% (2026-03 이란 사태 급락이 최대 낙폭 구간)."""
    s = preset_qpi_pyramid(kind)
    s["name"] = f"Jarvis v2 · {kind} + 보완(수익 중 피라미딩·한도 150%)"
    s["pyramid"]["require_profit"] = True
    s["portfolio"]["max_gross"] = 1.5
    return s


def preset_qpi_ls(kind="Quality"):
    """롱숏(추세 헤지, 2026-12-10): 보완안 + 코스피 200이 60일선 아래이고 60일선이 하락 중이며 롱 노출이 50% 이상이면
    다음 날부터 코스피 200을 NAV의 20% 숏 (지수 선물·인버스 ETF, 연 1% + 편도 0.05% 비용).
    근거(KRX 데이터 2017-01~2026-12): 지수 이평선 하락만으로 숏하면 조건 중 다음 날 지수 수익이 오히려 +(반등)라 손해,
    롱을 들고 있을 때로 한정하면 다음 날 지수 수익이 연율 −23%. 60일선 규칙은 노출 기준 30·50·70%, 크기 10·20·30%의
    9개 조합 모두 표본 내·외 CAGR 개선(+0.1~+1.0%p), 이 설정: CAGR +0.5%p·MDD +0.5%p·Sharpe 0.912→0.925."""
    s = preset_qpi_plus(kind)
    s["name"] = f"Jarvis v2 · {kind} + 보완 + 지수숏(추세 헤지)"
    s["index_short"].update(on=True, mode="trend", rule="ma60_down", min_exposure=0.50, size=0.20, index="KOSPI",
                            fee_year=0.01, trade_cost=0.0005)
    return s


def preset_rs_dip():
    """하락장 상대강도 리더 · 눌림매수 (대형·단기·보수).
    국면 필터 없이, 시장을 이기고 있는 대형주가 잠깐 눌릴 때(RSI2<10) 사서 3일선 회복·10일·ATR 손절로 빨리 나온다.
    근거: 잔차·고유 모멘텀은 강세/약세장 영향이 작다(Blitz·Huij·Martens 2011; Blitz·Hanauer·Vidojevic 2020),
    한국은 1개월 단기 모멘텀이 통하지 않고(신고가 돌파 추격형은 실데이터에서 −11%/년) 단기 반전이 강하다.
    실데이터(2017-01~2026-11): CAGR 4.6%, MDD −20%, 평균 노출 23%, KOSPI 200일선 아래 구간 연율 +1.3%(KOSPI −24.5%)."""
    s = default_spec()
    s["name"] = "하락장 RS 리더 · 눌림매수 (대형·단기)"
    s["period"].update(start="2017-01-02", end=None)
    s["universe"].update(markets=["KOSPI", "KOSDAQ"], tv_min_eok=20.0, common_only=True, exclude_admin=True, top_cap=300)
    s["regime"]["on"] = False
    s["breadth"]["on"] = False
    G = s["gates"]["ALL"]
    G["rs_excess"].update(on=True, n=60, min_ex=0.20)
    G["rs_line_high"].update(on=True, n=60, tol=0.15)
    G["abs_trend"].update(on=True, fast=20, slow=60)
    G["uptrend_only_long"].update(on=True, n=60)
    G["min_price"].update(on=True, min_px=1000)
    for m in s["trigger"]:
        s["trigger"][m] = {**s["trigger"][m], "type": "rsi_oversold", "n": 2, "th": 10.0}
    s["rank"]["weights"] = {"rs_excess": 1.0}
    E = s["exits"]
    E["fixed_stop_atr"].update(on=True, k=2.5)
    E["ma_revert"].update(on=True, n=3)
    E["time_stop"].update(on=True, days=10)
    s["sizing"].update(method="equal", w_equal=0.10)
    s["portfolio"].update(max_pos=8, max_gross=0.8, kosdaq_cap=0.6, sector_max=3)
    s["execution"].update(price="O", gap_max=0.07)
    return s


def preset_rs_dip_small():
    """코스닥 중소형 RS 리더 · 눌림매수 — 코스닥, 전일 시총 1,000억 이상, 거래대금 20억+.
    대형판에서 두 가지만 바꿈 (중소형주는 변동·잡음이 커서 기준을 더 깊게):
      · 진입: RSI(2) < 10 → < 5  (더 깊게 눌린 날만)
      · 강세: 시장 대비 60일 초과수익 20%p → 30%p (테마성 반짝 강세 걸러냄)
    실데이터(2017-01~2026-11): CAGR 7.4%, MDD −13.6%, 평균 노출 9.5%, KOSDAQ 200일선 아래 구간 연율 +9.3%(KOSDAQ −31.0%),
    하락 구간 5곳 모두 플러스, 슬리피지 2배에서도 CAGR 4.4%. 원 로직 그대로면 CAGR 1.4%, MDD −41%."""
    s = preset_rs_dip()
    s["name"] = "코스닥 중소형 RS 리더 · 눌림매수 (시총 1천억+)"
    s["universe"].update(markets=["KOSDAQ"], top_cap=0, cap_min_eok=1000.0, tv_min_eok=20.0)
    for m in s["trigger"]:
        s["trigger"][m]["th"] = 5.0
    s["gates"]["ALL"]["rs_excess"]["min_ex"] = 0.30
    s["portfolio"]["kosdaq_cap"] = 1.0
    return s


def preset_steady_uptrend():
    """꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산) — 2026-12-30 파라미터 시험(약 260회) 결과.
    관문: 종가 > 200일선 & 50일선 > 200일선 & 종가 > 50일선 (장기 추세) · 종가 > 60일선 (청산선 위에서만 진입)
          · 최근 60일 하루 +20% 초과 급등 이력 없음 (복권형 제외) · 주가 1,000원 이상. 유니버스: 전일 시총 1,000억+ · 20일 평균 거래대금 20억+.
    트리거 없음 — 관문 통과 종목을 추세 연속성(60일 −ID, 작은 상승이 쌓인 순) 상위부터 20종목, 종목당 5%.
    청산: 종가 < 60일선 OR 소속 지수(KOSPI200/KOSDAQ150) < 90일선이면 전량 매도(국면 이탈) — 국면 회복 전에는 신규 매수 없음.
    2017~2026: CAGR 19.6%·Sharpe 0.88·MDD −26.9% (2017~21 14.8%·0.83 / 2022~26 24.6%·0.93), 평균 노출 67%, 연 200회 매매.
    시험에서 효과 없던 것: MACD 신호선 교차 진입(성과 악화), MACD>0 관문·MACD<0 청산(최종 구성에서는 차이 없음), 조정 기울기 순위(급등주 선택)."""
    s = default_spec("꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)")
    s["universe"].update(tv_min_eok=20.0, cap_min_eok=1000, common_only=True, exclude_admin=True, top_cap=0, top_tv=0)
    s["regime"].update(on=True, ma=90, source="own", exit_all=True)
    G = s["gates"]["ALL"]
    G["min_price"].update(on=True, min_px=1000)
    G["trend"].update(on=True, ma_long=200, ma_mid=50, price_above_mid=True)
    G["uptrend_only_long"].update(on=True, n=60)                # 청산선(60일선) 아래에서는 진입하지 않음
    G["no_lottery"].update(on=True, n=60, max_r=0.20)
    s["trigger"] = {m: {"type": "none"} for m in s["trigger"]}
    s["rank"]["weights"] = {"fip": 1.0}
    s["rank"]["params"]["fip"] = 60
    s["exits"]["ma_break"].update(on=True, n=60)
    s["sizing"].update(method="equal", w_equal=0.05, w_cap=0.05)
    s["portfolio"].update(max_pos=20, max_gross=1.0, kosdaq_cap=1.0, sector_max=99)
    return s


BUILTIN = {
    "v3 추세추종 (최종안)": preset_v3,
    "v3 추세추종 (KOSPI 전용)": preset_v3_kospi,
    "모델2 (원문)": preset_model2,
    "역추세 개선 (RS 강세 종목 과매도)": preset_mr_rs,
    "Jarvis v2 · Quality": lambda: preset_qpi("Quality"),
    "Jarvis v2 · Power": lambda: preset_qpi("Power"),
    "Jarvis v2 · Impulse": lambda: preset_qpi("Impulse"),
    "Jarvis v2 · Quality + 피라미딩": lambda: preset_qpi_pyramid("Quality"),
    "Jarvis v2 · Power + 피라미딩": lambda: preset_qpi_pyramid("Power"),
    "Jarvis v2 · Impulse + 피라미딩": lambda: preset_qpi_pyramid("Impulse"),
    "Jarvis v2 · Quality + 보완": lambda: preset_qpi_plus("Quality"),
    "Jarvis v2 · Power + 보완": lambda: preset_qpi_plus("Power"),
    "Jarvis v2 · Impulse + 보완": lambda: preset_qpi_plus("Impulse"),
    "Jarvis v2 · Quality + 보완 + 지수숏(추세 헤지)": lambda: preset_qpi_ls("Quality"),
    "하락장 RS 리더 · 눌림매수 (대형·단기)": preset_rs_dip,
    "코스닥 중소형 RS 리더 · 눌림매수 (시총 1천억+)": preset_rs_dip_small,
    "꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)": preset_steady_uptrend,
}


REMOTE = {"error": None}          # 마지막 저장소 오류 (화면 경고용)


def _remote():
    from . import strategy_store as ss
    return ss if ss.enabled() else None


def _remote_try(fn, *a):
    REMOTE["error"] = None
    try:
        return fn(*a)
    except Exception as e:          # 네트워크·권한 오류는 서버 임시 저장으로 계속
        REMOTE["error"] = f"{type(e).__name__}: {e}"
        return None


def list_user_strategies():
    local = {os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(STRAT_DIR, "*.json"))}
    rs = _remote()
    if rs:
        local |= set(_remote_try(rs.list_names) or [])
    return sorted(local)


def load_strategy(name, user=False):
    """user=True: 저장한 전략을 읽는다 (비공개 저장소 → 서버 임시 파일 순, 기본 프리셋과 이름이 같아도 저장본 우선)."""
    path = os.path.join(STRAT_DIR, f"{name}.json")
    if not user and name in BUILTIN:
        return BUILTIN[name]()
    rs = _remote()
    if user and rs:
        spec = _remote_try(rs.load, name)
        if spec is not None:
            return merge_defaults(spec)
    if not os.path.isfile(path) and name in BUILTIN:
        return BUILTIN[name]()
    with open(path, encoding="utf-8") as f:
        return merge_defaults(json.load(f))


def delete_strategy(name) -> bool:
    """저장한 전략을 지운다 (서버 임시 파일 + 비공개 저장소). 기본 제공 프리셋은 코드에 있어 지울 수 없음."""
    path = os.path.join(STRAT_DIR, f"{name}.json")
    done = False
    if os.path.isfile(path):
        os.remove(path)
        done = True
    rs = _remote()
    if rs:
        done = bool(_remote_try(rs.delete, name)) or done
    return done


def save_strategy(spec, name=None):
    """저장 후 실제 이름을 돌려준다. 기본 프리셋과 같은 이름이면 '(수정본)'을 붙인다.
    서버 임시 파일에 쓰고, 토큰이 있으면 비공개 저장소에도 올린다 (실패 시 REMOTE['error'])."""
    os.makedirs(STRAT_DIR, exist_ok=True)
    name = (name or spec["name"]).strip()
    if name in BUILTIN:
        name = f"{name} (수정본)"
        spec["name"] = name
    safe = "".join(ch for ch in name if ch not in '\\/:*?"<>|').strip() or "strategy"
    with open(os.path.join(STRAT_DIR, f"{safe}.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, ensure_ascii=False, indent=2)
    rs = _remote()
    if rs:
        _remote_try(rs.save, safe, spec)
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
