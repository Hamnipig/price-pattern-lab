"""핵심 조건: 추세추종·역추세 전략의 CAGR·MDD에 영향이 큰 조건과 근거, 그리고 현재 전략에서 조건 하나씩 바꿔 보는 민감도 점검.

정성적 판단을 곁들이는 운용을 전제로, 세밀한 숫자보다 '어떤 스위치가 성과·낙폭을 크게 바꾸는가'를 보여 주는 용도다.
근거는 (1) 학술 연구, (2) 강의 자료(4강 시장 폭, 6·7강 GPT v2, 7·8강), (3) 이 대시보드의 실데이터 점검(코스피·코스닥 상폐 포함, 2016-12~2026-11).
"""
from __future__ import annotations
import copy
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- 지식 베이스
# level: 3 = 가장 중요, 2 = 중요. effect: 주로 무엇을 바꾸나. path: 편집기에서의 위치(하이라이트 연결용)
KEY = {
    "trend": [
        dict(id="regime", path="regime", level=3, area="① 국면 필터", effect="MDD",
             what="지수가 200일선 아래면 신규 매수 중단",
             why="추세추종 손실은 약세장과 약세장 직후 급반등에서 몰려 나온다. 시장 추세로 매수를 끄면 낙폭이 크게 준다.",
             src="Faber(2007) 10개월 이동평균 타이밍 · Daniel & Moskowitz(2016) 모멘텀 붕괴는 약세장 뒤 '패닉 국면'에 집중"),
        dict(id="trend", path="gates.trend", level=3, area="② 종목 장기 추세 (200일선 위·50>200)", effect="MDD·CAGR",
             what="종목 자체가 장기 상승 추세일 때만 후보",
             why="시장 국면과 별개로, 하락 추세 종목의 돌파는 실패가 잦다. 실데이터에서 국면 필터 다음으로 영향이 컸다.",
             src="이 대시보드: v3 KOSPI에서 끄면 CAGR −4.0%p, MDD −12.7%p"),
        dict(id="rel_strength", path="gates.rel_strength", level=3, area="② 상대강도(12-1 모멘텀) 상위 N", effect="CAGR·MDD",
             what="최근 1개월을 뺀 12개월 수익률 순위 상위 종목만",
             why="이미 강한 종목에서만 돌파를 사면 성공률이 높아진다. Jarvis v2 전략의 뼈대이며, 끄면 후보가 폭증해 성과와 낙폭이 모두 크게 나빠졌다.",
             src="강의 6·7강 Skip-1M 12M Top40/60 · 이 대시보드: Quality에서 끄면 CAGR −32.6%p, MDD −40.4%p"),
        dict(id="abs_trend", path="gates.abs_trend", level=2, area="② 절대추세 3조건", effect="MDD",
             what="MA20>MA40, 두 선 모두 상승",
             why="단기 추세가 살아 있는 종목만 남긴다. 청산의 '추세 이탈'과 짝을 이룬다.",
             src="강의 6·7강 GPT v2 · 강의 4강 추세 폭 정의"),
        dict(id="day_return_band", path="gates.day_return_band", level=2, area="② 신호일 상승률 구간", effect="MDD·CAGR",
             what="돌파일 상승률로 Quality(≤5%)·Power(5~10%)·Impulse(≥10%) 분리",
             why="같은 돌파라도 당일 급등 폭에 따라 이후 성과·낙폭이 크게 달랐다.",
             src="강의 6·7강 Q·P·I · 이 대시보드: Quality에서 끄면 CAGR −23.7%p, MDD −34.7%p"),
        dict(id="breadth", path="breadth", level=2, area="①-2 시장 폭", effect="MDD",
             what="추세 폭이 과거 하위 20%면 신규 매수 중단",
             why="지수가 버텨도 다수 종목이 무너지는 국면을 걸러 준다. 강의 4강에서 가장 쓸모 있던 활용법이 '하위 구간 회피'.",
             src="강의 4강·시장 폭 리서치 · 이 대시보드: v3 KOSPI Sharpe 0.78→0.86"),
        dict(id="exits", path="exits.trailing_atr", level=3, area="⑤ 청산 (추적 손절·추세 이탈)", effect="MDD·CAGR",
             what="최고 종가 − k·ATR 추적 손절 또는 이동평균·추세 이탈 청산",
             why="추세추종 수익은 소수의 큰 이익에서 나오고, 손실을 작게 자르는 장치가 낙폭을 정한다. k가 너무 작으면 휩쏘로 수익도 깎인다.",
             src="Han·Zhou·Zhu(2016) 모멘텀에 손절 규칙 → 최악의 월 −49.8%에서 −11.4% · 강의 6·7강 ATR10×3 하향 금지"),
        dict(id="sizing", path="sizing", level=3, area="⑥ 비중·총 노출", effect="CAGR·MDD 동시",
             what="1건 비중, 최대 종목 수, 총 노출 상한(차입)",
             why="같은 신호라도 노출이 크면 CAGR과 MDD가 함께 커진다. 전략끼리 비교할 때는 노출을 맞춰야 한다. "
                 "실데이터(4:4:2)에서 최대 낙폭은 시장 폭이 최고일 때 터진 급락(2026-03 이란 사태)이라 시장 폭으로는 못 막았고, "
                 "총 노출 한도를 200%→150%로 낮추자 MDD −40%→−35%, CAGR은 유지됐다.",
             src="강의 6·7강 '노출을 맞춘 공정 비교' · Barroso & Santa-Clara(2015) 변동성에 맞춘 노출 조절이 붕괴를 거의 없앰"),
        dict(id="universe", path="universe", level=3, area="① 유니버스·대상 시장", effect="CAGR",
             what="대상 시장(KOSPI/KOSDAQ), 시총·거래대금 상위, 관리종목 제외",
             why="한국 데이터에서 같은 규칙도 시장 선택에 따라 성과가 크게 갈렸다. 유동성 하한은 비용·체결 위험도 줄인다.",
             src="이 대시보드: 강의 Q·P·I를 KOSPI+KOSDAQ로 넓히면 CAGR 30%→13% 수준 · v3도 KOSPI 전용이 우위"),
        dict(id="trigger", path="trigger", level=2, area="③ 돌파 + 거래대금", effect="CAGR",
             what="N일 신고가 돌파 + 거래대금 급증",
             why="신고가 근처 종목은 이후 수익이 강하고, 거래대금 동반 돌파가 가짜 돌파를 줄인다.",
             src="George & Hwang(2004) 52주 고가 근접도가 모멘텀 수익 대부분을 설명 · 강의 6·7강 거래대금 2배"),
        dict(id="no_chase", path="gates.no_chase", level=2, area="② 급등 추격 금지·상승률 구간", effect="MDD·CAGR",
             what="신호일 급등(예: +10% 이상) 종목 제외 또는 상승률 구간별 분리",
             why="강의에서 신호일 상승률에 따라 Quality·Power·Impulse의 성과·낙폭이 크게 달랐다(Impulse가 가장 나쁨).",
             src="강의 6·7강 Q·P·I (CAGR 33%·29%·21%, MDD −45%·−47%·−53%)"),
        dict(id="costs", path="costs", level=2, area="⑦ 비용·체결가", effect="CAGR",
             what="수수료·세금·슬리피지, 시가/HLC3 체결",
             why="회전율이 높을수록 비용이 CAGR을 직접 깎는다. 체결가 가정도 성과를 바꾼다.",
             src="강의 6·7강 F14 비용 상향 31.2%→27.4% · 강의 4강 시가 체결이 평균가보다 유리"),
    ],
    "mean_reversion": [
        dict(id="trend_filter", path="gates.uptrend_only_long", level=3, area="② 장기 추세 위에서만", effect="MDD",
             what="200일선 위 종목의 단기 눌림만 매수",
             why="하락 추세 종목의 과매도는 '떨어지는 칼'이 되기 쉽다. 장기 추세 필터가 역추세의 큰 손실을 막는 핵심 장치다.",
             src="실무 단기 반전 전략(Connors 등)의 공통 규칙 · 이 대시보드 민감도 점검"),
        dict(id="costs", path="costs", level=3, area="⑦ 비용·유동성", effect="CAGR",
             what="거래비용, 소형·저유동성 종목 제외",
             why="단기 반전 수익의 상당 부분은 거래비용에 사라지며, 비용의 대부분은 소형주 매매에서 나온다.",
             src="de Groot·Huij·Zhou(2012): 대형주로 제한하면 비용이 크게 줄어 주 30~50bp 순수익"),
        dict(id="entry_depth", path="trigger", level=2, area="③ 과매도 깊이", effect="CAGR",
             what="RSI 기준값·볼린저 이탈 폭",
             why="더 깊은 과매도일수록 반등 확률이 높지만 신호 수가 줄어든다. 빈도와 승률의 균형점이다.",
             src="Jegadeesh(1990)·Lehmann(1990) 단기 반전 · 이 대시보드 민감도 점검"),
        dict(id="exit_fast", path="exits.ma_revert", level=3, area="⑤ 빠른 청산 (평균 회귀·기간 상한)", effect="CAGR·MDD",
             what="짧은 이동평균 회귀 시 청산, 보유 기간 상한",
             why="역추세의 기대수익은 며칠 안에 소진된다. 오래 들고 있으면 반등 이익이 다시 추세 하락에 묻힌다.",
             src="단기 반전 효과는 주·월 단위에서 관측(Jegadeesh 1990, Lehmann 1990)"),
        dict(id="stop", path="exits.fixed_stop_pct", level=2, area="⑤ 손절", effect="MDD",
             what="고정 손절(%)",
             why="역추세는 손절이 승률을 깎아 수익을 줄이기 쉽지만, 붕괴 종목에서의 큰 손실을 막는다. 넓게 두는 것이 일반적이다.",
             src="이 대시보드 민감도 점검"),
        dict(id="regime", path="regime", level=2, area="① 국면 필터", effect="MDD",
             what="지수 200일선 위에서만 신규 매수",
             why="약세장의 과매도는 더 깊은 과매도로 이어지기 쉽다.",
             src="Daniel & Moskowitz(2016) 약세장·고변동 국면의 이례적 수익 구조 · 이 대시보드 민감도 점검"),
    ],
}

SOURCES = [
    ("Faber (2007) A Quantitative Approach to Tactical Asset Allocation", "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=962461"),
    ("Daniel & Moskowitz (2016) Momentum Crashes, JFE 122(2)", "https://www.nber.org/papers/w20439"),
    ("Barroso & Santa-Clara (2015) Momentum Has Its Moments, JFE 116(1)", "https://econpapers.repec.org/RePEc:eee:jfinec:v:116:y:2015:i:1:p:111-120"),
    ("Han, Zhou & Zhu (2016) Taming Momentum Crashes: A Simple Stop-Loss Strategy", "https://alphaarchitect.com/2016/08/taming-the-momentum-roller-coaster-fact-or-fiction/"),
    ("George & Hwang (2004) The 52-Week High and Momentum Investing, JF 59(5)", "https://academicnewsletter.sufe.edu.cn/info/361244"),
    ("de Groot, Huij & Zhou (2012) Another Look at Trading Costs and Short-Term Reversal Profits, JBF 36(2)", "https://repub.eur.nl/pub/25718"),
]


def strategy_kind(spec) -> str:
    """트리거가 역추세(RSI·볼린저·신저가) 위주면 mean_reversion, 아니면 trend."""
    mr = {"rsi_oversold", "zscore_low", "n_day_low"}
    types = [t.get("type") for t in spec.get("trigger", {}).values()]
    return "mean_reversion" if types and sum(t in mr for t in types) >= len(types) / 2 else "trend"


def key_paths(spec) -> dict:
    """편집기 하이라이트용: path → (level, 한 줄 이유)."""
    out = {}
    for k in KEY[strategy_kind(spec)]:
        out[k["path"]] = (k["level"], k["why"])
    return out


# ----------------------------------------------------------------------------- 민감도 점검 (조건 하나씩 바꾸기)
def _g(sp, key):
    return sp["gates"]["ALL"].get(key, {})


def _tests_trend(sp):
    t = []
    reg = sp["regime"]["on"]
    t.append(("regime", "국면 필터 " + ("끄기" if reg else "켜기 (200일선)"),
              lambda s: s["regime"].update(on=not reg)))
    b = sp.get("breadth", {}).get("on")
    t.append(("breadth", "시장 폭 하위 20% 매수 중단 " + ("끄기" if b else "켜기"),
              lambda s: s["breadth"].update(on=not b, kind="trend", mode="gate", rule="quantile", off_below=0.2, on_above=0.2)))
    for gk, lab in (("trend", "장기 상승 추세 관문"), ("vol_cap", "변동성 상한"), ("no_chase", "급등 추격 금지"),
                    ("abs_trend", "절대추세 3조건"), ("rel_strength", "상대강도 상위 N"), ("day_return_band", "신호일 상승률 구간")):
        if _g(sp, gk).get("on"):
            t.append((gk if gk != "no_chase" else "no_chase", f"{lab} 끄기", lambda s, gk=gk: s["gates"]["ALL"][gk].update(on=False)))
    trig = [m for m, x in sp["trigger"].items() if x.get("type") in ("breakout", "breakout_confirm")]
    if trig and any(sp["trigger"][m].get("tv_lo", 0) > 0 for m in trig):
        t.append(("trigger", "돌파의 거래대금 조건 없애기", lambda s: [s["trigger"][m].update(tv_lo=0.0) for m in trig]))
    if trig:
        n0 = int(sp["trigger"][trig[0]].get("n", 20))
        n1 = 60 if n0 < 40 else 20
        t.append(("trigger", f"돌파 기간 {n0}일 → {n1}일", lambda s: [s["trigger"][m].update(n=n1) for m in trig]))
    ex = sp["exits"]
    if ex["trailing_atr"]["on"]:
        k = ex["trailing_atr"]["k"]
        t.append(("exits", "추적 손절 끄기", lambda s: s["exits"]["trailing_atr"].update(on=False)))
        t.append(("exits", f"추적 손절 k {k} → {k + 1}", lambda s: s["exits"]["trailing_atr"].update(k=k + 1)))
        t.append(("exits", f"추적 손절 k {k} → {max(1.0, k - 1)}", lambda s: s["exits"]["trailing_atr"].update(k=max(1.0, k - 1))))
    else:
        t.append(("exits", "추적 손절 켜기 (ATR20×2.5)", lambda s: s["exits"]["trailing_atr"].update(on=True, k=2.5, atr_n=20)))
    for xk, lab in (("ma_break", "이동평균 이탈 청산"), ("trend_break", "추세 이탈 청산")):
        if ex.get(xk, {}).get("on"):
            t.append(("exits", f"{lab} 끄기", lambda s, xk=xk: s["exits"][xk].update(on=False)))
    mp = int(sp["portfolio"]["max_pos"])
    t.append(("sizing", f"최대 종목 수 {mp} → {max(5, mp // 2)}", lambda s: s["portfolio"].update(max_pos=max(5, mp // 2))))
    t.append(("sizing", "진입 비중 ×0.7", lambda s: s["sizing"].update(scale=float(s["sizing"].get("scale", 1.0)) * 0.7)))
    t += _common(sp)
    return t


def _tests_mr(sp):
    t = []
    for gk, lab in (("uptrend_only_long", "장기 추세 위 관문"), ("trend", "장기 상승 추세 관문")):
        on = _g(sp, gk).get("on")
        t.append(("trend_filter", f"{lab} " + ("끄기" if on else "켜기"),
                  lambda s, gk=gk, on=on: s["gates"]["ALL"][gk].update(on=not on)))
    reg = sp["regime"]["on"]
    t.append(("regime", "국면 필터 " + ("끄기" if reg else "켜기"), lambda s: s["regime"].update(on=not reg)))
    for m, x in sp["trigger"].items():
        if x.get("type") == "rsi_oversold":
            th = float(x.get("th", 10))
            t.append(("entry_depth", f"RSI 기준 {th:g} → {th / 2:g} (더 깊은 과매도)",
                      lambda s: [v.update(th=th / 2) for v in s["trigger"].values() if v.get("type") == "rsi_oversold"]))
            t.append(("entry_depth", f"RSI 기준 {th:g} → {th * 2:g} (얕은 과매도)",
                      lambda s: [v.update(th=th * 2) for v in s["trigger"].values() if v.get("type") == "rsi_oversold"]))
            break
    ex = sp["exits"]
    if ex["ma_revert"]["on"]:
        t.append(("exit_fast", "평균 회귀 청산 끄기 (기간 상한·손절만)", lambda s: s["exits"]["ma_revert"].update(on=False)))
    if ex["time_stop"]["on"]:
        d = int(ex["time_stop"]["days"])
        t.append(("exit_fast", f"보유 기간 상한 {d}일 → {d * 3}일", lambda s: s["exits"]["time_stop"].update(days=d * 3)))
    if ex["fixed_stop_pct"]["on"]:
        t.append(("stop", "고정 손절 끄기", lambda s: s["exits"]["fixed_stop_pct"].update(on=False)))
    else:
        t.append(("stop", "고정 손절 10% 켜기", lambda s: s["exits"]["fixed_stop_pct"].update(on=True, pct=0.10)))
    tv = float(sp["universe"]["tv_min_eok"])
    t.append(("costs", f"유동성 하한 {tv:g}억 → {tv * 4:g}억 (대형·유동주 위주)",
              lambda s: s["universe"].update(tv_min_eok=tv * 4)))
    t += _common(sp)
    return t


def _common(sp):
    t = [("costs", "거래비용 2배", lambda s: s["costs"].update(
        commission=s["costs"]["commission"] * 2, slip_KOSPI=s["costs"]["slip_KOSPI"] * 2, slip_KOSDAQ=s["costs"]["slip_KOSDAQ"] * 2))]
    t.append(("costs", "체결가 " + ("시가 → HLC3" if sp["execution"].get("price", "O") == "O" else "HLC3 → 시가"),
              lambda s: s["execution"].update(price="HLC3" if s["execution"].get("price", "O") == "O" else "O")))
    mk = sp["universe"].get("markets")
    if mk and len(mk) == 1:
        t.append(("universe", f"대상 시장 {mk[0]} → KOSPI+KOSDAQ", lambda s: s["universe"].update(markets=None)))
    else:
        t.append(("universe", "대상 시장 → KOSPI만", lambda s: s["universe"].update(markets=["KOSPI"])))
    return t


def sensitivity_tests(spec):
    return _tests_mr(spec) if strategy_kind(spec) == "mean_reversion" else _tests_trend(spec)


def run_sensitivity(fs, spec, bench=None, progress=None):
    """기준 전략과 조건 하나씩 바꾼 전략의 CAGR·MDD·Sharpe 차이. 반환: (표, 기준 지표)."""
    from .strategy import build_signals
    from .engine import backtest
    from .metrics import perf_stats

    def one(sp):
        r, t = backtest(fs, build_signals(fs, sp), sp)
        s = perf_stats(r.nav, bench, t, r.gross)
        return s
    base = one(spec)
    tests = sensitivity_tests(spec)
    kmap = {k["id"]: k for k in KEY[strategy_kind(spec)]}
    rows = []
    for j, (kid, lab, fn) in enumerate(tests):
        sp = copy.deepcopy(spec)
        fn(sp)
        s = one(sp)
        from .strategy import GATES
        area = kmap.get(kid, {}).get("area") or (f"② {GATES[kid]['label']}" if kid in GATES else kid)
        rows.append({"조건": lab, "영역": area, "CAGR": s.get("CAGR"), "MDD": s.get("MDD"),
                     "Sharpe": s.get("Sharpe"), "ΔCAGR": s.get("CAGR", np.nan) - base.get("CAGR", np.nan),
                     "ΔMDD": s.get("MDD", np.nan) - base.get("MDD", np.nan),
                     "ΔSharpe": s.get("Sharpe", np.nan) - base.get("Sharpe", np.nan), "평균 노출": s.get("평균 노출")})
        if progress:
            progress((j + 1) / len(tests), lab)
    df = pd.DataFrame(rows)
    if len(df):
        df["영향"] = df["ΔCAGR"].abs().rank(pct=True) + df["ΔMDD"].abs().rank(pct=True)
        df = df.sort_values("영향", ascending=False).drop(columns="영향").reset_index(drop=True)
    return df, base
