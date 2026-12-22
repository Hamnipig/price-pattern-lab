"""강의 6·7강 검증 도구: 노출을 맞춘 공정 비교 · 강건성 스트레스 · 독립 계좌 결합."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import copy
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from ppl.ui import init_state, require_store, set_spec, equity_chart, stats_table, pct_table
from ppl.strategy import build_signals
from ppl.engine import backtest, backtest_joint
from ppl.metrics import perf_stats
from ppl.presets import BUILTIN, list_user_strategies, load_strategy
from ppl.analysis import target_exposure, stress_tests, combine_accounts, combined_exposure, index_regime, combine_accounts_regime

st.set_page_config(page_title="강건성 · 계좌 결합 · Price Pattern Lab", page_icon="🛡️", layout="wide")
init_state()
fs = require_store()
ss = st.session_state
st.title("🛡️ 강건성 · 계좌 결합")
st.caption("강의 6·7강의 검증 순서: ① 노출을 맞춰 공정하게 비교 → ② 무엇을 빼면 성과가 무너지는지 확인 → ③ 독립 계좌로 나눠 결합")

spec = ss["spec"]
bench = fs.ds.bench
tab1, tab2, tab3, tab4 = st.tabs(["① 노출 맞추기 (공정 비교)", "② 강건성 스트레스", "③ 독립 계좌 결합", "④ 핵심 조건 민감도"])

# ------------------------------------------------------------------ ① 노출 맞추기
with tab1:
    st.markdown(f"현재 편집 중인 전략: **{spec['name']}** (전략 백테스트 페이지에서 바꿀 수 있습니다)")
    st.markdown("진입 비중이 다른 전략은 CAGR을 그대로 비교할 수 없습니다. 모든 진입 비중에 같은 배수를 곱해 "
                "**평균 노출** 또는 **P80 노출**을 목표에 맞춘 뒤 비교합니다. 신호는 한 번만 계산하고 NAV만 다시 계산합니다.")
    c = st.columns(3)
    kind = c[0].radio("맞출 지표", ["mean", "p80"], format_func=lambda x: "평균 노출" if x == "mean" else "P80 노출",
                      horizontal=True)
    tgt = c[1].number_input("목표값", 0.1, 3.0, 0.70 if kind == "mean" else 1.00, 0.05,
                            help="강의 기준: 평균 노출 70% 또는 P80 노출 100%")
    if c[2].button("▶ 배수 찾기", type="primary", width="stretch"):
        bar = st.progress(0.0, "신호 계산 중…")
        sig = build_signals(fs, spec)
        scale, r, t, hist = target_exposure(fs, spec, tgt, "mean" if kind == "mean" else "p80", sig=sig,
                                            progress=lambda p: bar.progress(p, "NAV 재계산 중…"))
        bar.empty()
        ss["fair"] = {"scale": scale, "res": r, "tr": t, "hist": hist, "name": spec["name"], "tgt": tgt, "kind": kind}
    fr = ss.get("fair")
    if fr:
        s = perf_stats(fr["res"].nav, bench, fr["tr"], fr["res"].gross)
        base_w = spec["sizing"].get("nav_pct") if spec["sizing"]["method"] == "nav_pct" else None
        st.success(f"{fr['name']}: 진입 비중 배수 **{fr['scale']:.4f}**"
                   + (f" → 1건당 진입 **{base_w * fr['scale']:.2%}** (NAV 대비)" if base_w else ""))
        st.dataframe(stats_table({"노출 맞춘 결과": s}), width="stretch")
        st.plotly_chart(equity_chart(fr["res"].nav, bench, fr["res"].gross, spec["period"].get("is_end")), width="stretch")
        with st.expander("탐색 기록"):
            st.dataframe(fr["hist"].style.format({"노출": "{:.1%}", "CAGR": "{:.1%}", "배수": "{:.4f}"}), width="stretch")
        if st.button("이 배수를 전략에 적용"):
            sp = copy.deepcopy(spec)
            sp["sizing"]["scale"] = float(fr["scale"])
            set_spec(sp)
            st.rerun()
        st.caption("노출 환산 CAGR(= CAGR ÷ 평균 노출)은 자금 효율 지표입니다. 같은 노출에서의 실제 계좌 수익률과는 다릅니다.")

# ------------------------------------------------------------------ ② 강건성
with tab2:
    st.markdown("강의 F14 '무엇을 제거해야 성과가 줄어드는가'를 현재 전략에 적용합니다: "
                "비용 상향(매수 0.3%·매도 0.5%), 가장 좋았던 해 제외(연환산), 최대 기여 1종목 제외, 상위 기여 N종목 제외.")
    c = st.columns(3)
    topn = int(c[0].number_input("상위 기여 N", 2, 20, 5, 1))
    if c[1].button("▶ 스트레스 실행", type="primary", width="stretch"):
        bar = st.progress(0.0, "기준 실행 중…")
        sig = build_signals(fs, spec)
        r0, t0 = backtest(fs, sig, spec)
        tbl = stress_tests(fs, spec, r0, t0, bench, top_n=topn, progress=lambda p: bar.progress(p, "스트레스 실행 중…"))
        bar.empty()
        ss["stress"] = {"tbl": tbl, "name": spec["name"]}
    stv = ss.get("stress")
    if stv:
        st.subheader(stv["name"])
        tb = stv["tbl"].copy()
        st.dataframe(tb.style.format({"CAGR": lambda v: "–" if pd.isna(v) else f"{v:.1%}",
                                      "MDD": lambda v: "–" if v is None or pd.isna(v) else f"{v:.1%}",
                                      "Sharpe": lambda v: "–" if v is None or pd.isna(v) else f"{v:.2f}"}), width="stretch")
        st.caption("판단 기준 예: 상위 5종목을 빼도 벤치마크를 이기는가, 한 해를 빼도 CAGR이 크게 무너지지 않는가.")

# ------------------------------------------------------------------ ③ 독립 계좌 결합
with tab3:
    st.markdown("여러 전략을 **각자 독립된 계좌**로 운용하고 정해진 주기에만 목표 비중으로 재배분합니다 "
                "(강의: Quality·Power·Impulse 4:4:2, 연 1회). 한 계좌에 모든 신호를 넣는 '통합'은 노출이 커져 분산 효과가 사라질 수 있습니다.")
    opts = list(BUILTIN) + [f"[저장] {n}" for n in list_user_strategies()] + ["(현재 편집 중인 전략)"]
    default = [o for o in ("Jarvis v2 · Quality", "Jarvis v2 · Power", "Jarvis v2 · Impulse") if o in opts]
    picks = st.multiselect("계좌로 쓸 전략 (2~5개)", opts, default=default, max_selections=5)
    if picks:
        cols = st.columns(len(picks))
        wts = {}
        dflt = {f"Jarvis v2 · {k}{sfx}": w for k, w in (("Quality", .4), ("Power", .4), ("Impulse", .2))
                for sfx in ("", " + 피라미딩", " + 보완")}
        for col, p in zip(cols, picks):
            wts[p] = col.number_input(f"비중: {p}", 0.0, 1.0, float(dflt.get(p, round(1 / len(picks), 2))), 0.05, key=f"cw.{p}")
        use_reg = st.toggle("국면에 따라 비중 바꾸기", False, key="cw_reg",
                            help="지수가 N일선 위(상승 국면)면 위 비중, 아래(하락 국면)면 아래 '하락 국면 비중'으로 재배분합니다. "
                                 "비중 합이 1보다 작으면 나머지는 현금으로 둡니다.")
        wts_dn, rg = {}, {}
        if use_reg:
            st.caption("위 비중 = **상승 국면 비중**. 아래에 하락 국면 비중을 넣으세요 (합이 1 미만이면 나머지 현금).")
            cols = st.columns(len(picks))
            for col, p in zip(cols, picks):
                wts_dn[p] = col.number_input(f"하락 국면: {p}", 0.0, 1.0, float(wts[p]), 0.05, key=f"cwd.{p}")
            rc = st.columns(5)
            _ixn = {"KOSPI": "코스피 200", "KOSDAQ": "코스닥 150", "BENCH": "벤치마크"}
            _keys = [k for k in ("KOSPI", "KOSDAQ", "BENCH") if k in fs.ds.index.columns]
            rg["index"] = rc[0].selectbox("국면 기준 지수", _keys, format_func=lambda k: _ixn.get(k, k), key="cw_ix")
            rg["ma"] = int(rc[1].number_input("이평선(일)", 20, 300, 120, 10, key="cw_ma"))
            rg["confirm"] = int(rc[2].number_input("확인 일수", 1, 20, 1, 1, key="cw_cf",
                                                   help="지수가 며칠 연속 이평선 반대편에 있어야 국면이 바뀌는지. 늘리면 잦은 전환이 줄고 반응은 늦어집니다."))
            rg["on_change"] = rc[3].radio("전환 시점", [False, True], key="cw_oc",
                                          format_func=lambda x: "국면 바뀐 다음 날 바로" if x else "재배분 주기 말에만",
                                          help="'다음 날 바로'는 반응이 빠르지만 전환이 잦아 비용이 커집니다. 실데이터에서는 월말 판정이 더 나았습니다.")
            rg["cost"] = rc[4].number_input("재배분 비용(옮긴 금액 대비 %)", 0.0, 2.0, 0.30, 0.05, key="cw_cost") / 100
        c = st.columns(4)
        reb = c[0].selectbox("재배분 주기", ["YE", "QE", "ME", None],
                             format_func=lambda x: {"YE": "연 1회", "QE": "분기", "ME": "월", None: "재배분 없음"}[x])
        nodup = st.checkbox("계좌 간 중복 종목 금지 — 다른 계좌가 보유 중인 종목은 신규 매수하지 않음", False,
                            help="계좌를 나눠도 같은 종목을 여러 계좌가 동시에 사면 합산 집중도가 커집니다. 켜면 모든 계좌를 같은 날짜로 "
                                 "나란히 돌리며, 같은 날 겹치면 목록 앞쪽 계좌가 먼저 삽니다. 실데이터 점검: 4:4:2에서 수익의 상당 부분이 "
                                 "이 '겹침'에서 나와, 켜면 같은 노출에서도 CAGR이 크게 낮아집니다.")
        norm = c[1].checkbox("각 계좌 평균 노출을 먼저 맞춤", False, disabled=nodup,
                             help="켜면 계좌마다 '노출 맞추기'를 한 뒤 결합 (시간이 더 걸림). 중복 금지와 함께 쓸 수 없음")
        tgt_c = c[2].number_input("맞출 평균 노출", 0.1, 3.0, 0.70, 0.05, disabled=not norm)
        markets = c[3].multiselect("대상 시장 덮어쓰기", fs.ds.markets, default=[],
                                   help="비워 두면 각 전략 설정 그대로. 강의 재현은 KOSPI만 선택")
        if st.button("▶ 계좌 결합 실행", type="primary"):
            navs, gross, single, results = {}, {}, {}, {}
            bar = st.progress(0.0)
            sps = {}
            for p in picks:
                if p == "(현재 편집 중인 전략)":
                    sp = copy.deepcopy(spec)
                elif p.startswith("[저장] "):
                    sp = load_strategy(p.replace("[저장] ", ""), user=True)
                else:
                    sp = BUILTIN[p]()
                if markets:
                    sp["universe"]["markets"] = markets
                sps[p] = sp
            if nodup:                                       # 같은 날짜로 나란히 돌리려면 기간을 맞춘다
                start = max(pd.Timestamp(s["period"]["start"]) for s in sps.values())
                ends = [pd.Timestamp(s["period"]["end"]) for s in sps.values() if s["period"].get("end")]
                for s in sps.values():
                    s["period"]["start"] = str(start.date())
                    s["period"]["end"] = str(min(ends).date()) if ends else None
                sigs = {}
                for j, (p, sp) in enumerate(sps.items()):
                    bar.progress(j / (len(sps) + 1), f"{p} 신호 계산 중…")
                    sigs[p] = build_signals(fs, sp)
                bar.progress(len(sps) / (len(sps) + 1), "계좌를 나란히 실행 중…")
                results = backtest_joint(fs, sigs, sps, no_dup=True)
            else:
                for j, (p, sp) in enumerate(sps.items()):
                    bar.progress(j / len(picks), f"{p} 실행 중…")
                    if norm:
                        _, r, t, _ = target_exposure(fs, sp, tgt_c, "mean")
                    else:
                        r, t = backtest(fs, build_signals(fs, sp), sp)
                    results[p] = (r, t)
            for p, (r, t) in results.items():
                navs[p], gross[p] = r.nav, r.gross
                single[p] = perf_stats(r.nav, bench, t, r.gross)
            bar.empty()
            def _gross(cm):
                return sum(gross[k].reindex(cm.index).ffill().fillna(0) * cm[f"비중:{k}"].shift(1).fillna(cm[f"비중:{k}"].iloc[0])
                           for k in navs if f"비중:{k}" in cm)
            reg_info = None
            if use_reg:
                ix = fs.ds.index[rg["index"]].dropna()
                regime = index_regime(ix, rg["ma"], rg["confirm"])
                comb = combine_accounts_regime(navs, wts, wts_dn, regime, rebalance=reb, on_change=rg["on_change"], cost=rg["cost"])
                fixed = combine_accounts(navs, wts, rebalance=reb)
                single["고정 비중(상승 국면 비중 그대로)"] = perf_stats(fixed.nav, bench, None, _gross(fixed))
                yrs = max((comb.index[-1] - comb.index[0]).days / 365.25, 1e-9)
                reg_info = dict(cfg=rg, down=1 - comb["국면"].mean(), n_sw=int(comb["전환"].sum()),
                                cost_yr=float(comb["재배분비용"].sum()) / yrs)
            else:
                comb = combine_accounts(navs, wts, rebalance=reb)
            g = _gross(comb)
            single["국면별 결합 계좌" if use_reg else "결합 계좌"] = perf_stats(comb.nav, bench, None, g)
            ce = combined_exposure({k: v for k, v in results.items() if f"비중:{k}" in comb}, comb)
            ss["combo"] = {"comb": comb, "navs": navs, "single": single, "gross": g, "ce": ce, "nodup": nodup, "reg": reg_info}
    cb = ss.get("combo")
    if cb:
        st.dataframe(stats_table(cb["single"]), width="stretch")
        rets = pd.DataFrame(cb["navs"]).pct_change().dropna()
        c = st.columns([3, 2])
        c[0].plotly_chart(equity_chart(cb["comb"].nav, bench, cb["gross"], spec["period"].get("is_end"), others=cb["navs"]),
                          width="stretch")
        corr = rets.corr()
        c[1].plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="Blues", zmin=0, zmax=1,
                                    title="일간 수익률 상관").update_layout(height=420), width="stretch")
        ri = cb.get("reg")
        if ri:
            cf = ri["cfg"]
            m = st.columns(4)
            m[0].metric("하락 국면 비율", f"{ri['down']:.0%}")
            m[1].metric("국면 전환 횟수", f"{ri['n_sw']}회")
            m[2].metric("재배분 비용 (연평균)", f"{ri['cost_yr']:.2%}")
            _nm = {"KOSPI": "코스피200", "KOSDAQ": "코스닥150"}.get(cf["index"], cf["index"])
            m[3].metric("국면 기준", f"{_nm} {cf['ma']}일선")
            wcols = [c for c in cb["comb"].columns if c.startswith("비중:")]
            wdf = cb["comb"][wcols].rename(columns=lambda c: c.replace("비중:", ""))
            st.plotly_chart(px.area(wdf, title="계좌별 비중 추이 (국면 전환 반영)").update_layout(height=320, yaxis_tickformat=".0%",
                            legend_title=None), width="stretch")
            st.caption("t일 종가로 국면을 판정하고 t+1일 종가에 재배분합니다(미래 참조 없음). 재배분은 각 계좌 안 종목을 비율대로 "
                       "사고판다고 보고, 옮긴 금액 × 재배분 비용을 뺍니다. 비교용 '고정 비중'은 상승 국면 비중으로 계속 운용한 결과입니다(재배분 비용 미반영). "
                       "실데이터 점검(2017~2026, 코스피200 120일선, 월말 판정): 상승=Q+보완(시장 국면 필터 120일선을 켠 버전) 100% / 하락=코스닥 RS 50%·하락장 RS 50%는 "
                       "CAGR 36.8%·Sharpe 1.18로 그 Q+보완 단독 34.0%·1.12보다 나았지만, '다음 날 바로' 전환은 전환 81회·비용이 커져 더 나빴습니다. "
                       "4거래일 급락(2026-02-26~03-04) 같은 위험은 국면 전환으로 막지 못합니다.")
        st.caption("결합 노출 = 각 계좌 노출 × 그 계좌의 전일 비중 합. 고정 비중 결합의 재배분 거래비용은 반영하지 않았습니다 (연 1회 기준 영향 작음).")
        ce = cb.get("ce")
        if ce is not None:
            st.markdown("**결합 기준 종목 집중도** — 계좌를 나눠도 같은 종목을 여러 계좌가 들면 합산 비중이 커집니다. "
                        "공모펀드는 동일 종목 10%(조건부 25%) 한도가 있어 운용 형태에 맞는지 확인하세요.")
            mx = ce["max_name"]
            m = st.columns(5)
            m[0].metric("한 종목 최대 비중", f"{mx.max():.1%}")
            m[1].metric("한 종목 10% 초과일", f"{(mx > 0.10).mean():.0%}")
            m[2].metric("한 종목 25% 초과일", f"{(mx > 0.25).mean():.0%}")
            m[3].metric("2개 이상 계좌가 같은 종목 보유일", f"{ce['dup_days']:.0%}")
            m[4].metric("결합 노출 최대", f"{ce['gross'].max():.0%}")
            by = ce["by_name"]
            if len(by):
                top = by.reset_index().groupby("ticker").agg(최대비중=("cw", "max"), 보유일=("cw", "size"), 최대계좌수=("n", "max"))
                nm = fs.ds.meta["name"] if "name" in fs.ds.meta else None
                if nm is not None:
                    top.insert(0, "종목명", nm.reindex(top.index).values)
                st.dataframe(top.sort_values("최대비중", ascending=False).head(15).style.format({"최대비중": "{:.1%}"}), width="stretch")


# ------------------------------------------------------------------ ④ 핵심 조건 민감도
with tab4:
    from ppl.insights import run_sensitivity, strategy_kind, KEY, SOURCES
    kind = strategy_kind(spec)
    st.markdown(f"현재 전략 **{spec['name']}** ({'추세추종' if kind == 'trend' else '역추세'}형)에서 **핵심 조건을 하나씩만 바꿨을 때** "
                "CAGR·MDD가 얼마나 움직이는지 봅니다. 크게 움직이는 조건일수록 판단에 신경 써야 할 스위치입니다. "
                "세밀한 값 최적화가 아니라 '켜고 끄기·크게 바꾸기' 수준의 점검입니다.")
    if st.button("▶ 민감도 점검 실행 (조건 수 × 백테스트 1회, 웹에서 1~3분)", type="primary"):
        bar = st.progress(0.0, "기준 실행 중…")
        df, base = run_sensitivity(fs, spec, bench, progress=lambda p, t: bar.progress(p, t))
        bar.empty()
        ss["sens"] = {"df": df, "base": base, "name": spec["name"], "kind": kind}
    sv = ss.get("sens")
    if sv:
        b = sv["base"]
        st.markdown(f"**기준: {sv['name']}** — CAGR {b['CAGR']:.1%} · MDD {b['MDD']:.1%} · Sharpe {b['Sharpe']:.2f} · 평균 노출 {b.get('평균 노출', np.nan):.0%}")
        df = sv["df"].copy()
        df["노출 환산 CAGR"] = df["CAGR"] / df["평균 노출"]
        fmt = {c: "{:+.1%}" for c in ("ΔCAGR", "ΔMDD")}
        fmt.update({c: "{:.1%}" for c in ("CAGR", "MDD", "평균 노출", "노출 환산 CAGR")})
        fmt.update({"Sharpe": "{:.2f}", "ΔSharpe": "{:+.2f}"})
        def tint(v):                                               # matplotlib 없이 색칠: 좋아짐 초록, 나빠짐 빨강
            if v is None or not np.isfinite(v) or abs(v) < 0.005:
                return ""
            a = min(abs(v) / 0.15, 1) * 0.45
            return f"background-color: rgba({'46,160,67' if v > 0 else '217,83,79'},{a:.2f})"
        st.dataframe(df.style.format(fmt, na_rep="–").map(tint, subset=["ΔCAGR", "ΔMDD"]), width="stretch", hide_index=True)
        long = df.melt(id_vars=["조건"], value_vars=["ΔCAGR", "ΔMDD"], var_name="지표", value_name="변화")
        st.plotly_chart(px.bar(long, x="변화", y="조건", color="지표", orientation="h", barmode="group",
                               color_discrete_map={"ΔCAGR": "#2f6fdf", "ΔMDD": "#d9534f"}).update_layout(
            height=max(320, 28 * len(df)), xaxis_tickformat="+.0%", yaxis=dict(autorange="reversed"),
            margin=dict(l=10, r=10, t=10, b=10)), width="stretch")
        st.caption("ΔMDD가 양수면 낙폭이 줄었다는 뜻(좋아짐). 평균 노출이 크게 달라진 행은 CAGR 차이 대부분이 노출 차이일 수 있으니 "
                   "'노출 환산 CAGR'이나 ① 노출 맞추기로 다시 비교하세요. 한 번에 하나씩만 바꾼 결과이며 조건끼리의 상호작용은 반영하지 않습니다.")
    with st.expander("근거 자료"):
        for t, u in SOURCES:
            st.markdown(f"- [{t}]({u})")
