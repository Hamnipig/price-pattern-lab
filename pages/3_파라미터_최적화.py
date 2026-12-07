import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import copy
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from ppl.ui import init_state, require_store, set_spec, equity_chart, ACCENT, GREY
from ppl.strategy import tunable_params, set_path, get_path
from ppl.optimize import search, plateau_score, dsr_for_best, walk_forward, make_grid
from ppl.registry import log_run
from ppl.metrics import perf_stats

to_py = lambda v: v.item() if hasattr(v, "item") else v

st.set_page_config(page_title="파라미터 최적화 · Price Pattern Lab", page_icon="🎯", layout="wide")
init_state()
fs = require_store()
ss = st.session_state
spec = ss["spec"]
st.title("🎯 파라미터 최적화")
st.caption(f"기준 전략: **{spec['name']}** (전략 백테스트 페이지에서 편집) · 표본 내 마지막 날: {spec['period']['is_end']}")

tp = tunable_params(spec)
params = st.multiselect("탐색할 파라미터 (1~3개 권장)", list(tp), max_selections=4,
                        help="켜져 있는 블록의 숫자 파라미터만 나옵니다.")
space = {}
for p in params:
    cur, lo, hi, step = tp[p]
    c = st.columns([3, 2, 2, 2, 3])
    c[0].markdown(f"**{p}**  \n현재 {cur}")
    isint = isinstance(cur, int) and not isinstance(cur, bool)
    a = c[1].number_input("최소", value=float(max(lo, cur - 2 * step)), step=float(step), key=f"lo.{p}")
    b = c[2].number_input("최대", value=float(min(hi, cur + 2 * step)), step=float(step), key=f"hi.{p}")
    s = c[3].number_input("간격", value=float(step), min_value=float(step) / 10, step=float(step), key=f"st.{p}")
    vals = list(np.round(np.arange(a, b + s / 2, s), 6))
    if isint:
        vals = sorted(set(int(round(v)) for v in vals))
    txt = c[4].text_input("값 목록 (직접 수정 가능)", ", ".join(str(v) for v in vals), key=f"vals.{p}.{a}.{b}.{s}")
    try:
        space[p] = [int(round(float(x))) if isint else float(x) for x in txt.split(",") if x.strip()]
    except ValueError:
        st.error(f"{p}: 숫자 목록을 쉼표로 구분해 입력하세요.")

c = st.columns(4)
mode = c[0].radio("탐색 방식", ["grid", "random"], format_func=lambda x: "전수(그리드)" if x == "grid" else "랜덤 표본",
                  horizontal=True)
n_rand = c[1].number_input("랜덤 표본 수", 5, 500, 30, 5, disabled=mode == "grid")
obj = c[2].selectbox("선택 기준 (표본 내)", ["Sharpe", "Calmar", "CAGR", "Sortino", "연 알파"])
n_total = int(np.prod([len(v) for v in space.values()])) if space else 0
n_run = n_total if mode == "grid" else min(n_total, int(n_rand))
c[3].metric("실행할 조합 수", n_run, help="실데이터 KOSPI 전 종목 기준 조합당 약 2초")

if st.button("▶ 탐색 실행", type="primary", disabled=n_run == 0):
    bar = st.progress(0.0)
    df, navs = search(fs, spec, space, fs.ds.bench, mode, int(n_rand),
                      progress=lambda p, t: bar.progress(p, t))
    bar.empty()
    ss["opt"] = {"df": df, "navs": navs, "space": space, "obj": obj, "mode": mode, "spec": copy.deepcopy(spec)}

opt = ss.get("opt")
if not opt:
    st.info("파라미터를 고르고 ▶ 탐색 실행을 누르세요.")
    st.stop()

df, navs, space_, obj_ = opt["df"], opt["navs"], opt["space"], opt["obj"]
ps = list(space_)
is_col, oos_col = f"IS {obj_}", f"OOS {obj_}"
if is_col not in df:
    is_col = f"전체 {obj_}"
if opt["mode"] == "grid" and len(ps) >= 1:
    df["평탄도(이웃 평균)"] = plateau_score(df, ps, is_col)
best = int(df[is_col].idxmax())
dsr = dsr_for_best(df, navs, is_col, opt["spec"]["period"].get("is_end"))

st.subheader("결과")
c = st.columns(4)
c[0].metric("시도한 조합", len(df))
c[1].metric(f"IS 최고 {obj_}", f"{df.loc[best, is_col]:.2f}")
c[2].metric(f"그 조합의 OOS {obj_}", f"{df.loc[best, oos_col]:.2f}" if oos_col in df else "–")
c[3].metric("Deflated Sharpe (IS 최고)", f"{dsr.get('DSR', np.nan):.0%}" if dsr else "–",
            help="시도 횟수를 감안했을 때 IS 최고 조합의 진짜 Sharpe가 0보다 클 확률 (Bailey & López de Prado 2014). 95% 미만이면 우연일 가능성을 의심")
if dsr and dsr.get("DSR", 1) < 0.95:
    st.warning(f"DSR {dsr['DSR']:.0%}: {len(df)}개 조합을 시도한 것을 감안하면 IS 최고 성과가 운일 가능성을 배제하기 어렵습니다.")

t1, t2, t3, t4 = st.tabs(["표", "지형도", "IS vs OOS", "워크포워드"])
with t1:
    show = df.sort_values(is_col, ascending=False)
    st.dataframe(show.style.format(precision=3).highlight_max(subset=[is_col], color="#dbe7ff"),
                 width="stretch", height=420)
    st.download_button("결과 CSV", show.to_csv(index=False).encode("utf-8-sig"), "optimization.csv")
    pick = st.selectbox("전략에 적용할 조합", show.index, format_func=lambda i: " · ".join(f"{p}={df.loc[i, 'p:' + p]}" for p in ps)
                        + f"  (IS {df.loc[i, is_col]:.2f}" + (f", OOS {df.loc[i, oos_col]:.2f})" if oos_col in df else ")"))
    cc = st.columns(2)
    if cc[0].button("이 조합을 현재 전략에 적용"):
        sp = copy.deepcopy(opt["spec"])
        for p in ps:
            set_path(sp, p, to_py(df.loc[pick, f"p:{p}"]))
        sp["name"] = opt["spec"]["name"] + " (최적화 적용)"
        set_spec(sp)
        st.success("적용했습니다. 전략 백테스트 페이지에서 확인하세요.")
    if cc[1].button("이 조합을 실험 기록에 저장"):
        sp = copy.deepcopy(opt["spec"])
        for p in ps:
            set_path(sp, p, to_py(df.loc[pick, f"p:{p}"]))
        m = {"요약": {k: to_py(v) for k, v in df.loc[pick].items() if not str(k).startswith("p:")}, "탐색": {"조합 수": len(df), **({"DSR(IS 최고)": dsr.get("DSR")} if dsr else {})}}
        st.success(f"저장: {log_run(sp, ss['dataset'], m, navs[pick], note=f'최적화 {len(df)}조합 중 선택')}")

with t2:
    metric = st.radio("색 지표", [c for c in df.columns if c.startswith(("IS ", "OOS ", "전체 ", "평탄도"))],
                      horizontal=True, index=0)
    if len(ps) == 1:
        fig = go.Figure()
        for col, colr in ((is_col, ACCENT), (oos_col, GREY)):
            if col in df:
                d = df.sort_values(f"p:{ps[0]}")
                fig.add_trace(go.Scatter(x=d[f"p:{ps[0]}"], y=d[col], name=col, mode="lines+markers", line=dict(color=colr)))
        fig.update_layout(xaxis_title=ps[0], height=420)
        st.plotly_chart(fig, width="stretch")
    elif len(ps) >= 2:
        a, b_ = st.columns(2)
        px_ = a.selectbox("가로축", ps, index=0)
        py_ = b_.selectbox("세로축", ps, index=1)
        pv = df.pivot_table(index=f"p:{py_}", columns=f"p:{px_}", values=metric, aggfunc="mean")
        fig = px.imshow(pv, text_auto=".2f", aspect="auto", color_continuous_scale="Blues",
                        labels=dict(x=px_, y=py_, color=metric))
        fig.update_layout(height=460)
        st.plotly_chart(fig, width="stretch")
        if len(ps) > 2:
            st.caption("나머지 파라미터는 평균값으로 집계했습니다.")
with t3:
    if oos_col in df:
        fig = px.scatter(df, x=is_col, y=oos_col, hover_data=[f"p:{p}" for p in ps], height=440)
        fig.add_trace(go.Scatter(x=[df.loc[best, is_col]], y=[df.loc[best, oos_col]], mode="markers",
                                 marker=dict(size=14, color=ACCENT, symbol="star"), name="IS 최고"))
        st.plotly_chart(fig, width="stretch")
        rho = df[[is_col, oos_col]].corr(method="spearman").iloc[0, 1]
        st.markdown(f"IS와 OOS 순위 상관(스피어만): **{rho:.2f}** — 낮거나 음수면 IS에서 고른 순위가 표본 밖에서 유지되지 않는다는 뜻입니다.")
    else:
        st.info("표본 내 마지막 날이 기간 안에 있어야 OOS를 계산합니다.")
with t4:
    st.markdown("조합별로 이미 계산한 일간 수익률에서, 직전 N년 성과 1위 조합을 다음 1년에 쓰는 방식을 이어 붙입니다.")
    c = st.columns(3)
    tr_y = c[0].number_input("선택 구간(년)", 1, 8, 3)
    te_y = c[1].number_input("검증 구간(년)", 1, 3, 1)
    wobj = c[2].selectbox("선택 기준", ["Sharpe", "Calmar", "CAGR"])
    wf_nav, log = walk_forward(df, navs, int(tr_y), int(te_y), wobj)
    if wf_nav is None:
        st.info("기간이 짧아 워크포워드를 만들 수 없습니다.")
    else:
        fixed = navs[best].reindex(wf_nav.index)
        st.plotly_chart(equity_chart(wf_nav, fs.ds.bench, None, None, others={"IS 최고 조합 고정": fixed}),
                        width="stretch")
        s = perf_stats(wf_nav, fs.ds.bench)
        st.markdown(f"워크포워드 CAGR **{s['CAGR']:.1%}**, Sharpe **{s['Sharpe']:.2f}**, MDD **{s['MDD']:.1%}**")
        st.dataframe(log, width="stretch")
