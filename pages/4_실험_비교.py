import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import pandas as pd
import streamlit as st
from ppl.ui import init_state, sidebar_dataset, set_spec, equity_chart, fmt_metrics
from ppl.registry import list_runs, load_nav, delete_run, spec_diff
from ppl.presets import merge_defaults

st.set_page_config(page_title="실험 비교 · Price Pattern Lab", page_icon="📒", layout="wide")
init_state()
fs = sidebar_dataset()
st.title("📒 실험 비교")

runs = list_runs()
if not runs:
    st.info("저장된 실행이 없습니다. 백테스트 결과의 '실행 기록' 탭에서 저장하세요.")
    st.stop()

rows = []
for r in runs:
    m = r["metrics"].get("전체") or r["metrics"].get("요약") or {}
    oos = r["metrics"].get("표본 외", {})
    g = lambda d, *ks: next((d[k] for k in ks if k in d), None)
    rows.append({"id": r["id"], "시각": r["time"], "전략": r["name"], "데이터": r["dataset"], "메모": r.get("note", ""),
                 "CAGR": g(m, "CAGR", "전체 CAGR"), "Sharpe": g(m, "Sharpe", "전체 Sharpe"), "MDD": g(m, "MDD", "전체 MDD"),
                 "OOS Sharpe": g(oos, "Sharpe") if oos else g(m, "OOS Sharpe")})
tbl = pd.DataFrame(rows).set_index("id")
st.dataframe(tbl.style.format({"CAGR": "{:.1%}", "MDD": "{:.1%}", "Sharpe": "{:.2f}", "OOS Sharpe": "{:.2f}"}, na_rep="–"),
             width="stretch")

sel = st.multiselect("비교할 실행", list(tbl.index), default=list(tbl.index)[-2:],
                     format_func=lambda i: f"{tbl.loc[i, '시각']} · {tbl.loc[i, '전략']}")
if sel:
    navs = {f"{tbl.loc[i, '전략']} ({i[-4:]})": load_nav(i)["nav"] for i in sel if load_nav(i) is not None}
    if navs:
        first = list(navs)[-1]
        others = {k: v for k, v in navs.items() if k != first}
        bench = fs.ds.bench if fs is not None else None
        st.plotly_chart(equity_chart(navs[first], bench, None, None, others=others), width="stretch")
        st.caption(f"굵은 파란선: {first}")
    byid = {r["id"]: r for r in runs}
    if len(sel) == 2:
        a, b = byid[sel[0]], byid[sel[1]]
        d = spec_diff(a["spec"], b["spec"])
        st.markdown(f"**스펙 차이** — {a['name']} vs {b['name']}")
        st.dataframe(pd.DataFrame(d, columns=["경로", sel[0][-4:], sel[1][-4:]]).astype(str), width="stretch") if d else st.write("차이 없음")
    c = st.columns(3)
    one = c[0].selectbox("작업할 실행", sel, format_func=lambda i: f"{tbl.loc[i, '전략']} ({i[-4:]})")
    if c[1].button("이 실행의 전략 불러오기"):
        set_spec(merge_defaults(byid[one]["spec"]))
        st.success("불러왔습니다. 전략 백테스트 페이지로 이동하세요.")
    if c[2].button("이 실행 삭제"):
        delete_run(one)
        st.rerun()
    with st.expander("선택 실행의 지표 전체"):
        st.json(byid[one]["metrics"])
