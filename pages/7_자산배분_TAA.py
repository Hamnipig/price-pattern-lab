"""월간 자산배분(TAA): 13612W 상대모멘텀 + VAA Breadth + 시장신호 + 조건부 섹터 결합 + 앙상블 + 위험상한."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import copy
import io
import os
import tempfile
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from ppl.ui import init_state
from ppl import taa

st.set_page_config(page_title="자산배분 TAA · Price Pattern Lab", page_icon="🧭", layout="wide")
init_state()
ss = st.session_state
st.title("🧭 자산배분 (상대모멘텀 TAA)")
st.caption("월말마다 13612W 모멘텀으로 강한 자산을 고르고, 시장 폭·시장신호로 위험자산 비중을 줄이며, 여러 서브모델을 섞습니다. "
           "RODI LAB 4강 Sector Plus 노트북과 같은 규칙이며, 같은 엑셀로 돌리면 노트북과 비중·수익률이 일치합니다.")

PCT = lambda v: "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1%}"

# ------------------------------------------------------------------ ① 데이터
st.subheader("① 데이터")
src = st.radio("형식", ["ra", "generic"], horizontal=True,
               format_func=lambda x: {"ra": "강의 엑셀 (ra_raw1.xlsx 형식)", "generic": "일반 가격·수익률 파일 (csv·xlsx)"}[x])
if src == "ra":
    st.caption("시트 raw_9assets(기본 자산군)·raw_8sector(섹터), 3번째 행이 머리글. 각 시트 = [월간 수익률 | 12개월 | 13612W] 블록 + 시장신호 열. "
               "올린 파일은 이 화면(세션)에서만 쓰고 서버에 저장하지 않습니다.")
    c = st.columns([3, 1, 1])
    up = c[0].file_uploader("엑셀 올리기", type=["xlsx"], key="taa_up")
    start = c[1].text_input("시작 월", "2005", help="노트북은 2005년부터")
    if up is not None and c[2].button("불러오기", width="stretch"):
        try:
            ss["taa_data"] = taa.load_ra_raw(up, start=start)
            ss.pop("taa_res", None)
        except Exception as e:
            st.error(f"읽기 실패: {e}")
    if c[2].button("가상 예시 데이터", width="stretch", help="화면 시험용. 실제 시장 아님"):
        p = os.path.join(tempfile.gettempdir(), "ra_raw_sample.xlsx")
        taa.make_sample_ra_raw(p)
        ss["taa_data"] = taa.load_ra_raw(p, start=start)
        ss["taa_data"].source = "⚠️ 가상 예시 데이터 (실제 시장 아님)"
        ss.pop("taa_res", None)
else:
    st.caption("첫 열 = 날짜, 나머지 열 = 자산별 가격(일간·월간 모두 가능, 월말로 맞춤) 또는 월간 수익률(소수). 13612W는 직접 계산합니다.")
    c = st.columns([3, 1, 1])
    up = c[0].file_uploader("파일 올리기", type=["xlsx", "csv"], key="taa_up_g")
    kind = c[1].radio("값", ["price", "return"], format_func=lambda x: "가격" if x == "price" else "월간 수익률")
    start = c[2].text_input("시작 월", "", key="g_start", help="비우면 처음부터")
    if up is not None:
        try:
            ret = taa.load_prices(up, kind, start or None)
            cols = list(ret.columns)
            g = st.columns(4)
            base = g[0].multiselect("기본 universe 자산", cols, default=cols)
            sector = g[1].multiselect("섹터 universe 자산 (선택)", cols, default=[])
            sig = g[2].multiselect("시장신호로 쓸 자산 (13612W > 0 = 좋음)", cols, default=[])
            if g[3].button("이 구성으로 불러오기", width="stretch"):
                groups = {"base": base}
                if sector:
                    groups["sector"] = sector
                ss["taa_data"] = taa.data_from_returns(ret, groups, sig)
                ss.pop("taa_res", None)
        except Exception as e:
            st.error(f"읽기 실패: {e}")

data = ss.get("taa_data")
if data is None:
    st.info("강의 엑셀(ra_raw1.xlsx)을 올리거나, 일반 가격 파일을 올리거나, '가상 예시 데이터'로 화면을 먼저 볼 수 있습니다.")
    st.stop()
sm = data.summary()
if "가상" in sm["출처"]:
    st.error("⚠️ 가상 예시 데이터입니다. 결과를 투자 판단에 쓰지 마세요.")
st.caption(f"{sm['출처']} · {sm['기간']} · {sm['월 수']}개월 · 자산 {sm['자산 수']}개 · 시장신호 {', '.join(sm['시장신호']) or '없음'}")
with st.expander("universe 구성 보기"):
    st.json(sm["universe"])

# ------------------------------------------------------------------ ② 전략 설정
st.subheader("② 전략 설정")
if "taa_spec" not in ss or st.button("Sector Plus 기본값으로 되돌리기"):
    ss["taa_spec"] = taa.preset_sector_plus()
sp = copy.deepcopy(ss["taa_spec"])
assets = data.assets
unis = list(data.universes)

with st.expander("자산 역할 — 현금·안전·위험", expanded=False):
    c = st.columns(2)
    sp["cash"] = c[0].selectbox("현금(기준) 자산", assets, index=assets.index(sp["cash"]) if sp["cash"] in assets else 0,
                                help="① 선택 기준: 이 자산보다 모멘텀이 높아야 후보 ② 위험자산에 안 쓴 비중을 두는 곳")
    sp["safe"] = c[1].multiselect("안전자산", assets, default=[a for a in sp["safe"] if a in assets])
    for u in unis:
        sp["risky"][u] = st.multiselect(f"위험자산 목록 — {u} (breadth 판정·위험비중 계산에 사용)", assets,
                                        default=[a for a in sp["risky"].get(u, []) if a in assets], key=f"risky.{u}")
    sp["warmup"] = int(st.number_input("시작 후 건너뛸 개월 수", 0, 36, int(sp.get("warmup", 12)), 1,
                                       help="노트북: 12개월 (12개월 모멘텀이 쌓일 때까지)"))

with st.expander("서브모델", expanded=True):
    st.caption("fallback: 13612W가 현금보다 높은 자산 중 상위 N개를 1/N씩, 못 채운 슬롯은 현금 · "
               "breadth: 위험자산 중 13612W ≤ 0인 bad asset 수 b → 안전비중 min(1, b/B), 나머지를 상위 N개에 균등 · "
               "signal: 시장신호가 모두 양수면 위험 100%, 하나만 양수면 50%, 모두 음수면 0%")
    mdf = pd.DataFrame(sp["models"]).reindex(columns=["id", "type", "universe", "n", "B", "breadth"])
    mdf = st.data_editor(mdf, num_rows="dynamic", width="stretch", key="taa_models", column_config={
        "id": st.column_config.TextColumn("이름"),
        "type": st.column_config.SelectboxColumn("종류", options=list(taa.TYPES)),
        "universe": st.column_config.SelectboxColumn("universe", options=unis),
        "n": st.column_config.NumberColumn("상위 N", min_value=1, max_value=20, step=1),
        "B": st.column_config.NumberColumn("B (breadth)", min_value=1, max_value=30, step=1),
        "breadth": st.column_config.SelectboxColumn("bad asset을 셀 위험자산 목록", options=unis)})
    sp["models"] = [{k: v for k, v in r.items() if not (isinstance(v, float) and np.isnan(v)) and v is not None}
                    for r in mdf.to_dict("records") if r.get("id")]
    ids = [m["id"] for m in sp["models"]]

with st.expander("조건부 결합 (기본 모델 → 섹터 모델)", expanded=True):
    st.caption("기본 모델의 위험자산 비중이 조건을 만족하는 달에만 대체 모델(섹터) 비중으로 바꿉니다. eq1 = 위험비중 100%일 때, gt = 기준 초과일 때")
    odf = pd.DataFrame(sp.get("overlays", [])).reindex(columns=["id", "base", "alt", "rule", "thr"])
    odf = st.data_editor(odf, num_rows="dynamic", width="stretch", key="taa_ov", column_config={
        "id": st.column_config.TextColumn("이름"),
        "base": st.column_config.SelectboxColumn("기본 모델", options=ids),
        "alt": st.column_config.SelectboxColumn("대체 모델", options=ids),
        "rule": st.column_config.SelectboxColumn("조건", options=["eq1", "gt"]),
        "thr": st.column_config.NumberColumn("기준 (gt)", min_value=0.0, max_value=1.0, step=0.05)})
    sp["overlays"] = [r for r in odf.to_dict("records") if r.get("id") and r.get("base") and r.get("alt")]

with st.expander("앙상블 · 위험상한 · 비용", expanded=True):
    names = ids + [o["id"] for o in sp["overlays"]]
    cols = st.columns(min(len(names), 6) or 1)
    ens = {}
    for j, nme in enumerate(names):
        ens[nme] = cols[j % len(cols)].number_input(f"{nme} 비중", 0.0, 1.0, float(sp["ensemble"].get(nme, 0.0)), 0.0001,
                                                     format="%.4f", key=f"ens.{nme}")
    sp["ensemble"] = ens
    st.caption(f"비중 합계 {sum(ens.values()):.2%} (합이 100%가 아니면 비율대로 맞춥니다). 노트북: 1_1·1_2·1_3 각 16.67%, 두 결합 모델 각 25%")
    c = st.columns(4)
    cap_on = c[0].checkbox("위험자산 총비중 상한", sp.get("cap") is not None and sp["cap"] < 1)
    sp["cap"] = c[1].number_input("상한", 0.0, 1.0, float(sp.get("cap") or 0.7), 0.01, disabled=not cap_on) if cap_on else None
    sp["cap_universe"] = c[2].selectbox("상한을 적용할 위험자산 목록", unis, index=unis.index(sp.get("cap_universe", unis[-1]))
                                        if sp.get("cap_universe") in unis else len(unis) - 1)
    sp["cost"] = c[3].number_input("거래비용 (편도, 매매금액 대비)", 0.0, 0.01, float(sp.get("cost", 0.0)), 0.0005, format="%.4f",
                                   help="ETF 수수료+스프레드 등. 노트북은 0")
    sp["eval_from"] = st.radio("성과 계산 시작", ["data", "invested"], horizontal=True,
                               index=0 if sp.get("eval_from", "data") == "data" else 1,
                               format_func=lambda x: "데이터 첫 달부터 (노트북과 같음, 투자 전 달은 0%)" if x == "data" else "처음 투자한 다음 달부터")
ss["taa_spec"] = sp

if st.button("▶ 실행", type="primary"):
    try:
        with st.spinner("월별 비중 계산 중…"):
            ss["taa_res"] = taa.run_taa(data, sp)
    except Exception as e:
        st.error(f"실행 실패: {e}")

res = ss.get("taa_res")
if not res:
    st.stop()

# ------------------------------------------------------------------ ③ 결과
st.subheader("③ 결과")
spr = res["spec"]
risky_all = spr["risky"][spr.get("cap_universe", unis[-1])]
r = res["returns"]
fs_ = taa.stats(r, res["weights"], risky_all, res["turnover"])
m = st.columns(6)
for col, (k, lab) in zip(m, [("CAGR", "연평균 수익률"), ("MDD", "최대낙폭"), ("Sharpe", "Sharpe"), ("변동성", "변동성"),
                             ("평균 위험자산 비중", "평균 위험자산 비중"), ("연 회전율(편도)", "연 회전율(편도)")]):
    v = fs_.get(k)
    col.metric(lab, "–" if v is None else (f"{v:.2f}" if k == "Sharpe" else (f"{v:.1f}회" if "회전율" in k else PCT(v))))
st.caption(f"{fs_.get('기간')} · 월간 수익률 기준(무위험수익률 0). 비중은 월말에 정하고 다음 달 수익률에 적용합니다.")

rows = {"최종 (앙상블·상한)": fs_}
for k in res["model_returns"]:
    rr = res["model_returns"][k].loc[r.index[0]:]
    rows[k] = taa.stats(rr)
tbl = pd.DataFrame(rows).T[["CAGR", "MDD", "Sharpe", "변동성", "월 승률", "최악의 달"]]
t1, t2, t3, t4, t5 = st.tabs(["누적 수익", "연도별", "위험·안전 비중", "서브모델 비교", "회전율"])
with t1:
    fig = go.Figure()
    w = (1 + r).cumprod()
    fig.add_trace(go.Scatter(x=w.index.to_timestamp(), y=w, name="최종", line=dict(width=2.6, color="#2f6fdf")))
    show = st.multiselect("함께 볼 서브모델·자산", list(res["model_returns"].columns) + list(res["ret_table"].columns),
                          default=[], key="taa_show")
    for k in show:
        s = res["model_returns"][k] if k in res["model_returns"] else res["ret_table"][k]
        s = s.loc[r.index[0]:]
        fig.add_trace(go.Scatter(x=s.index.to_timestamp(), y=(1 + s).cumprod(), name=k, line=dict(width=1.2)))
    dd = w / w.cummax() - 1
    fig.add_trace(go.Scatter(x=dd.index.to_timestamp(), y=dd + 0, name="최종 낙폭", yaxis="y2", fill="tozeroy",
                             line=dict(width=0.8, color="#d9534f"), opacity=0.4))
    fig.update_layout(height=480, yaxis=dict(title="누적(시작=1)", domain=[0.3, 1]),
                      yaxis2=dict(title="낙폭", domain=[0, 0.25], tickformat=".0%"), legend=dict(orientation="h"),
                      margin=dict(l=10, r=10, t=30, b=10), hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
with t2:
    yr = pd.DataFrame({"최종": taa.yearly(r), **{k: taa.yearly(res["model_returns"][k].loc[r.index[0]:]) for k in res["model_returns"]}})
    alloc = taa.allocation_split(res["weights"], risky_all, spr["safe"])
    yr["평균 위험자산 비중"] = alloc["위험자산"].groupby(alloc.index.year).mean()
    st.dataframe(yr.style.format("{:.1%}", na_rep="–"), width="stretch")
    st.caption("연 수익률은 월 수익률을 복리로 곱한 값입니다 (노트북 일부 셀의 단순 합과 다를 수 있음).")
with t3:
    a = taa.allocation_split(res["weights"], risky_all, spr["safe"])
    st.plotly_chart(px.area(a.set_index(a.index.to_timestamp()), title="위험자산 / 안전자산 비중 (월말 목표)").update_layout(
        height=360, yaxis_tickformat=".0%", legend=dict(orientation="h")), width="stretch")
    for mid, bad in res["bad_assets"].items():
        if len(bad):
            st.caption(f"{mid}: bad asset 수 (최근 12개월) — " + ", ".join(f"{d}: {int(v)}" for d, v in bad.tail(12).items()))
    for oid, msk in res["switch"].items():
        st.caption(f"{oid}: 섹터 모델로 바뀐 달 {int(msk.sum())}개 / {len(msk)}개월")
with t4:
    st.dataframe(tbl.style.format({c: ("{:.2f}" if c == "Sharpe" else "{:.1%}") for c in tbl.columns}, na_rep="–"), width="stretch")
    st.caption("서로 다른 국면에서 강한 모델을 섞을수록 앙상블의 낙폭이 줄어듭니다. 상관은 아래:")
    st.dataframe(res["model_returns"].loc[r.index[0]:].corr().style.format("{:.2f}"), width="stretch")
with t5:
    to = res["turnover"]
    ton = res["turnover_notebook"]
    tt = pd.DataFrame({"회전율(편도, 가격 변동 반영)": to.groupby(to.index.year).sum(),
                       "노트북 방식": ton.groupby(ton.index.year).sum()})
    st.dataframe(tt.style.format("{:.2f}"), width="stretch")
    st.caption("노트북의 calculate_turnover는 수익률을 %로 보고 (100+r)/100을 곱합니다. 데이터는 소수 수익률이라 "
               "보유 자산의 가격 변동이 거의 반영되지 않아 회전율이 조금 다르게 나옵니다. 왼쪽 열이 (1+r)로 고친 값입니다.")

# ------------------------------------------------------------------ ④ 이번 달 배분
st.subheader("④ 다음 달 목표 비중")
W = res["weights"]
last, prev = W.index[-1], W.index[-2]
st.markdown(f"**{last} 말 자료 기준 → {last + 1} 한 달 동안 보유할 목표 비중.** 다음 달 말 자료가 나오면 다시 계산합니다.")
acct = st.number_input("계좌 금액 (원)", 0, 10**13, 100_000_000, 10_000_000, format="%d", key="taa_acct")
cur = W.loc[last]
cmp = pd.DataFrame({"목표 비중": cur, "전월 목표": W.loc[prev]})
cmp["변화"] = cmp["목표 비중"] - cmp["전월 목표"]
cmp["구분"] = ["안전" if a in spr["safe"] else ("위험" if a in risky_all else "기타") for a in cmp.index]
cmp["목표 금액(원)"] = cmp["목표 비중"] * acct
cmp = cmp[(cmp["목표 비중"].abs() > 1e-9) | (cmp["전월 목표"].abs() > 1e-9)].sort_values("목표 비중", ascending=False)
contrib = pd.DataFrame({k: res["models"][k].reindex(columns=W.columns, fill_value=0.0).loc[last]
                        for k in spr["ensemble"] if spr["ensemble"][k] and k in res["models"]})
c = st.columns([3, 2])
c[0].dataframe(cmp.style.format({"목표 비중": "{:.1%}", "전월 목표": "{:.1%}", "변화": "{:+.1%}", "목표 금액(원)": "{:,.0f}"}),
               width="stretch")
c[1].plotly_chart(px.pie(cmp[cmp["목표 비중"] > 1e-9].reset_index(), names="index", values="목표 비중", hole=0.45).update_layout(
    height=320, margin=dict(l=0, r=0, t=10, b=0)), width="stretch")
with st.expander("서브모델별 이번 달 비중 (앙상블 전, 상한 전)"):
    st.dataframe(contrib[(contrib.abs().sum(axis=1) > 1e-9)].style.format("{:.1%}"), width="stretch")
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    cmp.to_excel(xw, sheet_name="다음달_비중")
    W.set_axis(W.index.astype(str)).to_excel(xw, sheet_name="월별_비중")
    pd.DataFrame({"최종": r}).set_axis(r.index.astype(str)).to_excel(xw, sheet_name="월별_수익률")
    tbl.to_excel(xw, sheet_name="요약")
st.download_button("⬇ 비중·수익률 엑셀로 받기", buf.getvalue(), f"TAA_{spr['name']}_{last}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
st.caption("규칙의 기계적 출력이며 투자 권유가 아닙니다. 실제 운용 시 ETF 상장 시점, 환율, 세금, 스프레드를 따로 고려하세요.")
