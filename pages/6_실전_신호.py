"""실전 신호: 선택한 전략을 데이터 마지막 날까지 적용해 다음 거래일 매수·매도 목록을 만든다."""
import copy
import io
import pandas as pd
import streamlit as st
from ppl.ui import init_state, require_store, strategy_picker, set_spec, _free_memory
from ppl.live import live_orders, check_holdings

st.set_page_config(page_title="실전 신호 · Price Pattern Lab", page_icon="📋", layout="wide")
init_state()
fs = require_store()
ss = st.session_state
st.title("📋 실전 신호 — 다음 거래일 주문")
st.caption("전략을 데이터 마지막 날 종가까지 적용해 **다음 거래일에 매수·매도할 종목**을 정리합니다. "
           "백테스트와 똑같은 규칙(신호는 종가, 체결은 다음 날)을 씁니다. 규칙의 기계적 출력이며 투자 권유가 아닙니다.")

strategy_picker()
spec = ss["spec"]

# ------------------------------------------------------------------ 데이터 기준일
last = fs.C.index[-1]
today = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None).normalize()
lag = len(pd.bdate_range(last + pd.Timedelta(days=1), today - pd.Timedelta(days=1)))   # 빠진 평일 수 (오늘 제외)
c = st.columns([3, 1])
c[0].markdown(f"**데이터 기준일: {last.date()}** (오늘 {today.date()}) · 데이터셋 `{ss['dataset']}` · 전략 **{spec['name']}**")
if lag > 0:
    c[0].warning(f"기준일 이후 평일 {lag}일 치 자료가 없습니다. 공개 데이터(marcap)는 보통 하루 이틀 늦게 올라옵니다. "
                 "신호는 기준일 종가 기준이므로, 그 사이 시세 변화는 직접 확인하세요.")
if ss["dataset"] in ("krx_marcap", "kospi_marcap") and c[1].button("🔄 최신 데이터 받기", width="stretch",
                                                                  help="marcap 올해 파일을 다시 받아 데이터셋을 새로 만듭니다 (1~2분)"):
    from ppl.marcap import ensure_web_dataset
    _free_memory()
    with st.spinner("marcap 최신 자료 받는 중…"):
        mk = ("KOSPI", "KOSDAQ") if ss["dataset"] == "krx_marcap" else ("KOSPI",)
        ensure_web_dataset(ss["data_dir"], name=ss["dataset"], markets=mk, refresh=True, log=lambda *a: None)
    ss.pop("live", None)
    st.rerun()

c = st.columns(3)
acct = c[0].number_input("계좌 금액 (원, 주문 금액·수량 계산용)", 0, 10**13, int(ss.get("live_acct", 100_000_000)), 10_000_000,
                         format="%d", key="live_acct")
c[1].metric("체결 기준", "다음 거래일 " + ("시가" if spec["execution"].get("price", "O") == "O" else "HLC3"))
c[2].metric("운용 시작일 (모델 보유 계산)", str(spec["period"]["start"]))
st.caption("모델 보유 종목은 **전략 시작일부터 규칙대로 운용했다고 가정**한 결과입니다. 실제 계좌와 다르면 아래 '내 보유 종목 점검'에 넣어 확인하세요.")

if st.button("▶ 오늘 신호 계산", type="primary"):
    with st.spinner("마지막 날까지 전략 적용 중…"):
        ss["live"] = {"out": live_orders(fs, spec, account=float(acct) or None), "name": spec["name"], "asof": last}

lv = ss.get("live")
if not lv:
    st.info("전략을 고르고 **▶ 오늘 신호 계산**을 누르세요.")
    st.stop()
o = lv["out"]
sm = o["summary"]
if lv["name"] != spec["name"]:
    st.warning(f"아래는 '{lv['name']}' 전략 결과입니다. 바꾼 전략으로 보려면 다시 계산하세요.")

PCT = {"수익률": "{:.1%}", "비중": "{:.1%}", "목표 비중": "{:.1%}", "한도 내 비중": "{:.1%}", "추가 비중": "{:.1%}",
       "당일 등락률": "{:.1%}", "손절까지": "{:.1%}", "거래대금/20일평균": "{:.1f}배", "평균단가": "{:,.0f}", "종가": "{:,.0f}",
       "진입가": "{:,.0f}", "손절선": "{:,.0f}", "참고 손절선": "{:,.0f}", "거래대금(억)": "{:,.0f}", "시가총액(억)": "{:,.0f}",
       "매수 금액(원)": "{:,.0f}", "매도 금액(원)": "{:,.0f}", "수량(대략)": "{:,.0f}", "순위 점수": "{:.3f}"}


def show(df, empty_msg):
    if df is None or not len(df):
        st.info(empty_msg)
        return
    st.dataframe(df.style.format({k: v for k, v in PCT.items() if k in df}, na_rep="–"), width="stretch", hide_index=True)


m = st.columns(6)
m[0].metric("매수", f"{sm['n_buy']}종목")
m[1].metric("매도", f"{sm['n_sell']}종목")
m[2].metric("추가매수", f"{sm['n_add']}종목")
m[3].metric("보유 유지", f"{sm['n_hold'] - sm['n_sell']}종목")
m[4].metric("현재 노출 → 주문 후", f"{sm['gross']:.0%} → {sm['gross_after']:.0%}", help=f"노출 한도 {sm['gross_cap']:.0%}")
m[5].metric("시장 국면", " · ".join(f"{k} {'ON' if v else 'OFF'}" for k, v in sm["regime"].items()),
            help="OFF인 시장은 신규 매수를 하지 않습니다 (국면 필터·시장 폭 설정)")
st.caption(f"신호 기준 {sm['asof']} 종가 → 주문 {sm['next_day']}(다음 거래일) {sm['exec_price']} · 진입 후보 {sm['n_cand']}개 중 "
           f"슬롯·한도 안에서 {sm['n_buy']}개 선택")

t1, t2, t3, t4, t5 = st.tabs([f"🟢 매수 ({sm['n_buy']})", f"🔴 매도 ({sm['n_sell']})", f"➕ 추가매수 ({sm['n_add']})",
                              f"📌 보유 유지 ({sm['n_hold'] - sm['n_sell']})", f"🔎 후보 전체 ({sm['n_cand']})"])
with t1:
    show(o["buys"], "다음 거래일 신규 매수 신호가 없습니다.")
    if len(o["buys"]):
        st.caption("목표 비중은 계좌(NAV) 대비. '한도 내 비중'은 매도·추가매수 반영 후 총 노출 한도 안에서 실제로 들어갈 비중입니다. "
                   "'참고 손절선' = 종가 − k·ATR (추적 손절을 켠 전략만).")
with t2:
    show(o["sells"], "다음 거래일 매도할 모델 보유 종목이 없습니다.")
with t3:
    show(o["adds"], "추가매수(피라미딩) 대상이 없습니다.")
with t4:
    holds = o["holds"]
    if len(holds) and len(o["sells"]):
        holds = holds[~holds["종목코드"].isin(o["sells"]["종목코드"])]
    show(holds, "보유 유지 종목이 없습니다.")
    if len(holds):
        st.caption("손절선 아래로 종가가 내려가면 다음 날 매도 신호가 납니다. '손절까지'는 종가 대비 손절선까지 거리.")
with t5:
    show(o["candidates"], "기준일에 진입 조건을 모두 만족한 종목이 없습니다.")

# 내려받기
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    pd.DataFrame([{**{k: v for k, v in sm.items() if k != "regime"}, **{f"국면_{k}": v for k, v in sm["regime"].items()},
                   "전략": lv["name"]}]).to_excel(xw, sheet_name="요약", index=False)
    for sheet, key in (("매수", "buys"), ("매도", "sells"), ("추가매수", "adds"), ("보유", "holds"), ("후보", "candidates")):
        (o[key] if len(o[key]) else pd.DataFrame({"내용": ["없음"]})).to_excel(xw, sheet_name=sheet, index=False)
st.download_button("⬇ 주문 목록 엑셀로 받기", buf.getvalue(), f"신호_{lv['name']}_{sm['asof']}.xlsx",
                   "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

# ------------------------------------------------------------------ 내 보유 종목 점검
st.divider()
st.subheader("🔎 내 보유 종목 점검")
st.caption("실제 계좌의 종목을 넣으면 이 전략의 청산 규칙으로 **기준일 종가 기준 매도 여부**를 판정합니다. "
           "종목은 코드(005930) 또는 정확한 종목명, 진입일은 YYYY-MM-DD, 진입가는 비우면 진입일 종가를 씁니다 (수정주가 기준).")
default = ss.get("my_holdings", pd.DataFrame({"종목": [""] * 3, "진입일": [""] * 3, "진입가": [None] * 3}))
ed = st.data_editor(default, num_rows="dynamic", width="stretch", key="hold_editor",
                    column_config={"진입가": st.column_config.NumberColumn(format="%.0f")})
if st.button("보유 종목 판정"):
    h = ed[ed["종목"].astype(str).str.strip() != ""]
    ss["my_holdings"] = ed
    ss["hold_check"] = check_holdings(fs, spec, h) if len(h) else pd.DataFrame()
hc = ss.get("hold_check")
if hc is not None and len(hc):
    show(hc, "")
    n_sell = int((hc.get("판정") == "매도").sum()) if "판정" in hc else 0
    st.caption(f"매도 판정 {n_sell}종목. 추적 손절선은 진입일 이후 최고 종가 기준이며, 진입 직후 며칠은 백테스트와 조금 다를 수 있습니다.")
