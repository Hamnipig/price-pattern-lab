"""실전 신호: 선택한 전략을 데이터 마지막 날까지 적용해 다음 거래일 매수·매도 목록을 만든다."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import copy
import io
import os
import re
import numpy as np
import pandas as pd
import streamlit as st
from ppl.ui import init_state, require_store, strategy_picker, set_spec, _free_memory
from ppl.live import live_orders, check_holdings, watch_dropouts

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
from ppl.krx_api import get_key, provisional_dates
prov = provisional_dates(os.path.join(ss["data_dir"], ss["dataset"]))
if prov:
    c[0].info(f"{', '.join(prov)} 자료는 **KRX OPEN API 임시 자료**입니다 (다음 기준 파일 갱신 때 정식 자료로 바뀝니다).")
if lag > 0:
    hint = ("KRX OPEN API는 전날 자료를 보통 다음 날 오전 8시께 올립니다." if get_key() else
            "'데이터' 페이지에서 KRX OPEN API 인증키를 넣으면 전날 자료를 다음 날 아침에 채울 수 있습니다.")
    c[0].warning(f"기준일 이후 평일 {lag}일 치 자료가 없습니다. 공개 데이터(marcap)는 보통 하루 이틀 늦게 올라옵니다. {hint} "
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


def kpi(col, label, value, help=None, size="1.5rem"):
    """st.metric은 칸이 좁으면 값 뒤를 '…'로 자르므로, 줄바꿈되는 지표 카드로 대신 표시."""
    lines = value if isinstance(value, (list, tuple)) else [value]
    col.markdown(
        f"<div style='font-size:0.875rem;line-height:1.5;opacity:0.75;word-break:keep-all'>{label}</div>"
        + "".join(f"<div style='font-size:{size};line-height:1.3;white-space:normal;word-break:keep-all'>{v}</div>"
                  for v in lines),
        unsafe_allow_html=True, help=help)


def _parse_won(txt) -> int:
    """'1,000,000,000' · '10억' · '10억 5,000만' · '5000만' 모두 원 단위 정수로."""
    t = str(txt).replace(",", "").replace(" ", "").replace("원", "")
    if not t:
        return 0
    total, rest = 0.0, t
    for unit, mult in (("조", 1e12), ("억", 1e8), ("만", 1e4)):
        if unit in rest:
            head, rest = rest.split(unit, 1)
            total += float(re.sub(r"[^\d.]", "", head) or 0) * mult
    total += float(re.sub(r"[^\d.]", "", rest) or 0)
    return int(round(total))


def _fmt_acct():
    ss["live_acct_txt"] = f"{_parse_won(ss.get('live_acct_txt', '')):,}"


if "live_acct_txt" not in ss:
    ss["live_acct_txt"] = "1,000,000,000"                  # 기본 10억 원
c[0].text_input("계좌 금액 (원, 주문 금액·수량 계산용)", key="live_acct_txt", on_change=_fmt_acct,
                help="숫자만 넣어도 1,000 단위 쉼표가 자동으로 붙습니다. '10억', '5억 5,000만'처럼 써도 됩니다.")
acct = _parse_won(ss["live_acct_txt"])
c[0].caption(f"= {acct / 1e8:,.2f}억 원".replace(".00억", "억"))
kpi(c[1], "체결 기준", "다음 거래일 " + ("시가" if spec["execution"].get("price", "O") == "O" else "HLC3"))
kpi(c[2], "운용 시작일 (모델 보유 계산)", str(spec["period"]["start"]))
st.caption("모델 보유 종목은 **전략 시작일부터 규칙대로 운용했다고 가정**한 결과입니다. 실제 계좌와 다르면 아래 '내 보유 종목 점검'에 넣어 확인하세요.")

if st.button("▶ 오늘 신호 계산", type="primary"):
    with st.spinner("마지막 날까지 전략 적용 중…"):
        _out = live_orders(fs, spec, account=float(acct) or None)
        ss["live"] = {"out": _out, "name": spec["name"], "asof": last, "watch_diff": None}
    try:                                                   # 감시 목록 변동: 전 거래일 기준으로 같은 계산을 한 번 더 (신호는 캐시라 몇 초)
        with st.spinner("전 거래일 감시 목록과 비교 중…"):
            _d = int(fs.C.index.get_loc(pd.Timestamp(_out["summary"]["asof"])))
            if _d > 0:
                _prev = live_orders(fs, spec, asof=fs.C.index[_d - 1])
                _pc = list(_prev["watch"]["종목코드"]) if len(_prev["watch"]) else []
                _now = set(_out["watch"]["종목코드"]) if len(_out["watch"]) else set()
                ss["live"]["watch_diff"] = {"base": _prev["summary"]["asof"], "new": [t for t in _now if t not in set(_pc)],
                                            "drops": watch_dropouts(fs, spec, _out, _pc)}
                del _prev
    except Exception as e:                                 # 비교가 실패해도 오늘 신호는 그대로 보여준다
        st.caption(f"전 거래일 감시 목록 비교를 못 했습니다: {type(e).__name__}")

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
       "매수 금액(원)": "{:,.0f}", "매도 금액(원)": "{:,.0f}", "수량(대략)": "{:,.0f}", "순위 점수": "{:.3f}",
       "시장 대비 60일 초과": "{:+.1%}", "상대강도선 60일 고점 대비": "{:+.1%}", "RSI(2)": "{:.0f}",
       "52주 고점 대비": "{:+.1%}", "5일 수익률": "{:+.1%}", "시장 대비 5일 초과": "{:+.1%}"}


def show(df, empty_msg):
    if df is None or not len(df):
        st.info(empty_msg)
        return
    st.dataframe(df.style.format({k: v for k, v in PCT.items() if k in df}, na_rep="–"), width="stretch", hide_index=True)


m = st.columns(6)
kpi(m[0], "매수", f"{sm['n_buy']}종목")
kpi(m[1], "매도", f"{sm['n_sell']}종목")
kpi(m[2], "추가매수", f"{sm['n_add']}종목")
kpi(m[3], "보유 유지", f"{sm['n_hold'] - sm['n_sell']}종목")
kpi(m[4], "현재 노출 → 주문 후", f"{sm['gross']:.0%} → {sm['gross_after']:.0%}", help=f"노출 한도 {sm['gross_cap']:.0%}")
# 시장 국면: 시장이 여럿이면 시장마다 한 줄씩
kpi(m[5], "시장 국면", [f"{k} <b style='color:{'#1a7f37' if v else '#cf222e'}'>{'ON' if v else 'OFF'}</b>"
                        for k, v in sm["regime"].items()],
    help="OFF인 시장은 신규 매수를 하지 않습니다 (국면 필터·시장 폭 설정)", size="1.15rem")
st.caption(f"신호 기준 {sm['asof']} 종가 → 주문 {sm['next_day']}(다음 거래일) {sm['exec_price']} · 진입 후보 {sm['n_cand']}개 중 "
           f"슬롯·한도 안에서 {sm['n_buy']}개 선택")

if sm.get("short_next") is not None:
    _acct = _parse_won(ss.get("live_acct_txt", ""))
    _ixn = {"KOSPI": "코스피 200", "KOSDAQ": "코스닥 150"}.get(sm.get("short_index"), sm.get("short_index"))
    _now, _nx = float(sm.get("short_now") or 0), float(sm["short_next"])
    _act = "유지" if abs(_nx - _now) < 1e-9 else ("신규 숏" if _now == 0 else ("숏 청산" if _nx == 0 else "숏 크기 변경"))
    st.info(f"**지수 숏 (롱숏)** — {_ixn}: 현재 {_now:.0%} → {sm['next_day']} {_nx:.0%} (**{_act}**, 계좌 기준 약 {_acct * _nx:,.0f}원). "
            "지수 선물 또는 인버스 ETF로 실행합니다. 공모펀드는 파생상품 위험평가액 한도 안에서만 가능합니다.")

watch = o.get("watch", pd.DataFrame())
alerts = o.get("alerts", pd.DataFrame())
wd = lv.get("watch_diff")
if wd and len(watch):
    watch = watch.copy()
    watch.insert(0, "신규", np.where(watch["종목코드"].isin(wd["new"]), "🆕", ""))
_wlab = f"👀 감시 목록 ({len(watch)}" + (f" · 🆕{len(wd['new'])} · 퇴출 {len(wd['drops'])})" if wd else ")")
t1, t2, t3, t4, t5, t6, t7 = st.tabs([f"🟢 매수 ({sm['n_buy']})", f"🔴 매도 ({sm['n_sell']})", f"➕ 추가매수 ({sm['n_add']})",
                                  f"📌 보유 유지 ({sm['n_hold'] - sm['n_sell']})", f"🔎 후보 전체 ({sm['n_cand']})",
                                  _wlab, f"🔔 바닥 반등 알림 ({len(alerts)})"])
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
with t7:
    st.caption("**매수 신호가 아니라 재료 확인용 목록입니다.** 최근 5거래일 안에 ① '급락(52주 고점 대비 −40% 이하) 뒤 5일 +15%·20일 저점 대비 +20% "
               "반등과 거래대금 1.5배' ② '크게 밀린 뒤 50일선 회복' ③ '20일선 돌파·안착'(직전 20일 중 15일 이상 20일선 아래·60일선 하락 중이던 종목이 "
               "20일선을 넘어 3일 연속 위에 머물고, 20일선이 상승으로 돌아서고, 거래대금이 60일 평균의 1.2배 이상) ④ '20일선 돌파 후 추세 지속'"
               "(52주 고점 대비 −20% 이하 바닥권에서 20일선을 돌파한 뒤 5거래일 동안 매일 20일선 위·20일선 상승·돌파일보다 높은 가격·"
               "고점 근처 유지, 아직 20일선 대비 +10% 이내로 초기, 시장보다 강하고 거래대금 60일 평균의 1.2배 이상)이 나온 종목 "
               "(거래대금 10억+·시가총액 1,000억+ 보통주 전체, 전략과 무관). ③은 2017~2026 실데이터에서 이후 60일 수익률 중앙값 −7.0%, 60일 안에 −20% 이상 밀릴 확률 42%로 "
               "같은 조건 전체 종목(−4.1%, 37%)보다 나빴습니다 — 추세 전환의 '후보'로만 보고 재료와 함께 판단하세요. "
               "④는 같은 기간 1,315건, 이후 60일 수익률 중앙값 −4.1%, 60일 안에 −20% 이상 밀릴 확률 31%로 전체 종목(−4.1%, 37%)과 "
               "비슷하거나 조금 나았습니다(초과수익 근거는 아님). ③보다 덜 위험한 '돌파 뒤 추세가 이어지는 초기 종목' 목록으로 보세요.")
    st.caption("①·②의 근거: "
               "2017~2026 실데이터에서 이 알림 종목은 이후 60일 수익률 중앙값 ① −13%·② −9%, 60일 안에 −20% 이상 밀릴 확률 ① 60%·② 53%로 평균보다 나빴고, "
               "나중에 추세 확인 신호가 나도 알림 없는 종목보다 성과가 낮았습니다. 실적·수주·지분 공시 같은 재료가 확인될 때만 보세요. "
               "매수 목록의 '⚠ 60일 내 바닥 알림' 열도 같은 이유의 경고입니다. 시장 전체가 급반등한 주에는 알림이 몰리므로 "
               "'시장 대비 5일 초과'가 큰 종목(종목 고유 재료 가능성)부터 보세요.")
    if len(alerts):
        kinds = ["급락 뒤 급반등", "50일선 회복", "20일선 돌파·안착", "20일선 돌파 후 추세 지속"]
        cnt = alerts["알림"].value_counts()
        pick = st.multiselect("알림 종류", kinds, default=kinds, key="alert_kinds",
                              format_func=lambda k: f"{k} ({int(cnt.get(k, 0))})")
        alerts = alerts[alerts["알림"].isin(pick)]
    show(alerts, "최근 5거래일 안에 새 바닥 반등 알림이 없습니다.")
with t6:
    show(watch, "관문을 모두 통과하고 진입 사건만 기다리는 종목이 없습니다.")
    if len(watch):
        st.caption("유니버스·관문 조건은 모두 통과했지만 **진입 사건(트리거)이 아직 안 난** 종목입니다. 예: 'RS 리더 눌림매수'는 "
                   "RSI(2)가 기준 아래로 내려오는 날 매수 신호가 납니다. 순위 점수 상위 60개까지 표시.")
    if wd:
        drops = wd["drops"]
        st.markdown(f"**🚪 퇴출 목록** — 전 거래일({wd['base']}) 감시 목록에서 빠진 {len(drops)}종목")
        show(drops, "전 거래일 대비 빠진 종목이 없습니다.")
        st.caption("사유: '진입 신호 발생'은 눌림 신호가 나서 모델 매수·매수 후보로 넘어간 것(다음 단계), '순위 밖'은 조건은 유지하지만 상위 60개에 못 든 것, "
                   "'조건 이탈'은 켜진 관문·유니버스 조건 중 못 넘은 항목입니다. 🆕 = 전 거래일 목록에 없던 종목. "
                   "텔레그램은 마지막으로 보낸 목록과 비교하므로, 전송이 하루 빠진 날은 이 화면(전 거래일 대비)과 다를 수 있습니다.")

# 내려받기
buf = io.BytesIO()
with pd.ExcelWriter(buf, engine="openpyxl") as xw:
    pd.DataFrame([{**{k: v for k, v in sm.items() if k != "regime"}, **{f"국면_{k}": v for k, v in sm["regime"].items()},
                   "전략": lv["name"]}]).to_excel(xw, sheet_name="요약", index=False)
    for sheet, key in (("매수", "buys"), ("매도", "sells"), ("추가매수", "adds"), ("보유", "holds"), ("후보", "candidates"), ("감시", "watch"), ("바닥알림", "alerts")):
        v = watch if key == "watch" else o.get(key, pd.DataFrame())
        (v if len(v) else pd.DataFrame({"내용": ["없음"]})).to_excel(xw, sheet_name=sheet, index=False)
    if wd:
        (wd["drops"] if len(wd["drops"]) else pd.DataFrame({"내용": ["없음"]})).to_excel(xw, sheet_name="감시_퇴출", index=False)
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
