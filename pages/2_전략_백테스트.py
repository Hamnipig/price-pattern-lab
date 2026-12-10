import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import copy, json
import pandas as pd
import plotly.express as px
import streamlit as st
from ppl.ui import (init_state, require_store, strategy_editor, strategy_picker, set_spec, metric_cards,
                    equity_chart, stats_table, pct_table)
from ppl.strategy import build_signals, spec_hash
from ppl.engine import backtest
from ppl.metrics import perf_stats, split_stats, yearly
from ppl.presets import save_strategy, merge_defaults
from ppl.registry import log_run
from ppl.analysis import contribution

st.set_page_config(page_title="전략 백테스트 · Price Pattern Lab", page_icon="🧪", layout="wide")
init_state()
fs = require_store()
ss = st.session_state
st.title("🧪 전략 백테스트")

if ss.get("_save_msg"):
    st.success(ss.pop("_save_msg"))

left, right = st.columns([5, 7], gap="large")
with left:
    strategy_picker()
    spec = strategy_editor(ss["spec"], fs.ds.markets)
    c1, c2, c3 = st.columns(3)
    run = c1.button("▶ 백테스트 실행", type="primary", width="stretch")
    if c2.button("💾 전략 저장", width="stretch"):
        before = spec["name"]
        saved = save_strategy(spec)
        from ppl.presets import REMOTE
        from ppl import strategy_store
        msg = (f"기본 프리셋과 이름이 같아 '{saved}'(으)로 저장했습니다." if spec["name"] != before else f"'{saved}' 저장했습니다.") \
            + f" 다시 쓸 때는 목록의 '[저장] {saved}'를 고르세요."
        if strategy_store.enabled() and not REMOTE["error"]:
            msg += f" 비공개 저장소({strategy_store.get_repo()})에 보관돼 서버가 재시작돼도 남습니다."
        elif strategy_store.enabled():
            msg += f" ⚠ 비공개 저장소에 올리지 못했습니다({REMOTE['error']}). 서버 재시작 때 사라질 수 있으니 JSON으로도 내려받아 두세요."
        else:
            msg += " 웹 서버가 재시작되면 사라질 수 있으니 중요한 전략은 JSON으로도 내려받아 두세요 (PPL_STRATEGY_TOKEN을 넣으면 영구 보관)."
        ss["_save_msg"] = msg
        set_spec(spec)
        st.rerun()
    c3.download_button("JSON 내려받기", json.dumps(spec, ensure_ascii=False, indent=2), f"{spec['name']}.json",
                       width="stretch")
    up = st.file_uploader("전략 JSON 올리기", type="json")
    if up is not None and st.button("올린 JSON 적용"):
        set_spec(merge_defaults(json.load(up)))
        st.rerun()

with right:
    if run:
        bar = st.progress(0.0, "신호 계산 중…")
        sig = build_signals(fs, spec)
        bar.progress(0.05, "백테스트 중…")
        res, tr = backtest(fs, sig, spec, progress=lambda p: bar.progress(0.05 + 0.95 * p, "백테스트 중…"))
        bar.empty()
        ss["last"] = {"spec": copy.deepcopy(spec), "hash": spec_hash(spec), "res": res, "tr": tr,
                      "dataset": ss["dataset"], "n_signals": int((sig.entry & sig.regime).values.sum())}
    last = ss.get("last")
    if not last:
        st.info("왼쪽에서 전략을 고르고 ▶ 백테스트 실행을 누르세요.")
        st.stop()
    if last["hash"] != spec_hash(spec) or last["dataset"] != ss["dataset"]:
        st.warning("아래 결과는 이전 설정으로 실행한 것입니다. 바뀐 설정을 반영하려면 다시 실행하세요.")
    res, tr, sp = last["res"], last["tr"], last["spec"]
    bench = fs.ds.bench
    full = perf_stats(res.nav, bench, tr, res.gross, res.attrs["turnover"])
    b = bench.reindex(res.index).ffill()
    bst = perf_stats(b / b.iloc[0])
    st.subheader(sp["name"])
    st.caption(f"{last['dataset']} · {res.index[0].date()} ~ {res.index[-1].date()} · 체결가 {res.attrs['exec_price']} · "
               f"진입 신호 {last['n_signals']:,}건 · 누적 비용 NAV의 {res.attrs['cost_paid']:.1%}"
               + (f" (차입이자 {res.attrs['borrow_paid']:.1%} 포함)" if res.attrs.get("borrow_paid", 0) >= 0.0005 else ""))
    metric_cards(full, bst)
    st.plotly_chart(equity_chart(res.nav, bench, res.gross, sp["period"].get("is_end")), width="stretch")

    if full.get("노출 환산 CAGR") is not None:
        st.caption(f"노출 KPI — 평균 {full['평균 노출']:.1%} · P80 {full['P80 노출']:.1%} · 최대 {full['최대 노출']:.1%} · "
                   f"100% 초과일 {full['100% 초과일']:.1%} · 평균노출 환산 CAGR {full['노출 환산 CAGR']:.1%} "
                   "(환산 CAGR = CAGR ÷ 평균 노출, 자금 효율 지표이지 실제 계좌 수익률이 아님)")

    if "short" in res:
        _sd = res.attrs.get("short_days", 0.0); _sp = res.attrs.get("short_pnl_year", 0.0)
        _nl = res["nav_long"]; _yrs = max((res.index[-1] - res.index[0]).days / 365.25, 1e-9)
        _cl = (_nl.iloc[-1] / _nl.iloc[0]) ** (1 / _yrs) - 1
        st.caption(f"지수 숏 — 숏 보유일 {_sd:.0%} · 숏 손익 연 {_sp:+.2%}(비용 포함) · 숏 없는 롱만의 CAGR {_cl:.1%}. "
                   "위 성과는 롱 + 지수 숏 합산입니다 (노출 그래프는 롱만).")

    t1, t2, t3, t5, t4 = st.tabs(["표본 내/외", "연도별", "거래 내역", "종목 기여", "실행 기록"])
    with t1:
        sp_st = split_stats(res, tr, bench, sp["period"].get("is_end"))
        sp_st["벤치마크(전체)"] = bst
        st.dataframe(stats_table(sp_st), width="stretch")
        st.caption("Sharpe = 연환산 평균 ÷ 연환산 표준편차 (무위험수익률 0). 알파·베타는 벤치마크 일간 회귀.")
    with t2:
        st.dataframe(pct_table(yearly(res.nav, bench, res.gross)), width="stretch")
    with t3:
        if len(tr):
            c = st.columns(3)
            c[0].plotly_chart(px.histogram(tr, x="ret", nbins=60, title="거래별 수익률").update_layout(height=280),
                              width="stretch")
            c[1].plotly_chart(px.pie(tr, names="reason", title="청산 사유").update_layout(height=280),
                              width="stretch")
            c[2].plotly_chart(px.histogram(tr, x="hold_days", nbins=50, title="보유일").update_layout(height=280),
                              width="stretch")
            cols = ["date_in", "date_out", "ticker", "name", "market", "px_in", "px_out", "ret", "ret_net", "adds", "hold_days", "reason"]
            show = tr[[c for c in cols if c in tr]]
            st.dataframe(show.sort_values("date_out", ascending=False), width="stretch", height=320)
            st.download_button("거래 내역 CSV", show.to_csv(index=False).encode("utf-8-sig"), "trades.csv")
        op = res.attrs.get("open_positions", [])
        if op:
            st.markdown("**마지막 날 보유 종목**")
            st.dataframe(pd.DataFrame(op, columns=["종목", "진입일", "진입가", "현재가"]), width="stretch")
    with t5:
        cb = contribution(tr, fs, top=20)
        if len(cb):
            st.caption("실현 손익 기준 (시작 NAV = 1). 소수 종목에 성과가 몰려 있으면 '강건성' 페이지의 상위 종목 제외 점검을 해 보세요.")
            st.dataframe(cb.style.format({"손익": "{:.3f}", "평균수익률": "{:.1%}", "손익 비중": "{:.1%}"}), width="stretch")
        else:
            st.info("청산된 거래가 없습니다.")
    with t4:
        note = st.text_input("메모 (선택)")
        if st.button("📒 이 실행을 실험 기록에 저장"):
            m = {"전체": full, **{k: v for k, v in split_stats(res, tr, bench, sp["period"].get("is_end")).items() if k != "전체"}}
            rid = log_run(sp, last["dataset"], m, res.nav, res.gross, note)
            st.success(f"저장: {rid}")
