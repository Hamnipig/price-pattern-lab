"""테마·섹터: 직접 정한 테마(종목 묶음)를 입력·보관하고, 테마별 강도와 종목 현황을 본다."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import io
import pandas as pd
import streamlit as st
from ppl.ui import init_state, require_store
from ppl import themes as T

st.set_page_config(page_title="테마·섹터 · Price Pattern Lab", page_icon="🧭", layout="wide")
init_state()
fs = require_store()
ss = st.session_state
st.title("🧭 테마·섹터 — 주도 테마 모니터링")
st.caption("직접 정한 테마(종목 묶음)로 테마별 강도와 종목 현황을 봅니다. 지금 단계는 **검증 전 지표 모음**입니다 — "
           "주도 테마 점수·순위 규칙은 과거 데이터 검증 뒤 확정합니다. 규칙의 기계적 출력이며 투자 권유가 아닙니다.")

meta = fs.ds.meta
if "themes_df" not in ss:
    ss["themes_df"] = T.load(ss["data_dir"])
    ss["themes_src"] = T.REMOTE.get("source")
th = ss["themes_df"]
last = fs.C.index[-1]

src = ss.get("themes_src") or "없음"
st.markdown(f"**데이터 기준일 {last.date()}** · 테마 {th['테마'].nunique()}개 · {len(th)}행 · 불러온 곳: {src}")
if T.REMOTE.get("error"):
    st.warning(f"저장소에서 테마를 읽지 못했습니다: {T.REMOTE['error']}")

tab_in, tab_st, tab_mem = st.tabs(["✏️ 테마 입력", "📊 테마 현황", "📋 테마별 종목"])

# ------------------------------------------------------------------ 입력
with tab_in:
    st.markdown("##### 종목 추가")
    opts = sorted(f"{n} ({c.lstrip('A')})" for c, n in meta["name"].items() if c in fs.C.columns and pd.notna(fs.C[c].iloc[-1]))
    code_of = {f"{n} ({c.lstrip('A')})": c for c, n in meta["name"].items()}
    c = st.columns([2, 4, 2, 1])
    exist = sorted(th["테마"].unique())
    pick = c[0].selectbox("테마", ["＋ 새 테마"] + exist, key="th_pick")
    name = c[0].text_input("새 테마 이름", key="th_new") if pick == "＋ 새 테마" else pick
    picks = c[1].multiselect("종목 (이름이나 코드로 검색, 여러 개 선택)", opts, key="th_stocks",
                             help="현재 상장돼 거래 중인 종목만 보입니다. 상장폐지 종목은 아래 표나 파일로 넣으세요.")
    memo = c[2].text_input("비고 (선택)", key="th_memo", placeholder="예: 대장주, 소부장")
    if c[3].button("추가", width="stretch", disabled=not (name and picks)):
        add = pd.DataFrame({"테마": name.strip(), "종목코드": [code_of[p] for p in picks], "종목명": "", "비고": memo})
        ss["themes_df"], warn = T.normalize(pd.concat([th, add], ignore_index=True), meta)
        ss["th_ver"] = ss.get("th_ver", 0) + 1
        for w in warn:
            st.warning(w)
        st.rerun()

    st.markdown("##### 전체 목록 (표에서 바로 고치거나 행 추가·삭제 가능)")
    ed = st.data_editor(th, num_rows="dynamic", width="stretch", hide_index=True, key=f"th_editor_{ss.get('th_ver', 0)}",
                        column_config={"종목코드": st.column_config.TextColumn(help="6자리 코드 (A 접두어는 없어도 됨). 비워 두고 종목명만 써도 찾습니다."),
                                       "종목명": st.column_config.TextColumn(help="저장할 때 데이터의 종목명으로 다시 채웁니다.")})
    c = st.columns([1, 1, 2])
    if c[0].button("💾 테마 저장", type="primary", width="stretch"):
        df, warn = T.normalize(ed, meta)
        for w in warn:
            st.warning(w)
        ok = T.save(df, ss["data_dir"])
        ss["themes_df"] = df; ss["th_ver"] = ss.get("th_ver", 0) + 1
        if ok:
            st.success(f"저장했습니다 — 테마 {df['테마'].nunique()}개, {len(df)}행. 비공개 저장소({T.ss.get_repo()})에 보관돼 서버가 재시작돼도 남습니다.")
        else:
            st.warning("서버 임시 파일에만 저장했습니다 (서버 재시작 때 사라짐). "
                       + (f"저장소 오류: {T.REMOTE['error']}" if T.REMOTE.get("error") else "PPL_STRATEGY_TOKEN 시크릿이 없습니다."))
    if c[1].button("↩ 저장된 상태로 되돌리기", width="stretch"):
        ss["themes_df"] = T.load(ss["data_dir"]); ss["themes_src"] = T.REMOTE.get("source")
        ss["th_ver"] = ss.get("th_ver", 0) + 1
        st.rerun()

    with st.expander("📁 파일로 한꺼번에 넣기·내려받기"):
        st.caption("열: **테마, 종목코드, 종목명, 비고** (종목코드나 종목명 중 하나만 있어도 됩니다). 한 종목을 여러 테마에 넣어도 됩니다. "
                   "CSV 또는 엑셀(첫 시트).")
        up = st.file_uploader("CSV·엑셀 파일", type=["csv", "xlsx"], key="th_up")
        mode = st.radio("넣는 방식", ["기존 목록에 더하기", "기존 목록을 바꾸기"], horizontal=True, key="th_mode")
        if up is not None and st.button("파일 반영 (저장은 위 '💾 테마 저장')"):
            raw = pd.read_excel(up, dtype=str) if up.name.endswith(".xlsx") else pd.read_csv(up, dtype=str, keep_default_na=False)
            base = th if mode.startswith("기존 목록에 더") else T.empty()
            ss["themes_df"], warn = T.normalize(pd.concat([base, raw], ignore_index=True), meta)
            ss["th_ver"] = ss.get("th_ver", 0) + 1
            for w in warn:
                st.warning(w)
            st.rerun()
        c = st.columns(2)
        c[0].download_button("현재 목록 CSV 내려받기", th.to_csv(index=False).encode("utf-8-sig"), "themes.csv", "text/csv", width="stretch")
        tmpl = pd.DataFrame({"테마": ["반도체", "반도체", "조선"], "종목코드": ["005930", "000660", "009540"],
                             "종목명": ["삼성전자", "SK하이닉스", "HD한국조선해양"], "비고": ["", "", ""]})
        c[1].download_button("빈 양식 내려받기", tmpl.to_csv(index=False).encode("utf-8-sig"), "themes_template.csv", "text/csv", width="stretch")

# ------------------------------------------------------------------ 현황
PCT = {k: "{:+.1%}" for k in ["5일", "20일", "60일", "시장 대비 20일", "시장 대비 60일", "거래대금 비중 변화", "시장 대비 60일", "52주 고가 대비"]}
PCT.update({"50일선 위 비율": "{:.0%}", "52주 고가 95%+ 비율": "{:.0%}", "거래대금 비중(20일)": "{:.2%}", "종가": "{:,.0f}", "20일 평균 거래대금(억)": "{:,.0f}"})
if len(th):
    stt, mem = T.status(fs, th)
else:
    stt, mem = pd.DataFrame(), pd.DataFrame()
with tab_st:
    if not len(stt):
        st.info("테마를 먼저 입력하세요.")
    else:
        st.dataframe(stt.style.format({k: v for k, v in PCT.items() if k in stt}, na_rep="–"), width="stretch", hide_index=True)
        st.caption("테마 수익률은 구성 종목 동일가중. '시장 대비'는 각 종목의 소속 시장 지수(코스피200·코스닥150) 대비 초과수익 평균. "
                   "'거래대금 비중 변화'는 시장 전체 거래대금 중 테마 비중이 120일 평균 대비 얼마나 늘었는지 (자금 유입). "
                   "시장 대비 20일 순으로 정렬. 지금 테마 구성으로 과거를 계산하므로, 백테스트에 쓰면 사후 편입 편향이 생깁니다.")
        pick = st.multiselect("테마 지수 비교 (최근 1년, 동일가중)", list(stt["테마"]), default=list(stt["테마"][:5]), key="th_chart")
        if pick:
            ix = pd.DataFrame({t: T.theme_index(fs, th.loc[th["테마"] == t, "종목코드"]) for t in pick}).iloc[-250:]
            st.line_chart(ix / ix.iloc[0] - 1, height=320)
with tab_mem:
    if not len(mem):
        st.info("테마를 먼저 입력하세요.")
    else:
        sel = st.selectbox("테마", list(stt["테마"]), key="th_mem_pick")
        g = mem[mem["테마"] == sel].sort_values("시장 대비 60일", ascending=False)
        st.dataframe(g.drop(columns=["테마"]).style.format({k: v for k, v in PCT.items() if k in g}, na_rep="–"), width="stretch", hide_index=True)
        out = io.BytesIO()
        with pd.ExcelWriter(out) as xw:
            stt.to_excel(xw, sheet_name="테마현황", index=False); mem.to_excel(xw, sheet_name="테마별종목", index=False)
        st.download_button("엑셀 내려받기 (현황·종목)", out.getvalue(), f"테마현황_{last.date()}.xlsx", width="content")
