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
st.caption("직접 정한 테마(종목 묶음)로 테마별 강도와 종목 현황을 봅니다. 시가총액 1,000억 원 미만인 날은 어느 테마에도 넣지 않습니다(날마다 적용). "
           "지금 단계는 **검증 전 지표 모음**입니다 — "
           "주도 테마 점수·순위 규칙은 과거 데이터 검증 뒤 확정합니다. 규칙의 기계적 출력이며 투자 권유가 아닙니다.")

meta = fs.ds.meta
if "themes_df" not in ss:
    ss["themes_df"] = T.load(ss["data_dir"])
    ss["themes_src"] = T.REMOTE.get("source")
th = ss["themes_df"]
for _c in T.COLS:                      # 예전 형식(날짜 열 없음)으로 불러온 목록 대비
    if _c not in th.columns:
        th[_c] = ""
th = ss["themes_df"] = th[T.COLS]
last = fs.C.index[-1]

src = ss.get("themes_src") or "없음"
st.markdown(f"**데이터 기준일 {last.date()}** · 테마 {th['테마'].nunique()}개 · {len(th)}행 · 불러온 곳: {src}")
if T.REMOTE.get("error"):
    st.warning(f"저장소에서 테마를 읽지 못했습니다: {T.REMOTE['error']}")

tab_now, tab_st, tab_mem, tab_in = st.tabs(["🏆 지금 강한 테마·주도주", "📊 테마 현황", "📋 테마별 종목", "✏️ 테마 입력"])

# ------------------------------------------------------------------ 입력
with tab_in:
    st.markdown("##### 종목 추가")
    capn = T.current_cap(fs)
    opts = sorted(f"{n} ({c.lstrip('A')})" for c, n in meta["name"].items()
                  if c in fs.C.columns and pd.notna(fs.C[c].iloc[-1]) and capn.get(c, 0) >= T.MIN_CAP)
    code_of = {f"{n} ({c.lstrip('A')})": c for c, n in meta["name"].items()}
    c = st.columns([2, 4, 1.4, 1.6, 1])
    exist = sorted(th["테마"].unique())
    pick = c[0].selectbox("테마", ["＋ 새 테마"] + exist, key="th_pick")
    name = c[0].text_input("새 테마 이름", key="th_new") if pick == "＋ 새 테마" else pick
    picks = c[1].multiselect("종목 (이름이나 코드로 검색, 여러 개 선택)", opts, key="th_stocks",
                             help=f"지금 거래 중이고 시가총액 {T.MIN_CAP:,}억 원 이상인 종목만 보입니다. 상장폐지 종목은 아래 표나 파일로 넣으세요.")
    since = c[2].date_input("편입일 (선택)", value=None, key="th_since", help="비우면 처음부터 그 테마로 봅니다.")
    memo = c[3].text_input("비고 (선택)", key="th_memo", placeholder="예: 대장주, 소부장")
    if c[4].button("추가", width="stretch", disabled=not (name and picks)):
        add = pd.DataFrame({"테마": name.strip(), "종목코드": [code_of[p] for p in picks], "종목명": "",
                            "편입일": since.isoformat() if since else "", "제외일": "", "비고": memo})
        ss["themes_df"], warn = T.normalize(pd.concat([th, add], ignore_index=True), meta)
        ss["th_ver"] = ss.get("th_ver", 0) + 1
        for w in warn:
            st.warning(w)
        st.rerun()

    with st.expander("🔀 테마 옮기기 · 빼기 (이력 남김)"):
        st.caption("기존 행에 제외일을 적고, 옮길 테마에 같은 날짜를 편입일로 새 행을 만듭니다. 과거는 그때의 구성으로 계산됩니다.")
        live = th[th["제외일"] == ""]
        lab = {i: f"{r.종목명} ({r.종목코드.lstrip('A')}) · {r.테마}" for i, r in live.iterrows()}
        c = st.columns([3, 2, 1.5, 1])
        mv = c[0].multiselect("옮길 종목 (지금 소속 행)", list(lab), format_func=lab.get, key="th_mv")
        to = c[1].selectbox("옮길 테마", ["(빼기만)"] + sorted(th["테마"].unique()) + ["＋ 새 테마"], key="th_to")
        to_name = c[1].text_input("새 테마 이름", key="th_to_new") if to == "＋ 새 테마" else to
        when = c[2].date_input("날짜", value=(last + pd.offsets.BDay(1)).date(), key="th_when",
                               help="이 날부터 새 테마 소속 (기존 테마는 이 날부터 제외)")
        if c[3].button("적용", width="stretch", disabled=not (mv and to_name)):
            df = th.copy(); w = when.isoformat(); new = []
            for i in mv:
                df.loc[i, "제외일"] = w
                if to_name != "(빼기만)":
                    r = df.loc[i].copy(); r["테마"], r["편입일"], r["제외일"] = to_name.strip(), w, ""; new.append(r)
            ss["themes_df"], warn = T.normalize(pd.concat([df, pd.DataFrame(new)], ignore_index=True), meta)
            ss["th_ver"] = ss.get("th_ver", 0) + 1
            for x in warn:
                st.warning(x)
            st.rerun()

    st.markdown("##### 전체 목록 (표에서 바로 고치거나 행 추가·삭제 가능)")
    small = [r.종목명 for r in th.itertuples() if r.제외일 == "" and r.종목코드 in capn.index and not (capn.get(r.종목코드, 0) >= T.MIN_CAP)]
    if small:
        st.info(f"지금 시가총액 {T.MIN_CAP:,}억 원 미만이라 계산에서 빠지는 종목 {len(set(small))}개: " + ", ".join(sorted(set(small))[:15])
                + (" …" if len(set(small)) > 15 else "") + " (1,000억을 넘는 날부터 다시 들어갑니다)")
    ed = st.data_editor(th, num_rows="dynamic", width="stretch", hide_index=True, key=f"th_editor_{ss.get('th_ver', 0)}",
                        column_config={"종목코드": st.column_config.TextColumn(help="6자리 코드 (A 접두어는 없어도 됨). 비워 두고 종목명만 써도 찾습니다."),
                                       "종목명": st.column_config.TextColumn(help="저장할 때 데이터의 종목명으로 다시 채웁니다."),
                                       "편입일": st.column_config.TextColumn(help="YYYY-MM-DD. 이 날부터 소속. 비우면 처음부터."),
                                       "제외일": st.column_config.TextColumn(help="YYYY-MM-DD. 이 날부터 소속 아님. 비우면 지금까지.")})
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
        st.caption("열: **테마, 종목코드, 종목명, 편입일, 제외일, 비고** (종목코드나 종목명 중 하나만 있어도 되고, 날짜는 비워도 됩니다). "
                   "한 종목을 여러 테마에 넣어도 됩니다. "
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
        tmpl = pd.DataFrame({"테마": ["반도체", "반도체", "조선", "ESS"], "종목코드": ["005930", "000660", "009540", "373220"],
                             "종목명": ["삼성전자", "SK하이닉스", "HD한국조선해양", "LG에너지솔루션"],
                             "편입일": ["", "", "", "2024-01-02"], "제외일": ["", "", "", ""], "비고": ["", "대장주", "", "예: 2차전지에서 이동"]})
        c[1].download_button("빈 양식 내려받기", tmpl.to_csv(index=False).encode("utf-8-sig"), "themes_template.csv", "text/csv", width="stretch")

# ------------------------------------------------------------------ 현황
PCT = {k: "{:+.1%}" for k in ["5일", "20일", "60일", "시장 대비 20일", "시장 대비 60일", "거래대금 비중 변화", "52주 고가 대비",
                               "테마지수 52주 고가 대비", "테마지수 60일 고점 대비", "60일 고점 대비", "테마 대비 20일"]}
PCT.update({"50일선 위 비율": "{:.0%}", "52주 고가 95%+ 비율": "{:.0%}", "거래대금 비중(20일)": "{:.2%}", "종가": "{:,.0f}",
            "20일 평균 거래대금(억)": "{:,.0f}", "시가총액(억)": "{:,.0f}"})
if len(th):
    stt, mem = T.status(fs, th)
else:
    stt, mem = pd.DataFrame(), pd.DataFrame()
with tab_now:
    st.markdown("##### 지금 시장 국면")
    regs = {k: T.regime(fs.ds.index[k]) for k in ("KOSPI", "KOSDAQ") if k in fs.ds.index.columns}
    NM = {"KOSPI": "코스피200", "KOSDAQ": "코스닥150"}
    LB = {"정상": "🟢 정상", "조정": "🟡 조정", "하락장": "🔴 하락장", "반등초기": "🟠 반등 확인 초기", "반등지속": "🔵 반등 확인 후"}
    cols = st.columns(len(regs) + 1)
    for col, (k, r) in zip(cols, regs.items()):
        extra = (f" · 확인 {r['confirm'].date()} (+{r['days']}일) · 저점 대비 {r['from_trough']:+.1%}" if r["state"].startswith("반등") else "")
        col.metric(NM[k], LB[r["state"]], f"고점 대비 {r['dd']:+.1%}", delta_color="off")
        col.caption(extra.strip(" ·") or (f"마지막 반등 확인 {r['events'][-1][0].date()}" if r["events"] else ""))
    base = cols[-1].radio("국면 기준", list(regs), format_func=NM.get, key="th_reg_base", horizontal=True,
                          help="테마가 두 시장에 걸쳐 있어 기준 지수를 고릅니다. 기본은 코스피200.")
    rg = regs[base]
    head, why = T.REGIME_TEXT[rg["state"]]
    st.info(f"**{NM[base]} {LB[rg['state']]} → {head}**  \n{why}")
    if not len(stt):
        st.info("테마를 먼저 입력하세요.")
    else:
        S = T.strong_now(fs, th, stt, mem, top=5)
        use_reb = rg["state"] in ("하락장", "반등초기")
        use_lead = rg["state"] != "하락장"
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(("✅ " if use_lead else "") + "**주도 테마 — 52주 고가 근접** (3개월 주도 후보)")
            st.dataframe(S["lead"][["테마", "종목 수", "52주 고가 95%+ 비율", "테마지수 52주 고가 대비", "20일", "시장 대비 60일"]]
                         .style.format({k: v for k, v in PCT.items()}, na_rep="–"), width="stretch", hide_index=True)
            st.markdown("주도주 — 주도 테마 안, 52주 고가에 가까운 순")
            st.dataframe(S["lead_stocks"][["테마", "종목명", "시장", "종가", "52주 고가 대비", "테마 대비 20일", "시장 대비 60일", "시가총액(억)"]].head(20)
                         .style.format({k: v for k, v in PCT.items()}, na_rep="–"), width="stretch", hide_index=True)
        with c2:
            st.markdown(("✅ " if use_reb else "") + "**반등 후보 테마 — 60일 고점 대비 낙폭 과대** (4주 단기)")
            st.dataframe(S["rebound"][["테마", "종목 수", "테마지수 60일 고점 대비", "5일", "20일", "테마지수 52주 고가 대비"]]
                         .style.format({k: v for k, v in PCT.items()}, na_rep="–"), width="stretch", hide_index=True)
            st.markdown("반등 후보 종목 — 반등 후보 테마 안, 60일 고점 대비 많이 빠진 순")
            st.dataframe(S["rebound_stocks"][["테마", "종목명", "시장", "종가", "60일 고점 대비", "5일", "20일", "시가총액(억)"]].head(20)
                         .style.format({k: v for k, v in PCT.items()}, na_rep="–"), width="stretch", hide_index=True)
        st.caption("✅ = 지금 국면에서 과거 검증상 맞았던 쪽. 하락장에서는 주도주 신호(52주 고가 근접·상대강도)가 반대로 작동했고, "
                   "반등 확인 후 1개월은 낙폭 과대 쪽, 1~3개월은 52주 고가 근접 쪽이 앞섰습니다 (2017~2026, 반등 확인 31회·하락장 124주). "
                   "효과 크기는 작고 표본이 적어 참고용입니다. 52주 고가 95%+ 비율이 모든 테마에서 낮으면(하락장) 주도 테마 순위의 의미도 약합니다.")
        st.markdown("##### 전 종목 기준 — 52주 고가에 가장 가까운 종목 (테마 소속과 무관, 시총 1,000억+·거래대금 5억+ 보통주)")
        only_new = st.toggle("아직 테마에 넣지 않은 종목(미분류)만 보기", False, key="th_ml_new")
        ml = T.market_leaders(fs, th, n=200 if only_new else 30)
        if only_new:
            ml = ml[ml["내 테마"].str.startswith("—")].head(30)
        st.dataframe(ml.drop(columns=["종목코드"]).style.format({k: v for k, v in PCT.items() if k in ml}, na_rep="–"), width="stretch", hide_index=True)
        st.caption("'내 테마' 칸에 테마 이름이 있으면 이미 넣어 둔 종목이고, '— (미분류)'는 아직 어느 테마에도 없는 종목입니다. "
                   "미분류 종목이 여럿 모이면 새 테마 후보로 볼 수 있습니다.")

with tab_st:
    if not len(stt):
        st.info("테마를 먼저 입력하세요." if not len(th) else
                f"지금 소속 종목이 있는 테마가 없습니다 (시가총액 {T.MIN_CAP:,}억 미만·편입 기간 밖). '테마별 종목'에서 이유를 볼 수 있습니다.")
    else:
        st.dataframe(stt.style.format({k: v for k, v in PCT.items() if k in stt}, na_rep="–"), width="stretch", hide_index=True)
        st.caption("테마 수익률은 구성 종목 동일가중. '시장 대비'는 각 종목의 소속 시장 지수(코스피200·코스닥150) 대비 초과수익 평균. "
                   "'거래대금 비중 변화'는 시장 전체 거래대금 중 테마 비중이 120일 평균 대비 얼마나 늘었는지 (자금 유입). "
                   "시장 대비 20일 순으로 정렬. 지금 테마 구성으로 과거를 계산하므로, 백테스트에 쓰면 사후 편입 편향이 생깁니다.")
        pick = st.multiselect("테마 지수 비교 (최근 1년, 동일가중)", list(stt["테마"]), default=list(stt["테마"][:5]), key="th_chart")
        if pick:
            ix = pd.DataFrame({t: T.theme_index(fs, th[th["테마"] == t]) for t in pick}).iloc[-250:]
            st.line_chart(ix / ix.iloc[0] - 1, height=320)
with tab_mem:
    if not len(mem):
        st.info("테마를 먼저 입력하세요.")
    else:
        order = list(stt["테마"]) if len(stt) else []
        sel = st.selectbox("테마", order + sorted(set(mem["테마"]) - set(order)), key="th_mem_pick")
        g = mem[mem["테마"] == sel]
        allx = st.toggle("소속이 아닌 종목도 보기 (시총 미만·편입 전·제외일 지남 등)", False, key="th_all")
        g = (g if allx else g[g["상태"] == "소속"])
        g = g.assign(_o=g["상태"] != "소속", _k=g.get("시장 대비 60일", pd.Series(index=g.index, dtype=float)))
        g = g.sort_values(["_o", "_k"], ascending=[True, False]).drop(columns=["_o", "_k"])
        if not len(g):
            st.info("지금 이 테마에 소속된 종목이 없습니다. 위 토글을 켜면 빠진 이유를 볼 수 있습니다.")
        else:
            g = g.dropna(axis=1, how="all")
            st.dataframe(g.drop(columns=["테마"]).style.format({k: v for k, v in PCT.items() if k in g}, na_rep="–"),
                         width="stretch", hide_index=True)
        out = io.BytesIO()
        with pd.ExcelWriter(out) as xw:
            stt.to_excel(xw, sheet_name="테마현황", index=False); mem.to_excel(xw, sheet_name="테마별종목", index=False)
        st.download_button("엑셀 내려받기 (현황·종목)", out.getvalue(), f"테마현황_{last.date()}.xlsx", width="content")
