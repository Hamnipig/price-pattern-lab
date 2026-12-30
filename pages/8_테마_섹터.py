"""테마·섹터: 직접 정한 테마(종목 묶음)를 입력·보관하고, 테마별 강도와 종목 현황을 본다."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import io
import pandas as pd
import streamlit as st
from ppl.ui import init_state, require_store
from ppl import themes as T
from ppl import theme_strats as TS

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

tab_now, tab_strat, tab_tr, tab_st, tab_mem, tab_in = st.tabs(["🏆 지금 강한 테마·주도주", "📅 테마 전략", "📈 테마 내 추세 우수주",
                                                               "📊 테마 현황", "📋 테마별 종목", "✏️ 테마 입력"])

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

# ------------------------------------------------------------------ 테마 전략 (A·B 월말 바스켓, C 꾸준한 우상향)
STRATS = {"A": TS.KINDS["A"], "B": TS.KINDS["B"], "C": "C · 꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)"}
C_NAME = "꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)"


def _theme_label(P):
    """종목코드 → 지금 소속 테마 이름들."""
    lab = {}
    for k, m in P["M"].items():
        cur = m.iloc[-1]
        for x in cur.index[cur.values]:
            lab.setdefault(x, []).append(k)
    return {x: ", ".join(v) for x, v in lab.items()}


def _nav_chart(series: dict, height=320):
    df = pd.DataFrame(series).dropna(how="all").ffill()
    st.line_chart(df / df.iloc[0], height=height)


with tab_strat:
    if not len(th):
        st.info("테마를 먼저 입력하세요.")
    else:
        key = (str(last.date()), int(pd.util.hash_pandas_object(th, index=False).sum()))
        if ss.get("ts_key") != key:
            with st.spinner("테마별 소속·지수 계산 중…"):
                ss["ts_prep"] = TS.prepare(fs, th); ss["ts_key"] = key
        P = ss["ts_prep"]
        lab = _theme_label(P)
        kind = st.radio("전략", list(STRATS), format_func=STRATS.get, key="ts_kind", horizontal=True)
        if kind in ("A", "B"):
            st.caption("**매월 마지막 거래일 종가**로 테마 지수(동일가중)가 52주 최고치에 얼마나 가까운지 순위를 매겨 상위 테마를 고르고, "
                       "다음 거래일 바스켓을 통째로 바꿉니다. "
                       + ("A는 고른 테마의 소속 종목 전부를 테마마다 같은 몫으로 나눠 담습니다." if kind == "A" else
                          "B는 고른 테마마다 종가가 52주 최고가에 가장 가까운 종목만 골라 모두 같은 비중으로 담습니다.")
                       + " 근거: Hong·Jordan·Liu(2015) 산업 52주 고가, George·Hwang(2004).")
            c = st.columns(4)
            K = c[0].number_input("상위 테마 수", 1, 6, 3, key="ts_K")
            per = c[1].number_input("테마당 종목 수 (B)", 1, 10, 5, key="ts_per", disabled=kind == "A")
            cost = c[2].number_input("편도 비용 %", 0.0, 1.0, 0.25, 0.05, key="ts_cost",
                                     help="수수료·슬리피지·매도세 절반을 합친 근사. 바뀐 비중 합계에 곱합니다.") / 100
            step = c[3].selectbox("재배분 주기", [1, 3], format_func=lambda x: "매월" if x == 1 else "3개월마다", key="ts_step")
            lr = TS.last_rebalance(P["dates"])
            cur = TS.basket_table(fs, P, lr, kind, K, per) if lr is not None else pd.DataFrame()
            nxt = TS.basket_table(fs, P, last, kind, K, per)
            fmt = {"비중 %": "{:.1f}", "종가": "{:,.0f}", "52주 고가 대비 %": "{:+.1f}", "시가총액(억)": "{:,.0f}"}
            st.markdown(f"##### 이번 달 바스켓 — {lr.date() if lr is not None else '–'} 종가 기준 (다음 거래일부터 보유)")
            if cur.empty:
                st.info("이 날은 조건(소속 3종목 이상인 테마 8개 이상)을 채우지 못해 현금입니다.")
            else:
                tops = TS.top_themes(P, lr, K)
                st.markdown("  ·  ".join(f"**{k}** (52주 고가 대비 {v - 1:+.1%})" for k, v in tops.items()))
                st.dataframe(cur.drop(columns=["종목코드"]).style.format(fmt, na_rep="–"), width="stretch", hide_index=True, height=min(38 * len(cur) + 40, 460))
            st.markdown(f"##### 다음 월말 미리보기 — 오늘({last.date()}) 종가로 다시 고르면")
            if nxt.empty:
                st.info("오늘 기준으로는 현금입니다.")
            else:
                tops2 = TS.top_themes(P, last, K)
                st.markdown("  ·  ".join(f"**{k}** ({v - 1:+.1%})" for k, v in tops2.items()))
                now_codes = set(cur["종목코드"]) if len(cur) else set()
                nxt = nxt.assign(변동=["" if x in now_codes else "🆕 신규" for x in nxt["종목코드"]])
                gone = cur[~cur["종목코드"].isin(set(nxt["종목코드"]))] if len(cur) else pd.DataFrame()
                st.dataframe(nxt.drop(columns=["종목코드"]).style.format(fmt, na_rep="–"), width="stretch", hide_index=True, height=min(38 * len(nxt) + 40, 460))
                if len(gone):
                    st.caption("지금 기준이면 빠질 종목: " + ", ".join(f"{n}({t})" for n, t in zip(gone["종목명"], gone["테마"])))
                st.caption("월말 전에는 순위가 바뀔 수 있습니다. 실제 교체는 그 달 마지막 거래일 종가 기준입니다.")

            b = TS.backtest(P, kind, K, per, cost=cost, step=step)
            S0 = TS.stats(b["r"], b["uni"])
            Sa, Sb = TS.stats(b["r"].loc[:"2021"], b["uni"]), TS.stats(b["r"].loc["2022":], b["uni"])
            Su = TS.stats(b["uni"], b["uni"])
            f_ = lambda d, k, f="{:.1f}": (f.format(d[k]) if d and pd.notna(d.get(k)) else "–")
            st.markdown("##### 백테스트 (2017-01 ~ 데이터 마지막 날)")
            m = st.columns(6)
            m[0].metric("CAGR", f_(S0, "CAGR %") + "%", "기준 " + f_(Su, "CAGR %") + "%", delta_color="off")
            m[1].metric("Sharpe", f_(S0, "Sharpe", "{:.2f}"), "기준 " + f_(Su, "Sharpe", "{:.2f}"), delta_color="off")
            m[2].metric("MDD", f_(S0, "MDD %") + "%", "기준 " + f_(Su, "MDD %") + "%", delta_color="off")
            m[3].metric("기준 대비 연 초과", f_(S0, "기준 대비 연 초과 %", "{:+.1f}") + "%p", "IR " + f_(S0, "IR", "{:.2f}"), delta_color="off")
            m[4].metric("앞 5년 / 뒤 5년 초과", f_(Sa, "기준 대비 연 초과 %", "{:+.1f}") + " / " + f_(Sb, "기준 대비 연 초과 %", "{:+.1f}") + "%p",
                        "IR " + f_(Sa, "IR", "{:.2f}") + " / " + f_(Sb, "IR", "{:.2f}"), delta_color="off")
            m[5].metric("비용", f"연 {100 * b['cost_yr']:.1f}%", f"월 평균 회전율 {b['log']['회전율'].mean():.0%}" if len(b["log"]) else "", delta_color="off")
            _nav_chart({STRATS[kind].split(" (")[0]: (1 + b["r"]).cumprod(), "기준: 테마 소속 전 종목 동일가중": (1 + b["uni"]).cumprod()})
            yr = pd.DataFrame({"전략 %": b["r"].groupby(b["r"].index.year).apply(lambda x: (1 + x).prod() - 1) * 100,
                               "기준 %": b["uni"].groupby(b["uni"].index.year).apply(lambda x: (1 + x).prod() - 1) * 100})
            yr["초과 %p"] = yr["전략 %"] - yr["기준 %"]
            st.dataframe(yr.T.style.format("{:+.1f}"), width="stretch")
            st.warning("⚠️ 지금 테마 목록은 **편입일 없이 현재 구성으로 과거를 계산**합니다. 그 사이 크게 오른 종목이 테마에 들어 있을 가능성이 커서 "
                       "절대 수익률(CAGR)은 부풀려집니다. 같은 종목 묶음 안에서 비교한 '기준 대비 초과'를 보세요. "
                       "편향 없는 KRX 업종지수 44개로 같은 규칙(52주 고가 상위 3, 월간)을 돌리면 연 초과 +9.9%·IR 0.55였습니다 — 현실적 기대치의 참고값. "
                       "시장 하락 방어 장치는 없습니다(MDD가 기준과 비슷).")
            with st.expander("월별 재배분 기록"):
                st.dataframe(b["log"].style.format({"회전율": "{:.0%}"}), width="stretch", hide_index=True)
            out = io.BytesIO()
            with pd.ExcelWriter(out) as xw:
                cur.to_excel(xw, sheet_name="이번달_바스켓", index=False)
                nxt.to_excel(xw, sheet_name="오늘기준_미리보기", index=False)
                pd.DataFrame({"전략": (1 + b["r"]).cumprod(), "기준": (1 + b["uni"]).cumprod()}).to_excel(xw, sheet_name="NAV")
                b["log"].to_excel(xw, sheet_name="재배분기록", index=False)
            st.download_button("엑셀 내려받기 (바스켓·NAV·기록)", out.getvalue(), f"테마전략{kind}_{last.date()}.xlsx", width="content")
        else:
            from ppl.presets import BUILTIN
            from ppl.live import live_orders
            st.caption("관문: 종가 > 200일선 & 50일선 > 200일선 & 종가 > 50·60일선, 최근 60일 하루 +20% 초과 급등 없음 · "
                       "순위: 추세 연속성(작은 상승이 쌓인 순) 상위 20종목, 5%씩 · 청산: 종가 < 60일선, "
                       "소속 지수(코스피200·코스닥150)가 90일선 아래면 전량 매도. 테마와 무관하게 전 종목(시총 1,000억+·거래대금 20억+)에서 고르고, "
                       "여기서는 각 종목의 내 테마를 붙여 보여 줍니다. 편집·백테스트는 '전략 백테스트', 매일 주문은 '실전 신호' 페이지.")
            if st.button("오늘 신호 계산", key="ts_c_run", type="primary") or ss.get("ts_c_key") == key:
                if ss.get("ts_c_key") != key:
                    with st.spinner("꾸준한 우상향 전략 계산 중… (10~30초)"):
                        ss["ts_c"] = live_orders(fs, BUILTIN[C_NAME]()); ss["ts_c_key"] = key
                o = ss["ts_c"]
                sm = o["summary"]
                m = st.columns(4)
                for col, mk, nm in ((m[0], "KOSPI", "코스피200"), (m[1], "KOSDAQ", "코스닥150")):
                    ix = fs.ds.index[mk]; ma = ix.rolling(90).mean()
                    on = (sm.get("regime") or {}).get(mk)
                    col.metric(nm, "🟢 매수 가능" if on else "🔴 국면 이탈 (현금)", f"90일선 대비 {ix.iloc[-1] / ma.iloc[-1] - 1:+.1%}", delta_color="off")
                m[2].metric("보유 / 매수 / 매도", f"{sm['n_hold']} / {sm['n_buy']} / {sm['n_sell']}")
                m[3].metric("주식 비중 (다음 날)", f"{sm['gross_after']:.0%}")
                for k_, title in (("buys", "내일 매수"), ("sells", "내일 매도"), ("holds", "보유 유지")):
                    d = o.get(k_)
                    if d is not None and len(d):
                        st.markdown(f"**{title}**")
                        st.dataframe(d.assign(내테마=d["종목코드"].map(lab).fillna("— (미분류)")), width="stretch", hide_index=True)
                if not (sm["n_hold"] or sm["n_buy"] or sm["n_sell"]):
                    st.info("지금은 보유·주문 없음 — 국면 이탈이거나 조건을 채운 종목이 없습니다.")
                w = o.get("watch")
                if w is not None and len(w):
                    st.markdown("**감시 목록** — 종목 조건은 통과했지만 국면·자리 때문에 못 산 종목 (순위 순, 상위 20)")
                    st.dataframe(w.head(20).assign(내테마=w["종목코드"].head(20).map(lab).fillna("— (미분류)")), width="stretch", hide_index=True)
                nav = o["res"]["nav"].loc["2017":]
                kix = fs.ds.index["KOSPI"].loc["2017":]
                _nav_chart({"C 꾸준한 우상향": nav, "코스피200": kix})
                st.caption("주의: 최대 낙폭(−27%)은 2023-04 SG증권발 CFD 폭락 때 대성홀딩스·선광·다올투자증권·하림지주를 들고 있어 생겼습니다. "
                           "작은 상승이 꾸준히 쌓인 가격 모양은 장기 시세조종 종목과 같아, 거래가 얇고 변동이 지나치게 작은 채 오르는 종목은 따로 확인하세요.")

        with st.expander("세 전략 비교 (2017~, 각 기본값)"):
            rA = TS.backtest(P, "A", 3, 5)["r"]; rB = TS.backtest(P, "B", 3, 5)["r"]
            ser = {"A 테마 로테이션": (1 + rA).cumprod(), "B 주도 테마×주도주": (1 + rB).cumprod()}
            if ss.get("ts_c_key") == key:
                ser["C 꾸준한 우상향"] = ss["ts_c"]["res"]["nav"].loc["2017":]
            else:
                st.caption("C는 위에서 C를 고르고 '오늘 신호 계산'을 누르면 함께 나옵니다.")
            _nav_chart(ser)
            mm = pd.DataFrame(ser).ffill().resample("ME").last().pct_change().dropna()
            st.markdown("월간 수익률 상관")
            st.dataframe(mm.corr().style.format("{:.2f}"), width="content")

# ------------------------------------------------------------------ 테마 안 추세 우수 종목 (주도 테마가 아니어도)
TFMT = {"추세 연속성": "{:+.2f}", "R²(90일)": "{:.2f}", "90일 추세 연율": "{:+.0%}", "52주 고가 대비": "{:+.1%}", "60일": "{:+.1%}",
        "테마 대비 60일": "{:+.1%}", "시장 대비 60일": "{:+.1%}", "200일선 대비": "{:+.1%}", "종가": "{:,.0f}", "시가총액(억)": "{:,.0f}",
        "20일 평균 거래대금(억)": "{:,.0f}", "추세 점수": "{:.0f}", "평균 추세 점수": "{:.0f}", "통과 비율": "{:.0%}",
        "테마지수 52주 고가 대비": "{:+.1%}", "테마 순위": "{:.0f}"}
with tab_tr:
    if not len(th):
        st.info("테마를 먼저 입력하세요.")
    else:
        tkey = (str(last.date()), int(pd.util.hash_pandas_object(th, index=False).sum()))
        if ss.get("tw_key") != tkey:
            with st.spinner("테마별 추세 계산 중…"):
                ss["tw"] = T.trend_within(fs, th); ss["tw_key"] = tkey
        tw, tsm = ss["tw"]
        st.caption("테마가 주도권을 잡지 못했어도 그 안에서 추세가 좋은 종목을 찾습니다. "
                   "**추세 조건**('꾸준한 우상향 보유' 전략의 종목 관문과 같음): 종가 > 200일선 · 50일선 > 200일선 · 종가 > 50일선·60일선 · "
                   "최근 60일 하루 +20% 초과 급등 없음. "
                   "**추세 점수(0~100)**: 테마 소속 전 종목 안에서 ① 추세 연속성(60일 중 상승일 비율 − 하락일 비율, 작은 상승이 쌓일수록 높음) "
                   "② 90일 직선 회귀 R²(오른 경우만) ③ 52주 고가 근접도의 백분위 평균. "
                   "'테마 순위'는 테마 지수의 52주 고가 위치 순위(테마 전략 A·B가 고르는 기준).")
        if not len(tw):
            st.info("지금 소속 종목이 있는 테마가 없습니다.")
        else:
            c = st.columns([1, 1, 2])
            K = c[0].number_input("주도 테마로 볼 상위 순위", 0, 10, 3, key="tw_K", help="이 순위 안의 테마는 아래 '주도 테마 밖' 목록에서 뺍니다. 0이면 전부 포함.")
            only = c[1].toggle("추세 조건 통과 종목만", True, key="tw_only")
            n_pass = int(tw.drop_duplicates("종목코드")["_pass"].sum())
            c[2].markdown(f"**{last.date()} 기준** · 테마 소속 {tw['종목코드'].nunique()}종목 중 추세 조건 통과 **{n_pass}종목**")
            rank = tsm.set_index("테마")["테마 순위"]
            show = tsm.assign(구분=["🏆 주도" if r <= K else "" for r in tsm["테마 순위"]])
            st.markdown("##### 테마별 요약")
            st.dataframe(show[["구분", "테마", "테마 순위", "테마지수 52주 고가 대비", "소속", "추세 통과", "통과 비율", "평균 추세 점수", "추세 우수 상위 3"]]
                         .style.format({k: v for k, v in TFMT.items() if k in show}, na_rep="–"), width="stretch", hide_index=True)
            st.markdown(f"##### 주도 테마 밖의 추세 우수주 (테마 순위 {K + 1}위 이하)")
            g = tw[tw["테마"].map(rank) > K]
            if only:
                g = g[g["_pass"]]
            if not len(g):
                st.info("해당 종목이 없습니다.")
            else:
                gg = (g.groupby("종목코드", sort=False)
                       .agg({**{k: "first" for k in g.columns if k not in ("테마", "종목코드", "테마 대비 60일")}, "테마": ", ".join, "테마 대비 60일": "max"})
                       .reset_index().sort_values(["_pass", "추세 점수"], ascending=[False, False]))
                cols_ = ["테마", "종목명", "시장", "추세 조건", "추세 점수", "추세 연속성", "R²(90일)", "90일 추세 연율", "52주 고가 대비",
                         "테마 대비 60일", "시장 대비 60일", "200일선 대비", "종가", "시가총액(억)", "20일 평균 거래대금(억)"]
                if not only:
                    cols_.insert(4, "미충족")
                st.dataframe(gg[cols_].style.format({k: v for k, v in TFMT.items() if k in cols_}, na_rep="–"),
                             width="stretch", hide_index=True, height=min(38 * len(gg) + 40, 560))
                st.caption("한 종목이 여러 테마에 있으면 테마 이름을 이어 붙이고, '테마 대비 60일'은 그중 가장 큰 값을 보입니다.")
            st.markdown("##### 테마 하나 자세히")
            sel = st.selectbox("테마", list(tsm["테마"]), key="tw_pick",
                               format_func=lambda t: f"{int(rank[t])}위 · {t} (통과 {int(tsm.set_index('테마').at[t, '추세 통과'])}/{int(tsm.set_index('테마').at[t, '소속'])})")
            one = tw[tw["테마"] == sel]
            if only:
                one = one[one["_pass"]]
            if not len(one):
                st.info("이 테마에는 지금 추세 조건을 모두 통과한 종목이 없습니다. 위 '추세 조건 통과 종목만'을 끄면 몇 개를 채웠는지와 미충족 항목을 볼 수 있습니다.")
            else:
                cols1 = ["종목명", "시장", "추세 조건", "미충족", "추세 점수", "추세 연속성", "R²(90일)", "90일 추세 연율", "52주 고가 대비",
                         "테마 대비 60일", "시장 대비 60일", "200일선 대비", "종가", "시가총액(억)", "20일 평균 거래대금(억)"]
                one = one[[k for k in cols1 if not (only and k == "미충족")]]
                st.dataframe(one.style.format({k: v for k, v in TFMT.items() if k in one}, na_rep="–"), width="stretch", hide_index=True)
            st.caption("규칙의 기계적 출력이며 투자 권유가 아닙니다. 추세 연속성이 높고 변동이 지나치게 작은 채 오르는 소형주는 "
                       "장기 시세조종 종목과 가격 모양이 같을 수 있으니(2023-04 CFD 사태) 거래대금·지분 구조를 따로 확인하세요.")
            out = io.BytesIO()
            with pd.ExcelWriter(out) as xw:
                tsm.to_excel(xw, sheet_name="테마별요약", index=False)
                tw.drop(columns="_pass").to_excel(xw, sheet_name="종목별추세", index=False)
            st.download_button("엑셀 내려받기 (요약·종목별 추세)", out.getvalue(), f"테마내_추세우수주_{last.date()}.xlsx", width="content")
