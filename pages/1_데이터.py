import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import io, os, zipfile
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ppl.ui import init_state, sidebar_dataset, ACCENT, GREY
from ppl.data import make_sample_dataset, save_dataset

st.set_page_config(page_title="데이터 · Price Pattern Lab", page_icon="📂", layout="wide")
init_state()
fs = sidebar_dataset()
st.title("📂 데이터")

if fs is None:
    st.info("데이터 폴더에 데이터셋이 없습니다.")
else:
    ds = fs.ds
    s = ds.summary()
    c = st.columns(4)
    c[0].metric("기간", s["기간"])
    c[1].metric("종목 수", f"{s['종목 수']:,}")
    c[2].metric("일평균 상장 종목", f"{s['일평균 상장 종목']:,}")
    c[3].metric("자료 중도 종료(상폐 등)", f"{s['중도 상장폐지(자료 종료) 종목']:,}")
    st.write({k: v for k, v in s.items() if k in ("시장별 종목 수", "시가 자료", "업종 자료", "지수 열")})
    if ds.O is None:
        st.warning("시가 자료가 없습니다. 체결가는 자동으로 (고+저+종)/3을 씁니다.")
    if s["중도 상장폐지(자료 종료) 종목"] == 0 and not ds.notes.get("synthetic"):
        st.warning("자료가 중간에 끊긴 종목이 없습니다. 현재 구성종목만 담은 데이터라면 생존편향으로 성과가 부풀려집니다.")

    tv_min = st.slider("유니버스 거래대금 하한(억원, 20일 평균)", 0, 500, 50, 10)
    base = (fs.tvma(20) >= tv_min) & fs.tradable
    cnt = pd.DataFrame({m: base[fs.market.index[fs.market == m]].sum(axis=1) for m in ds.markets})
    fig = go.Figure()
    for m in cnt:
        fig.add_trace(go.Scatter(x=cnt.index, y=cnt[m], name=m, stackgroup="one"))
    fig.update_layout(title=f"유니버스 종목 수 (20일 평균 거래대금 ≥ {tv_min}억원)", height=320,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    fig = go.Figure()
    for col in ds.index.columns:
        s_ = ds.index[col].dropna()
        fig.add_trace(go.Scatter(x=s_.index, y=s_ / s_.iloc[0], name=col))
    fig.update_layout(title="지수 (시작=1) — KOSPI·KOSDAQ는 국면 판정, BENCH는 벤치마크", height=320,
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("시장 폭 (Breadth) 탐색")
    from ppl.strategy import BREADTH_KINDS
    c = st.columns(5)
    kind = c[0].selectbox("지표", list(BREADTH_KINDS), format_func=lambda x: BREADTH_KINDS[x].split(":")[0])
    fast = c[1].number_input("MA 빠름 / N일선 / 기간", 5, 300, 20 if kind == "trend" else (200 if kind == "above_ma" else 252), 5)
    slow = c[2].number_input("MA 느림 (추세 폭)", 10, 300, 40, 5)
    smooth = c[3].number_input("평활(일)", 1, 60, 1, 1)
    uni = c[4].radio("집계 대상", ["all", "liquid"], format_func=lambda x: "보통주 전체" if x == "all" else f"거래대금 ≥ {tv_min}억")
    mask = (fs.tradable & fs.is_common) if uni == "all" else (base & fs.is_common)
    br = fs.breadth(kind, mask, f"page:{uni}:{tv_min}", int(fast), int(slow), int(fast), int(fast), int(smooth))
    st.caption(BREADTH_KINDS[kind])
    from plotly.subplots import make_subplots
    for m in br.columns:
        s_ = br[m].dropna()
        if s_.empty:
            continue
        idx_ = ds.index_for(m).reindex(s_.index)
        pr = s_.expanding(min_periods=252).rank(pct=True)
        f2 = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.04)
        f2.add_trace(go.Scatter(x=idx_.index, y=idx_, name=f"{m} 지수", line=dict(color=GREY)), 1, 1)
        f2.add_trace(go.Scatter(x=s_.index, y=s_, name="시장 폭(%)", line=dict(color=ACCENT), fill="tozeroy"), 2, 1)
        f2.update_layout(height=420, margin=dict(l=10, r=10, t=40, b=10), hovermode="x unified",
                         title=f"{m} · 현재 {s_.iloc[-1]:.1f}% (확장 윈도우 분위수 {pr.iloc[-1]:.0%}) · {s_.index[-1].date()}")
        st.plotly_chart(f2, width="stretch")
        fwd = idx_.shift(-20) / idx_ - 1
        tbl = pd.DataFrame({"폭 분위수": pd.cut(pr, [0, .2, .4, .6, .8, 1.0], labels=["하위20%", "20~40", "40~60", "60~80", "상위20%"]),
                            "이후 20일 지수수익률": fwd}).dropna().groupby("폭 분위수", observed=True)["이후 20일 지수수익률"].agg(["mean", "median", "count"])
        st.dataframe(tbl.style.format({"mean": "{:.2%}", "median": "{:.2%}"}), width="stretch")
        st.caption("분위수는 그날까지의 값만 쓰는 확장 윈도우(252일 이후). 이후 20일 수익률은 구간이 겹치므로 탐색용입니다.")

st.divider()
st.subheader("기준 데이터 (비공개 저장소)")
from ppl.datastore import get_repo, get_token, snapshot_info
_snap = snapshot_info(os.path.join(st.session_state["data_dir"], "krx_marcap"))
st.markdown(
    "데이터 원천은 **한국거래소 KRX OPEN API**(유가증권·코스닥 일별매매정보, KOSPI·KOSDAQ 시리즈 지수)뿐입니다. "
    "비공개 저장소의 GitHub Actions가 평일 아침마다 전날 자료를 받아 **원본 전체로 데이터셋을 다시 만들고**(상장폐지 포함, "
    "권리변동 소급 수정주가) 기준 파일로 올립니다. 웹 앱은 재시작 때와 한 시간에 한 번 새 기준 파일이 있는지 확인해 받습니다. "
    "2015-12 ~ 2026-12-01 원본은 예전 marcap 데이터와 전 항목 일치를 확인했습니다.")
cc = st.columns([1, 2])
cc[0].metric("읽기 토큰 (PPL_DATA_TOKEN)", "설정됨" if get_token() else "없음")
cc[1].markdown((f"**지금 기준 파일:** {_snap.get('tag')} · {_snap.get('start')} ~ {_snap.get('end')} · {_snap.get('n_codes')}종목"
                + (f"  \n원천: {_snap.get('source')}" if _snap.get('source') else "")
                + (f"  \n지수: {_snap.get('index')}" if _snap.get('index') else ""))
               if _snap else "지금 데이터셋은 기준 파일에서 받은 것이 아닙니다.")
if get_token():
    if st.button("비공개 저장소에서 최신 기준 파일 다시 받기 (krx_marcap)", width="stretch"):
        from ppl.marcap import ensure_web_dataset
        st.cache_resource.clear()                      # 받기 전에 기존 캐시를 비워 메모리 확보
        logs = []
        try:
            with st.spinner("기준 파일 받는 중… (약 160MB)"):
                ensure_web_dataset(st.session_state["data_dir"], refresh=True, log=logs.append)
            st.session_state["dataset"] = "krx_marcap"
            st.rerun()
        except Exception as e:
            st.error(f"실패: {type(e).__name__}: {e}")
        for m in logs:
            st.caption(m)
else:
    with st.expander("읽기 토큰 넣는 방법", expanded=True):
        st.markdown(
            f"1. GitHub → Settings → Developer settings → **Fine-grained tokens** → Generate new token\n"
            f"2. Repository access: **Only select repositories** → `{get_repo()}` 하나만\n"
            "3. Permissions → Repository permissions → **Contents: Read-only** (나머지는 그대로)\n"
            "4. Streamlit Cloud → 이 앱 ⋮ → **Settings → Secrets**에 아래 한 줄 추가 후 저장 (앱 자동 재시작)\n\n"
            "```toml\nPPL_DATA_TOKEN = \"github_pat_...\"\n```\n"
            "토큰은 저장소(GitHub 코드)에 넣지 마세요.")
st.caption("웹(Streamlit Cloud)은 오래 접속이 없으면 잠들고 저장 공간이 초기화됩니다. 다시 열면 기준 파일을 자동으로 받습니다(1분 안팎). "
           "국면 판정 지수는 KRX 코스피 200·코스닥 150, 벤치마크(BENCH)는 코스피 200 가격지수입니다. KRX OPEN API에 TR(배당 포함) 지수가 "
           "없어 벤치마크 수익률이 TR보다 연 2%p 남짓 낮고, 그만큼 연 알파가 높게 나옵니다.")

st.divider()
st.subheader("KRX OPEN API로 최근 거래일 채우기 (공식·무료)")
from ppl.krx_api import get_key, append_days, provisional_dates
_k = get_key()
_prov = provisional_dates(os.path.join(st.session_state["data_dir"], "krx_marcap"))
st.markdown(
    "한국거래소 **KRX OPEN API**(무료 인증키)는 전날 전 종목 시세(시가·고가·저가·종가·거래대금·시가총액)를 "
    "**다음 날 오전 8시께** 제공합니다. 보통은 매일 갱신되는 기준 파일에 이미 들어 있어 여기서 채울 날이 없습니다. "
    "기준 파일 갱신이 늦어졌을 때만 웹 앱이 직접 채웁니다(등락률로 수정주가를 이어 붙인 임시 자료).\n\n"
    "장 마감 직후(당일 16시~) 자료는 KRX 정보데이터시스템 로그인(KRX 회원 아이디·비밀번호)이 있어야 받을 수 있어 여기서는 쓰지 않습니다.")
cc = st.columns([1, 2])
cc[0].metric("인증키", "설정됨" if _k else "없음")
cc[1].markdown(("**임시 자료 날짜:** " + ", ".join(_prov)) if _prov else "임시로 채운 날 없음")
if _k:
    st.caption("인증키가 있으면 앱이 한 시간에 한 번 빠진 날을 자동으로 확인합니다. 바로 확인하려면 아래 버튼을 누르세요.")
    if st.button("지금 KRX OPEN API로 빠진 날 채우기", width="stretch"):
        st.cache_resource.clear()
        logs = []
        try:
            with st.spinner("KRX OPEN API 자료 받는 중…"):
                got = append_days(st.session_state["data_dir"], "krx_marcap", log=logs.append)
            st.success(f"채운 날: {', '.join(got)}" if got else "채울 날이 없습니다 (이미 최신이거나, 아직 KRX가 자료를 올리지 않음).")
        except Exception as e:
            st.error(f"실패: {type(e).__name__}: {e}")
        for m in logs:
            st.caption(m)
else:
    with st.expander("인증키 받고 넣는 방법 (5분)", expanded=True):
        st.markdown(
            "1. [KRX OPEN API](https://openapi.krx.co.kr) 회원가입·로그인 (KRX 정보데이터시스템 계정과 별개)\n"
            "2. 서비스 목록 → 주식 → **유가증권 일별매매정보**, **코스닥 일별매매정보** 각각 'API 이용신청' (승인까지 보통 1영업일)\n"
            "3. 마이페이지 → API 인증키 발급내역에서 인증키 복사\n"
            "4. Streamlit Cloud → 이 앱 ⋮ → **Settings → Secrets**에 아래 한 줄을 넣고 저장 (앱이 자동 재시작)\n\n"
            "```toml\nKRX_API_KEY = \"여기에_인증키\"\n```\n"
            "PC에서 돌릴 때는 환경변수 `KRX_API_KEY`로 넣으면 됩니다. 인증키는 저장소(GitHub)에 올리지 마세요.")

st.divider()
st.subheader("데이터셋 올리기 (웹 배포용)")
st.markdown("PC에서 `scripts/convert_dataguide.py`로 만든 데이터셋 폴더(`C.parquet`, `meta.parquet` … 이 들어 있는 폴더)를 "
            "**zip으로 압축해** 올립니다. 올린 데이터는 이 앱 서버의 임시 저장소에만 들어가며, 서버가 재시작되면 사라집니다.")
up = st.file_uploader("데이터셋 zip", type="zip")
if up is not None and st.button("이 zip을 데이터셋으로 등록"):
    with zipfile.ZipFile(io.BytesIO(up.getvalue())) as z:
        members = [m for m in z.namelist() if not m.endswith("/") and "__MACOSX" not in m]
        cfiles = [m for m in members if os.path.basename(m) == "C.parquet"]
        if not cfiles:
            st.error("zip 안에 C.parquet가 없습니다.")
        else:
            root = os.path.dirname(cfiles[0])
            name = os.path.basename(root) or os.path.splitext(up.name)[0]
            dest = os.path.join(st.session_state["data_dir"], name)
            os.makedirs(dest, exist_ok=True)
            for m in members:
                if os.path.dirname(m) == root and m.endswith(".parquet"):
                    with open(os.path.join(dest, os.path.basename(m)), "wb") as f:
                        f.write(z.read(m))
            st.cache_resource.clear()
            st.session_state["dataset"] = name
            st.success(f"'{name}' 데이터셋을 등록했습니다.")
            st.rerun()

st.divider()
st.subheader("데이터 추가 (로컬)")
st.markdown("""
**DataGuide 엑셀 변환** (상장폐지 포함 시계열 권장)
```bash
python scripts/convert_dataguide.py --kospi 코스피_상폐포함_raw_1.xlsx 코스피_상폐포함_raw_2.xlsx 코스피_상폐포함_raw_3.xlsx \\
    --index 코스피_코스닥_지수_work.xlsx --name kospi_delisted
python scripts/convert_dataguide.py --kosdaq 코스닥_상폐포함_raw_*.xlsx --index 코스피_코스닥_지수_work.xlsx --name kosdaq_delisted
```
**marcap 공개 데이터 (상장폐지 포함, 로그인 불필요 · 권장)**
```bash
python scripts/collect_marcap.py --marcap-dir marcap/data --markets KOSPI KOSDAQ --name krx_marcap --index-from data/kospi_delisted
```
**KRX 직접 수집 (상장폐지 포함, KRX 회원 ID 필요)**
```bash
python scripts/collect_krx.py --markets KOSDAQ --trial 5 --name kq_trial          # 먼저 시험
python scripts/collect_krx.py --markets KOSDAQ --sector --merge-with data/kospi_delisted --name kospi_kosdaq
```
**다른 소스**는 README의 '표준 데이터셋 형식'대로 parquet를 만들어 `data/<이름>/`에 두면 됩니다.
""")
if st.button("합성 샘플 데이터셋 만들기 (data/sample)"):
    ds_ = make_sample_dataset()
    save_dataset(ds_, st.session_state["data_dir"])
    st.success("샘플 데이터셋을 만들었습니다. 사이드바에서 'sample'을 고르세요.")
    st.rerun()
