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
