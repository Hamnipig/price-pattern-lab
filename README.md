# Price Pattern Lab

**대시보드: https://price-pattern-lab-ithn8it6prjgftqejdhd88.streamlit.app/**  (Streamlit Community Cloud, `main` 브랜치에 push하면 자동 재배포)

가격·거래대금 기반 **주가 패턴 퀀트 모델**을 블록 단위로 조립하고, 한국 주식 데이터로 백테스트하고, 과최적화를 경계하면서 파라미터를 탐색하기 위한 Streamlit 대시보드입니다.

- **전략 백테스트**: 프리셋(v3 추세추종, 모델1·모델2 원문, 역추세 예시)을 불러오거나 관문·트리거·순위·청산·비중 블록을 켜고 끄며 전략을 만들고 바로 백테스트합니다.
- **파라미터 최적화**: 켜진 블록의 숫자 파라미터를 그리드/랜덤으로 탐색합니다. 선택은 **표본 내(IS)**로만 하고 **표본 외(OOS)**, **워크포워드**, **Deflated Sharpe Ratio**, **평탄도(이웃 평균)**로 확인합니다.
- **실험 비교**: 저장한 실행의 누적수익을 겹쳐 보고 두 실행의 스펙 차이를 표로 봅니다.

## 웹에서 보기 (Streamlit Community Cloud)

GitHub는 코드만 보관하므로, 화면 링크는 Streamlit Community Cloud에 배포해야 생깁니다 (무료).

1. https://share.streamlit.io 에 GitHub 계정으로 로그인 → **Create app** → *Deploy a public app from GitHub*
2. Repository `Hamnipig/price-pattern-lab`, Branch `main`, Main file path `app.py` → **Deploy**
3. 몇 분 뒤 `https://<이름>.streamlit.app` 링크가 생깁니다. 저장소가 Private이면 앱도 기본으로 본인만 볼 수 있고, Settings → Sharing에서 볼 사람을 초대합니다.

**데이터는 올릴 필요가 없습니다.** 앱이 처음 열릴 때(그리고 12시간 미접속으로 잠들었다 깨어날 때) 공개 저장소 marcap에서
KOSPI+KOSDAQ 상장폐지 포함 데이터셋(`krx_marcap`)을 스스로 받아 만듭니다 (약 1분). '데이터' 페이지의 갱신 버튼은 올해 파일만 새로 받습니다.
지수는 시가총액 가중 대용지수(가격지수, 배당 미포함)입니다.

**저메모리 모드:** 메모리 한도가 4GB 미만인 서버(예: Streamlit Community Cloud)에서는 자동으로 계산 지표와 거래대금을 float32로 저장합니다.
같은 흐름(자동 생성 + 백테스트 + 25조합 탐색)의 최대 메모리가 약 1.7GB입니다. 경계 사례 몇 건의 판정이 바뀌어 PC 결과와 연 수익률이
±0.2%p 정도 다를 수 있습니다 (예: v3 KOSPI+시장 폭 11.8% → 12.0%). `PPL_LOWMEM=1/0`으로 강제할 수 있습니다.
이 정도 차이는 숫자 정밀도만으로도 생기므로, 전략 비교에서 이보다 작은 차이는 의미 있게 보지 마세요.
DataGuide 데이터는 외부 서버에 올리지 말고 PC에서(`streamlit run app.py` → http://localhost:8501) 쓰는 것을 권합니다.

## 빠른 시작 (로컬)

```bash
pip install -r requirements.txt
python scripts/make_sample_data.py        # 실데이터 없이 둘러보기용 합성 데이터 → data/sample
streamlit run app.py
```

### 실데이터 연결 (DataGuide 엑셀)

원자료는 저장소에 커밋하지 않습니다 (`data/`는 `.gitignore`). 로컬에서 변환하세요.

```bash
# KOSPI 상장폐지 포함 (시트: 종가·고가·저가·거래대금[·시가·업종명])
python scripts/convert_dataguide.py \
  --kospi 코스피_상폐포함_raw_20261111_1.xlsx 코스피_상폐포함_raw_20261111_2.xlsx 코스피_상폐포함_raw_20261111_3.xlsx \
  --index 코스피_코스닥_지수_work.xlsx --name kospi_delisted

# 시장 혼합 표본 (KRX300 등): KOSPI 코드 목록으로 시장 구분
python scripts/convert_dataguide.py --krx300 krx300_팩터_raw_1.xlsx --index 코스피_코스닥_지수_work.xlsx \
  --kospi-codes data/kospi_delisted/meta.parquet --name krx300
```

### 실데이터 연결 (marcap 공개 데이터 · 로그인 불필요 · 권장)

[FinanceData/marcap](https://github.com/FinanceData/marcap)은 KRX 전 종목 일별 시세를 매일 쌓는 공개 저장소입니다.
날짜마다 그날 상장 종목이 모두 들어 있어 **상장폐지 종목이 포함**되고, 소속부 정보로 **관리종목·투자주의환기 지정**도 알 수 있습니다.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/FinanceData/marcap.git marcap
cd marcap && git sparse-checkout set --no-cone "/data/marcap-201[5-9].parquet" "/data/marcap-202*.parquet" && cd ..
python scripts/collect_marcap.py --marcap-dir marcap/data --markets KOSPI KOSDAQ --name krx_marcap \
    --index-from data/kospi_delisted --validate-with data/kospi_delisted
# 갱신: cd marcap && git pull && cd .. 후 위 명령 재실행
```

- 수정주가는 아래 KRX 수집기와 같은 '등락률 기반' 방식입니다. DataGuide KOSPI 수정주가와 대조한 결과(882종목, 약 210만 종목-일),
  일간 수익률 차이가 0.5%를 넘는 경우가 0.0007%였습니다.
- `--index-from`을 주면 그 데이터셋의 지수(KOSPI200·KOSDAQ150·KOSPI200 TR)를 쓰고, 그 이후 날짜는 marcap 시가총액 가중 수익률로 이어 붙입니다.
  주지 않으면 시가총액 가중 대용지수(배당 미포함)를 씁니다.
- 스팩은 **스팩이던 날만** 비웁니다. 스팩 합병으로 상장한 기업(같은 코드를 이어 씀, 2015-12 이후 109종목)은 합병 뒤 기간이 남습니다. 관리종목·투자주의환기 지정일은 `admin.parquet`로 저장되어 유니버스에서 빠집니다(설정에서 끌 수 있음).
- 대용 지수는 **그날 소속 시장** 기준 전일 시가총액 가중 가격지수입니다. 실제 지수와 비교: 코스피 2015-12-30→2025-12-30 +116.6% (실제 +114.9%: 1,961.31→4,214.17), 2025년 +75.8% (실제 +75.6%), 코스닥 2025년 +37.4% (실제 +36.5%: 678.19→925.47). 우선주·리츠 등이 포함되어 조금 다릅니다.
- 벤치마크: `--index-from`으로 DataGuide 지수를 붙이면 BENCH = 코스피200 TR(배당 재투자), 국면 지수 = 코스피200·코스닥150이고 그 이후 날짜는 대용 지수 수익률로 이어 붙입니다. 웹은 붙일 지수가 없어 BENCH = 대용 코스피(배당 미포함)입니다.

### 실데이터 연결 (KRX 직접 수집 · KRX 회원 ID 필요)

프로젝트 수집 노트북은 '기준일 하루의 종목 목록'으로 과거를 받기 때문에 그 전에 상장폐지된 종목이 빠집니다.
`scripts/collect_krx.py`는 **거래일마다 그날 상장돼 있던 전 종목 시세**를 받아 이어 붙이므로 상장폐지 종목이 자연히 포함됩니다.

```bash
pip install pykrx==1.2.9 requests tzdata
# 0) 최근 5거래일로 로그인·응답 확인 (KRX Data Marketplace 본인 계정 입력)
python scripts/collect_krx.py --markets KOSDAQ --trial 5 --name kq_trial
# 1) KOSDAQ 전 기간 (2015-12-30~), 월초 업종·종목명 포함, 벤치마크(TR)는 기존 데이터셋에서
python scripts/collect_krx.py --markets KOSDAQ --sector --index-from data/kospi_delisted --name kosdaq_krx
# 2) 기존 DataGuide KOSPI에 KOSDAQ을 합친 데이터셋
python scripts/collect_krx.py --markets KOSDAQ --sector --merge-with data/kospi_delisted --name kospi_kosdaq
# 3) KOSPI도 KRX로 받아(시가 포함) DataGuide 수정주가와 대조
python scripts/collect_krx.py --markets KOSPI --sector --validate-with data/kospi_delisted --name kospi_krx
```

- **수정주가 만드는 법:** KRX 등락률은 거래소가 권리 변동(분할·병합·증자·감자)을 반영해 정한 *기준가* 대비 수익률입니다.
  `기준가 = 종가 ÷ (1+등락률)`이 직전 종가와 1% 넘게 다르면 권리 변동일로 보고 그 이전 가격을 조정합니다.
  조정한 날과 계수는 `data/<이름>/corporate_actions.csv`에 남습니다. 현금배당은 반영하지 않습니다 (가격수익률).
- **시간:** 거래일 약 2,700일 × 시장당 1회 조회. 시장당 대략 30~60분. 받은 날짜는 `krx_cache/`에 저장돼 중단 후 재실행하면 이어받습니다.
- **제외:** 스팩(그날 종목명에 '스팩' 또는 소속부 SPAC)인 날은 기본 제외 (`--keep-spac`로 포함). 우선주는 앱의 '보통주만' 옵션으로 거릅니다. KONEX는 받지 않습니다.
- **확인 권장:** `--validate-with`로 DataGuide KOSPI와 일간 수익률을 대조해 불일치 비율을 보세요.

데이터 폴더는 사이드바에서 바꾸거나 환경변수 `PPL_DATA`로 지정합니다.

### 표준 데이터셋 형식 (`data/<이름>/`)

| 파일 | 내용 | 필수 |
|---|---|---|
| `C.parquet`, `H.parquet`, `L.parquet` | 수정 종가·고가·저가 (index=날짜, columns=종목코드) | ✔ |
| `TV.parquet` | 거래대금 (**억원**) | ✔ |
| `O.parquet` | 수정 시가 — 없으면 체결가가 (고+저+종)/3로 자동 대체 | |
| `meta.parquet` | index=종목코드, columns=`name`, `market`(`KOSPI`/`KOSDAQ`) | ✔ |
| `sector.parquet` | 업종명 (wide) — 업종 한도에 사용 | |
| `index.parquet` | `KOSPI`·`KOSDAQ`(국면 판정 지수), `BENCH`(벤치마크, TR 권장) | ✔ |
| `admin.parquet` | 관리종목·투자주의환기 지정 여부 (bool) — 유니버스에서 제외 | |
| `CAP.parquet` | 시가총액 (**억원**) — '전일 시총 상위 N' 유니버스에 사용 | |
| `MKT.parquet` | 그날 소속 시장 (1=KOSPI, 2=KOSDAQ) — 시장 이전 종목을 날짜별로 올바른 시장에 넣음 | |

DataGuide가 아닌 소스(pykrx, KRX 등)도 이 형식으로만 저장하면 그대로 씁니다. **상장폐지 종목을 포함한 데이터**로만 절대 성과를 판단하세요.

## 백테스트 규칙

- 신호·청산은 t일 종가로 판정하고 t+1일에 체결합니다 (시가 또는 HLC3). 지표는 t일까지의 정보만 씁니다 (`tests/test_engine.py::test_no_lookahead`).
- 거래대금 0인 날은 거래정지로 보고 체결을 이월합니다. 상한가 잠김(고가=저가, +29.5% 이상)은 매수 불가, 하한가 잠김은 매도 이월합니다.
- 자료가 끊긴 종목(상장폐지)은 마지막 유효 종가로 청산합니다.
- 비중은 진입 시점에 정하고 정기 리밸런싱은 하지 않습니다.
- 비용: 편도 수수료, 매도 시 거래세(2026년 기준 KOSPI·KOSDAQ 모두 0.20%), 시장별 슬리피지.
- 총 노출 한도(`max_gross`)는 **신규 매수 기준**입니다. 1을 넘기면 차입을 허용하고 음수 현금에 연 `borrow_rate`(기본 4%) 이자를 매일 부과합니다. 보유 종목은 가격에 따라 움직이므로 실제 노출은 한도를 잠시 넘을 수 있습니다.
- 시장 선택(`universe.markets`)은 `MKT.parquet`가 있으면 **그날 소속 시장** 기준입니다. 순위형 유니버스(시총·거래대금 상위 N)는 선택한 시장 안에서 t−1 값으로 매깁니다.
- Sharpe = 연환산 평균 ÷ 연환산 표준편차 (무위험수익률 0). 알파·베타는 벤치마크 일간 회귀.

## 블록 카탈로그

**관문 (GATES)**

| 키 | 이름 | 설명 | 파라미터 (기본값) |
|---|---|---|---|
| `trend` | 장기 상승 추세 | P>MA장기, MA중기>MA장기, (선택) P>MA중기 | `ma_long`=200, `ma_mid`=50, `price_above_mid`=True |
| `vol_cap` | 변동성 상한 | σn < 같은 시장 유니버스의 q분위 (극단 변동 종목 제외) | `n`=20, `q`=0.9 |
| `no_chase` | 당일 급등 추격 금지 | 당일 수익률 < max_ret | `max_ret`=0.1 |
| `ma_align` | 이동평균 정배열 | MA빠름 > MA중간 > MA느림 | `fast`=20, `mid`=60, `slow`=120 |
| `momentum` | 최근 수익률 하한 | n일 수익률 > min_ret | `n`=60, `min_ret`=0.05 |
| `near_high` | 52주 고가 근접 | P / n일 최고가 > min_ratio | `n`=252, `min_ratio`=0.85 |
| `min_price` | 최저 주가 | P ≥ min_px 원 (동전주 제외) | `min_px`=1000 |
| `uptrend_only_long` | 장기 추세 위 (역추세용) | P > MA n (상승 추세 안의 눌림만) | `n`=200 |

**진입 트리거 (TRIGGERS)**

| 키 | 이름 | 설명 | 파라미터 (기본값) |
|---|---|---|---|
| `breakout` | N일 신고가 돌파 + 거래대금 | P > 직전 n일 최고 종가, tv_lo < TV/TVMA < tv_hi | `n`=20, `tv_lo`=1.5, `tv_hi`=5.0 |
| `breakout_confirm` | 돌파 후 안착 확인 | t-1 돌파(+거래대금 급증) → t 돌파선 위 & TV ≥ 20일 평균 | `n`=20, `tv_lo`=1.5, `tv_hi`=5.0 |
| `volume_surge` | 거래대금 급증 | tv_lo < TV/TVMA < tv_hi, (선택) 양봉 | `tv_lo`=1.5, `tv_hi`=5.0, `require_up`=True |
| `ma_cross` | 이동평균 골든크로스 | MA빠름이 MA느림을 오늘 상향 돌파 | `fast`=20, `slow`=60 |
| `rsi_oversold` | RSI 과매도 (역추세) | RSI(n) < th | `n`=2, `th`=10.0 |
| `zscore_low` | 볼린저 하단 이탈 (역추세) | (P−MA n)/σ < th | `n`=20, `th`=-2.0 |
| `n_day_low` | N일 신저가 종가 (역추세) | P < 직전 n일 최저 종가 | `n`=5 |
| `none` | 트리거 없음 (관문만) | 관문 통과 상태면 매일 후보 |  |

**순위 요인 (RANK_FACTORS)**

| 키 | 이름 | 기본 기간 |
|---|---|---|
| `near_high` | 52주 고가 근접도 | 252 |
| `risk_adj_mom` | 위험조정 모멘텀 (n일) | 60 |
| `mom` | 수익률 모멘텀 (n일) | 120 |
| `low_vol` | 저변동성 (n일) | 60 |
| `tv_ratio` | 거래대금 급증도 | 20 |
| `oversold` | 과매도 깊이 (RSI 낮을수록) | 2 |
| `liquidity` | 유동성 (20일 평균 거래대금) | 20 |
| `m1_score` | 모델1 이진 점수 | 0 |

**청산 (EXITS)**

| 키 | 이름 | 설명 | 파라미터 (기본값) |
|---|---|---|---|
| `ma_break` | 이동평균 이탈 | P < MA n | `n`=50 |
| `trailing_atr` | 추적 손절 (ATR) | P < 보유 중 최고 종가 − k·ATR | `k`=2.5, `atr_n`=20 |
| `fixed_stop_atr` | 고정 손절 (ATR) | P < 진입가 − k·ATR | `k`=2.0 |
| `fixed_stop_pct` | 고정 손절 (%) | P < 진입가 × (1 − pct) | `pct`=0.08 |
| `take_profit_pct` | 목표 수익 (%) | P > 진입가 × (1 + pct) | `pct`=0.2 |
| `time_stop` | 보유 기간 상한 | 보유 거래일 ≥ days | `days`=60 |
| `ma_revert` | 평균 회귀 도달 (역추세) | P > MA n | `n`=5 |
| `rsi_above` | RSI 과열 (역추세) | RSI(n) > th | `n`=2, `th`=70.0 |
| `ma_atr_band` | MA−k·ATR 이탈 | P < MA n − k·ATR20 | `n`=20, `k`=2.0 |
| `m1_score_below` | 모델1 점수 하락 | 모델1 점수 < th | `th`=5 |

### 시장 폭 (Breadth)

전략 편집기의 **①-2 시장 폭**에서 켭니다. 정의는 프로젝트 강의자료(4강 코스피 시장 폭 연구, 시장폭 리서치 정리)를 따릅니다.

| 지표 | 정의 |
|---|---|
| 추세 폭 | (추세 상승 − 추세 하락) ÷ 판정 종목 × 100. 추세 상승 = MA빠름 > MA느림이고 두 선 모두 전일보다 상승 (기본 20/40일) |
| 순상승비율 | (상승 종목 − 하락 종목) ÷ 유효 종목 × 100, 평활 이동평균 선택 |
| N일선 위 비중 | 종가 > N일 이동평균인 종목 비율 |
| 신고가 − 신저가 | (N일 신고가 종목 − N일 신저가 종목) ÷ 유효 종목 × 100 |

- **국면 필터:** 폭이 기준 이하이면 신규 매수 중단. 기준은 그날까지 값만 쓰는 **확장 윈도우 분위수**(기본) 또는 절대 수준.
  꺼짐/켜짐 기준을 다르게 두면 히스테리시스로 휩쏘를 줄일 수 있고, '꺼지면 보유 종목도 매도'를 고를 수 있습니다.
- **노출 조절:** 폭의 확장 윈도우 분위수에 비례해 신규 매수 총 노출 한도를 0~100%로 조절합니다 (Breadth Protection).
- '데이터' 페이지에서 지표 모양, 현재 분위수, 분위수 구간별 이후 20일 지수 수익률을 볼 수 있습니다.

v3 KOSPI 전용(상장폐지 포함 KOSPI, 2016-12 ~ 2026-12)에 붙인 결과: 지수 200일선 필터에 **추세 폭 하위 20% 신규매수 중단**을 더하면
Sharpe 0.81 → 0.87, MDD −16.8% → −16.2%로 소폭 개선(표본 내·외 모두). 지수 필터 없이 시장 폭만 쓰면 MDD −30.8%로 나빠졌습니다.
7개 설정을 비교한 결과이므로 개선 폭은 다중검정을 감안해 작게 보아야 합니다.

### 강의 6·7강 추세추종 구성요소 (GPT v2 잠정 확정 사양)

| 사양 (강의 표 22) | 대시보드 설정 |
|---|---|
| 유니버스: 전일 시총300 ∩ 거래대금300(20일 평균) | ① 유니버스 `top_cap`=300, `top_tv`=300 (두 순위 모두 t−1, 교집합) |
| 모멘텀: Skip-1M 12M, Q·P 상위 40 · I 상위 60 | 관문 `rel_strength` n=252, skip=21, top=40/60 (t−1 확정) |
| 진입: 절대모멘텀 3조건 + 직전 60일 고가 돌파 | 관문 `abs_trend` (MA20>MA40, 두 선 전일 대비 상승) + 트리거 `breakout` n=60, `use_high` |
| 돌파일 상승률·거래대금 | 관문 `day_return_band` (경계: 정확히 5% = Quality, 정확히 10% = Impulse) + `tv_lo`=2, `tv_prev` (전일까지 20일 평균 대비, 정확히 2배는 미통과) |
| 청산: 당일 ATR10×3 (하향 금지) OR 추세 이탈 | `trailing_atr` k=3, atr_n=10, `ratchet` + 청산 `trend_break` |
| 체결: 익일 HLC3 · 매수 10bp · 매도 30bp · 차입 4% | HLC3, 수수료 0 · 슬리피지 0.10% · 매도세 0.20%, `borrow_rate`=0.04 |
| 진입 비중: Q 24.76% · P 19.57% · I 17.51%, 한도 200% | 비중 방식 `nav_pct`, `max_gross`=2.0 |
| 결합: 독립 3계좌 4:4:2, 연 1회 | '강건성 · 계좌 결합' 페이지 ③ |
| (7·8강) 피라미딩: 10거래일 보유 & 종가 > 직전 10일 고가 → 원 진입의 50% 1회 추가, 기본 진입 ×0.87 | ⑥의 피라미딩 + 진입 비중 배수 0.87 |

프리셋: `강의 GPT v2 · Quality / Power / Impulse`, `… Quality + 피라미딩` (모두 KOSPI, 2017-01-02 시작).
거래대금 2배의 기준(당일 포함/제외 20일 평균)은 자료에 명시되지 않아 **전일까지 20일 평균**으로 두었습니다.

### 실전 신호 페이지

- 전략을 데이터 마지막 날 종가까지 적용해 **다음 거래일 주문**을 만듭니다: 신규 매수(순위·목표 비중·한도 내 비중·참고 손절선·주문 금액/수량), 매도(사유), 피라미딩 추가매수, 보유 유지(손절선·손절까지 거리), 진입 후보 전체.
- 모델 보유 종목은 **전략 시작일부터 규칙대로 운용했다고 가정**한 결과입니다(백테스트 엔진과 같은 코드, `backtest(..., live=True)`). 과거 날짜로 계산한 주문이 백테스트의 다음 날 체결과 일치하는지 테스트합니다.
- **내 보유 종목 점검**: 실제 계좌 종목(코드·이름, 진입일, 진입가)을 넣으면 같은 청산 규칙으로 매도/보유를 판정합니다. 추적 손절선은 진입일 이후 최고 종가 기준입니다.
- 데이터 기준일을 표시하고, 공개 데이터(marcap)가 늦으면 경고합니다(보통 1~2 거래일 지연). 웹에서는 '최신 데이터 받기'로 다시 받을 수 있습니다.

### 강건성 · 계좌 결합 페이지

- **노출 맞추기**: 모든 진입 비중에 같은 배수를 곱해 평균 노출(예: 70%) 또는 P80 노출(예: 100%)을 목표에 맞춥니다. 신호는 한 번만 계산합니다.
- **노출 KPI**: 평균·P80·최대 노출, 100% 초과일 비율, 노출 환산 CAGR(= CAGR ÷ 평균 노출, 자금 효율 지표이지 실제 수익률이 아님)
- **강건성 스트레스**: 비용 상향(매수 0.3%·매도 0.5%), 가장 좋았던 해 제외(연환산), 최대 기여 1종목·상위 N종목 제외
- **독립 계좌 결합**: 전략별 NAV를 비중대로 합치고 연·분기·월 말에 재배분. 일간 수익률 상관 표시

### 새 블록 추가하기

`ppl/strategy.py`에서 카탈로그에 메타데이터를 넣고 계산 함수에 분기를 추가하면, 대시보드 편집 화면과 최적화 파라미터 목록에 자동으로 나타납니다.

```python
# 1) 메타데이터: 파라미터 = (기본값, 최소, 최대, 단계)
TRIGGERS["inside_day_break"] = dict(
    label="인사이드데이 돌파", desc="전일 고저 범위 안에 갇힌 뒤 고가 돌파",
    params=dict(lookback=(1, 1, 5, 1)))

# 2) 계산 (_trigger 함수 안에 분기 추가) — t일까지의 정보만 사용
if typ == "inside_day_break":
    inside = (fs.H.shift(1) < fs.H.shift(2)) & (fs.L.shift(1) > fs.L.shift(2))
    return inside & (C > fs.H.shift(1))
```

필요한 지표는 `ppl/features.py`의 `FeatureStore`에 캐시 메서드로 추가합니다.

## 과최적화 방지 장치

| 장치 | 위치 | 의미 |
|---|---|---|
| 표본 내/외 분리 | 기간 설정의 'IS 마지막 날' | 선택은 IS, 확인은 OOS |
| Deflated Sharpe Ratio | 최적화 결과 상단 | 시도 횟수를 감안했을 때 IS 최고 조합의 Sharpe가 진짜 0보다 클 확률 (Bailey & López de Prado, 2014). 95% 미만이면 경고 |
| 평탄도 | 최적화 표 | 격자상 이웃 조합 평균. 최고점보다 주변이 고르게 좋은 구간을 고르는 데 사용 |
| IS–OOS 순위 상관 | 'IS vs OOS' 탭 | 낮거나 음수면 IS 순위가 표본 밖에서 유지되지 않음 |
| 워크포워드 | '워크포워드' 탭 | 직전 N년 1위 조합을 다음 해에 쓰는 방식을 이어 붙인 성과 |

## 검증

```bash
pytest -q          # 샘플 데이터로 엔진·룩어헤드·최적화·각 페이지 실행 확인 (GitHub Actions에서도 실행)
```

KOSPI 상장폐지 포함 전 종목(2016-12 ~ 2026-11, HLC3 체결, 기준 비용)으로 프리셋을 돌린 결과입니다.

| 프리셋 | CAGR | Sharpe | MDD | 평균 노출 | 연간 거래 |
|---|---|---|---|---|---|
| v3 추세추종 (최종안) | 12.9% | 0.92 | −16.5% | 49% | 176 |
| 모델2 (원문) | 9.2% | 0.63 | −21.7% | 48% | 310 |
| 모델1 (원문 최종 권장안) | 7.0% | 0.49 | −32.8% | 60% | 367 |
| 역추세 예시 | −8.8% | −0.44 | −62.0% | 47% | 578 |

**KOSDAQ 검증 (marcap 상장폐지 포함 KOSPI+KOSDAQ, 2016-12 ~ 2026-12-01, 시가 체결, 관리종목 제외)**

| 설정 | CAGR | Sharpe | MDD | 표본 내 / 외 Sharpe |
|---|---|---|---|---|
| v3 KOSPI만 | 11.1% | 0.81 | −16.8% | 0.55 / 1.03 |
| v3 KOSPI+KOSDAQ (KOSDAQ ≤ 40%) | 7.9% | 0.58 | −23.2% | 0.51 / 0.65 |
| v3 KOSDAQ만 | 1.3% | 0.17 | −30.2% | 0.29 / 0.04 |
| (참고) KOSDAQ150 지수 | 3.0% | 0.26 | −59.1% | |

KOSDAQ 규칙은 국면 지수·트리거·52주 조건·관리종목·유동성 하한을 바꿔도 KOSPI 전용보다 나아지지 않았습니다.
그래서 `v3 추세추종 (KOSPI 전용)` 프리셋을 따로 두었습니다.

- 모델1·모델2 프리셋은 블록 조합으로 옮긴 **근사**입니다 (모델2 순위는 유동성, 모델1 고정손절은 진입 시점 ATR 기준).
- 역추세 예시는 **나쁜 예**로 남겼습니다. 비용 0이면 CAGR +1.8%로, 신호 우위가 왕복 비용보다 작습니다.
- 2026-12-03부터 marcap 데이터셋에 시점별 시장(`MKT`)이 들어가 v3 KOSPI 전용 수치가 조금 바뀌었습니다: CAGR 10.6% · Sharpe 0.78 · MDD −16.5% (추세 폭 하위 20% 중단을 더하면 11.6% · 0.86 · −16.2%).

**강의 GPT v2 재현 (KOSPI, 2017-01 ~ 2026-11, 평균 노출 70%로 맞춤)**

| | 강의 자료 | DataGuide 코스피 상폐 포함 | marcap (상폐 포함 + 시점별 시장) |
|---|---|---|---|
| Quality CAGR / MDD | 32.97% / −44.67% | 35.4% / −46.2% | 30.1% / −41.7% |
| Power CAGR / MDD | 29.32% / −46.50% | 28.1% / −46.0% | 18.8% / −48.5% |
| Impulse CAGR / MDD | 20.76% / −52.50% | 20.2% / −56.1% | 17.0% / −57.1% |
| 진입 수 Q / P / I | 292 / 389 / 411 | 289 / 396 / 436 | 290 / 395 / 414 |
| 모델 간 상관 | 0.69 ~ 0.77 | 0.71 ~ 0.77 | 0.71 ~ 0.77 |
| 4:4:2 연 1회 결합 CAGR / MDD | 31.1% / −37.13% | 31.2% / −39.8% | 24.3% / −40.0% |

- DataGuide 결과는 강의 수치와 거의 같아 구현이 사양을 따르고 있다고 볼 수 있습니다.
- marcap 결과가 낮은 주된 이유는 **나중에 KOSDAQ에서 KOSPI로 옮긴 9종목**(엘앤에프·포스코DX·LX세미콘 등)입니다. DataGuide 코스피 파일은 이 종목들의 KOSDAQ 시절(2015-12~)까지 KOSPI로 담고 있어, 옮길 것을 미리 아는 셈이 됩니다. 이 9종목을 빼면 DataGuide에서도 Power CAGR이 28.1% → 21.8%로 떨어지고 MDD는 marcap과 같아집니다(노출 조정 전 기준).
- 강건성(Quality, marcap): 비용 상향 26.1%, **2023년 제외 14.8%**(그해 +309%), 최대 기여 1종목(HJ중공업) 제외 24.3%, 상위 5종목 제외 9.3%로 같은 기간 벤치마크(14.7%)보다 낮아집니다. 성과가 소수 종목·한 해에 크게 기대고 있습니다.
- KOSPI+KOSDAQ로 넓히면(두 시장 합산 순위, 강의 비중 그대로) Quality 13.0% · Power 14.1% · Impulse 4.7%, MDD −50 ~ −67%로 크게 나빠집니다. 강의 표본도 코스피입니다.

## 구조

```
app.py                    홈
pages/1_데이터.py          데이터셋 요약·유니버스 크기·지수
pages/2_전략_백테스트.py    전략 편집기 + 백테스트 결과
pages/3_파라미터_최적화.py   그리드/랜덤 탐색, 지형도, IS vs OOS, 워크포워드, DSR
pages/4_실험_비교.py        저장한 실행 비교
pages/5_강건성_계좌결합.py   노출 맞추기·강건성 스트레스·독립 계좌 결합 (강의 6·7강)
pages/6_실전_신호.py        선택한 전략의 다음 거래일 매수·매도·추가매수·보유 목록, 내 보유 종목 점검, 엑셀 내려받기
ppl/data.py               데이터셋 로딩·표준 형식·합성 샘플
ppl/features.py           지표 캐시 (MA, ATR, σ, RSI, 신고가, 거래대금 비율 등)
ppl/strategy.py           블록 카탈로그·스펙·신호 생성
ppl/engine.py             일간 이벤트 백테스트 엔진
ppl/metrics.py            성과 지표·DSR
ppl/optimize.py           탐색·평탄도·워크포워드
ppl/presets.py            기본 프리셋·전략 JSON 저장/불러오기
ppl/registry.py           실험 기록 (experiments/)
ppl/analysis.py           노출 KPI·노출 맞추기·스트레스·종목 기여·계좌 결합
scripts/                  DataGuide 변환, 샘플 데이터 생성
```

전략은 `strategies/*.json`, 실험 기록은 `experiments/`에 저장됩니다. 전략 JSON은 커밋해 공유하고, 실험 기록은 로컬에 둡니다(`.gitignore`).
