"""Price Pattern Lab — 홈."""
import ppl._hotreload as _hr; _hr.refresh()   # 서버가 바뀐 모듈을 못 읽는 경우 대비 (맨 위 유지)
import streamlit as st
from ppl.ui import sidebar_dataset, init_state
from ppl.strategy import GATES, TRIGGERS, EXITS, RANK_FACTORS

st.set_page_config(page_title="Price Pattern Lab", page_icon="📈", layout="wide")
init_state()
fs = sidebar_dataset()

st.title("📈 Price Pattern Lab")
st.caption("가격·거래대금 기반 주가 패턴 퀀트 모델을 블록으로 조립하고, 백테스트하고, 과최적화를 경계하며 파라미터를 탐색하는 연구용 대시보드")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown("""
#### 작업 순서
1. **데이터** — 데이터셋을 확인합니다. 실데이터가 없으면 샘플 데이터로 먼저 둘러볼 수 있습니다.
2. **전략 백테스트** — 프리셋(v3·모델2·Jarvis v2·역추세 개선 등)을 불러오거나 블록을 켜고 끄며 전략을 만들고 바로 백테스트합니다.
3. **파라미터 최적화** — 켜진 블록의 파라미터 중 1~3개를 골라 그리드/랜덤 탐색을 합니다.
   선택은 **표본 내(IS)** 성과로만 하고, **표본 외(OOS)**·워크포워드·Deflated Sharpe로 확인합니다.
4. **실험 비교** — 저장한 실행들의 누적수익과 스펙 차이를 나란히 봅니다.
5. **테마·섹터** — 직접 정한 테마(종목 묶음)를 입력해 테마별 강도와 종목 현황을 봅니다.

#### 원칙
- 신호는 t일 종가, 체결은 t+1일 (시가 또는 HLC3). 룩어헤드 없음.
- 상장폐지 종목이 포함된 데이터로만 절대 성과를 판단합니다 (생존편향).
- 최적값 하나보다 **주변 파라미터도 좋은 평탄한 구간**을 고릅니다.
""")
with c2:
    st.markdown("#### 사용 가능한 블록")
    st.markdown(f"- 관문(Gate) **{len(GATES)}종** · 트리거 **{len(TRIGGERS)}종**\n"
                f"- 순위 요인 **{len(RANK_FACTORS)}종** · 청산 **{len(EXITS)}종**")
    st.markdown("새 로직은 `ppl/strategy.py`의 카탈로그(GATES·TRIGGERS·RANK_FACTORS·EXITS)에 "
                "함수 하나와 메타데이터를 추가하면 화면과 최적화기에 자동으로 나타납니다.")
    if fs is not None:
        s = fs.ds.summary()
        st.markdown("#### 현재 데이터셋")
        st.write({k: v for k, v in s.items() if k in ("기간", "종목 수", "시장별 종목 수", "시가 자료")})
