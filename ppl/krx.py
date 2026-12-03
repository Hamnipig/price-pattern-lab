"""KRX 일별 전 종목 시세 → 생존편향 없는 수정주가 패널.

원리
  - KRX '전 종목 시세'(pykrx get_market_ohlcv(날짜, market))는 그날 상장돼 있던 종목을 모두 준다.
    날짜별로 받아 이어 붙이면 나중에 상장폐지된 종목도 자연히 포함된다.
  - 이 시세는 비수정 가격이다. KRX 등락률은 '기준가' 대비 수익률이고, 기준가는 액면분할·병합·
    유무상증자·감자 등을 반영해 거래소가 정한다. 따라서
        기준가_t = 종가_t / (1 + 등락률_t)
        조정계수_t = 기준가_t / 직전 종가
    가 1에서 벗어난 날을 권리 변동일로 보고, 그 이전 가격 전체에 조정계수를 곱해 수정주가를 만든다.
  - 등락률은 소수 둘째 자리(%)로 반올림돼 오므로, 1%(기본) 이상 벗어날 때만 권리 변동으로 본다.
    평상시에는 조정하지 않으므로 반올림 오차가 누적되지 않는다.
  - 현금배당은 기준가에 반영되지 않으므로 수정주가는 배당 미반영 가격수익률이다 (DataGuide 수정주가와 같은 성격).
"""
from __future__ import annotations
import numpy as np
import pandas as pd

COLS = {"시가": "O", "고가": "H", "저가": "L", "종가": "C", "거래대금": "TV", "등락률": "R", "거래량": "V"}


def normalize_code(t) -> str:
    t = str(t).strip().upper()
    t = t[1:] if t.startswith("A") and len(t) == 7 else t
    return "A" + t.zfill(6)


def snapshots_to_panels(snaps: dict) -> dict[str, pd.DataFrame]:
    """snaps: {날짜: DataFrame(index=6자리 티커, columns=시가·고가·저가·종가·거래대금·등락률[·거래량])}
    반환: 비수정 패널 O,H,L,C, 거래대금 TV(억원), 등락률 R(소수)."""
    frames = {k: {} for k in COLS.values()}
    for d, df in snaps.items():
        if df is None or len(df) == 0:
            continue
        df = df.rename(columns=COLS)
        df.index = [normalize_code(t) for t in df.index]
        df = df[~df.index.duplicated()]
        for k in COLS.values():
            if k in df:
                frames[k][pd.Timestamp(d)] = pd.to_numeric(df[k], errors="coerce")
    out = {}
    for k, cols in frames.items():
        if cols:
            out[k] = pd.DataFrame(cols).T.sort_index()
    allc = sorted(set().union(*[set(v.columns) for v in out.values()]))
    idx = out["C"].index
    out = {k: v.reindex(index=idx, columns=allc).astype("float64") for k, v in out.items()}
    C = out["C"].where(out["C"] > 0)
    out["C"] = C
    # 거래정지일: KRX는 시가·고가·저가를 0으로 준다 → 종가로 채움
    for k in ("O", "H", "L"):
        v = out[k]
        out[k] = v.where(v > 0, C).where(C.notna())
    out["TV"] = (out["TV"] / 1e8).where(C.notna())          # 원 → 억원
    out["R"] = out["R"] / 100.0
    return out


def adjust_panels(p: dict[str, pd.DataFrame], threshold: float = 0.01):
    """권리 변동일을 찾아 수정 O,H,L,C를 만든다. 반환 (수정 패널 dict, 이벤트 표)."""
    C, R = p["C"], p["R"]
    prevC = C.ffill().shift(1)
    base = C / (1 + R)
    f = base / prevC
    event = ((f - 1).abs() > threshold) & prevC.notna() & C.notna() & R.notna() & np.isfinite(f) & (f > 0)
    F = f.where(event, 1.0).fillna(1.0)
    # t일에 적용할 배수 = t일 '이후' 권리 변동 조정계수의 곱
    rev = F.iloc[::-1].cumprod().iloc[::-1]
    mult = rev.shift(-1).fillna(1.0)
    out = {k: p[k] * mult for k in ("O", "H", "L", "C")}
    out["TV"] = p["TV"]
    ev = event.stack()
    ev = ev[ev]
    log = pd.DataFrame({"date": [i[0] for i in ev.index], "code": [i[1] for i in ev.index],
                        "factor": [f.loc[i] for i in ev.index],
                        "prev_close": [prevC.loc[i] for i in ev.index],
                        "base_price": [base.loc[i] for i in ev.index]})
    return out, log


def validate_against(adjC: pd.DataFrame, refC: pd.DataFrame, tol=0.005) -> dict:
    """다른 출처의 수정 종가와 일간 수익률을 비교한다 (공통 종목·날짜)."""
    cols = adjC.columns.intersection(refC.columns)
    idx = adjC.index.intersection(refC.index)
    if len(cols) == 0 or len(idx) < 3:
        return {"공통 종목": 0}
    a = adjC.loc[idx, cols].pct_change(fill_method=None)
    b = refC.loc[idx, cols].pct_change(fill_method=None)
    d = (a - b).abs().stack().dropna()
    per = (a - b).abs().gt(tol).sum() / a.notna().sum().replace(0, np.nan)
    return {"공통 종목": len(cols), "비교 일수": int(len(d)),
            f"수익률 차이 > {tol:.1%} 비율": float((d > tol).mean()),
            "차이 중앙값": float(d.median()),
            "불일치 많은 종목(상위 10)": per.sort_values(ascending=False).head(10).round(4).to_dict()}


# ----------------------------------------------------------------------------- marcap (FinanceData/marcap)
MARCAP_COLS = {"Open": "시가", "High": "고가", "Low": "저가", "Close": "종가", "Amount": "거래대금",
               "ChangesRatio": "등락률", "Volume": "거래량"}


def long_to_panels(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """marcap 형식(행=날짜×종목) → snapshots_to_panels와 같은 비수정 패널."""
    snaps = {}
    for d, g in df.groupby("Date", sort=True):
        s = g.set_index("Code")[list(MARCAP_COLS)].rename(columns=MARCAP_COLS)
        snaps[pd.Timestamp(d)] = s[~s.index.duplicated()]
    return snapshots_to_panels(snaps)


def cap_weighted_index(df: pd.DataFrame, markets: list[str]) -> pd.Series:
    """전일 시가총액 가중 일간 수익률을 이어 붙인 지수 (시작=1000). 종합지수 대용."""
    g = df[df["Market"].isin(markets)].copy()
    cap = g.pivot_table(index="Date", columns="Code", values="Marcap", aggfunc="last")
    r = g.pivot_table(index="Date", columns="Code", values="ChangesRatio", aggfunc="last") / 100.0
    w = cap.shift(1)
    ret = (w * r).sum(axis=1, min_count=1) / w.where(r.notna()).sum(axis=1, min_count=1)
    return 1000 * (1 + ret.fillna(0)).cumprod()
