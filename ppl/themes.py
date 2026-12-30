"""사용자 정의 테마(섹터) — 입력·보관·현황 계산.

보관: 비공개 저장소(PPL_STRATEGY_REPO, 기본 Hamnipig/ppl-strategies)의 themes/themes.csv.
토큰(PPL_STRATEGY_TOKEN)이 없거나 실패하면 서버 임시 파일(data_dir/themes.csv)에만 둔다.
열: 테마, 종목코드, 종목명, 편입일, 제외일, 비고 (종목명은 저장 때 데이터셋 이름으로 채운다).
- 편입일·제외일(YYYY-MM-DD, 선택): 편입일부터 제외일 전날까지 그 테마에 속한다. 비우면 처음부터·지금까지.
  테마를 옮길 때는 기존 행에 제외일, 새 행에 편입일을 적는다 → 과거는 그때의 구성으로 계산.
- 시가총액 1,000억 원 미만인 날은 어느 테마에도 넣지 않는다 (그날 종가 시총 기준, 날마다 적용 → 지수는 다음 날부터 반영).

주의: 지금 정한 테마 구성으로 과거를 계산하면, 나중에 유명해진 종목을 미리 알고 묶은 셈이라(사후 편입)
과거 성과가 좋아 보이게 된다. 현황 모니터링은 문제없지만 백테스트 검증 때는 이 편향을 따로 다룬다.
"""
from __future__ import annotations

import base64
import io
import os
from urllib.parse import quote

import numpy as np
import pandas as pd

from . import strategy_store as ss
from .datastore import API

PATH = "themes/themes.csv"
COLS = ["테마", "종목코드", "종목명", "편입일", "제외일", "비고"]
MIN_CAP = 1000          # 억원 — 이 미만인 날은 테마에서 뺀다 (전일 시총)
REMOTE = {"error": None, "source": None}


def _url():
    return f"{API}/repos/{ss.get_repo()}/contents/{quote(PATH)}"


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLS)


def _local(data_dir):
    return os.path.join(data_dir, "themes.csv")


def _read_csv(b: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False)
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    return df[COLS]


def load(data_dir, sess=None) -> pd.DataFrame:
    """저장소 우선, 실패하면 서버 임시 파일."""
    REMOTE.update(error=None, source=None)
    if ss.enabled():
        try:
            import requests
            r = (sess or requests).get(_url(), headers=ss._h(raw=True), timeout=20)
            if r.status_code == 404:
                REMOTE["source"] = "저장소(아직 없음)"
                return empty()
            r.raise_for_status()
            REMOTE["source"] = "저장소"
            return _read_csv(r.content)
        except Exception as e:
            REMOTE["error"] = f"{type(e).__name__}: {e}"
    p = _local(data_dir)
    if os.path.isfile(p):
        REMOTE["source"] = REMOTE["source"] or "서버 임시 파일"
        return _read_csv(open(p, "rb").read())
    return empty()


def save(df: pd.DataFrame, data_dir, sess=None) -> bool:
    """서버 임시 파일에 쓰고, 토큰이 있으면 저장소에도 올린다. 저장소 반영 여부를 돌려준다."""
    df = df[COLS].copy()
    b = df.to_csv(index=False).encode("utf-8-sig")
    os.makedirs(data_dir, exist_ok=True)
    open(_local(data_dir), "wb").write(b)
    REMOTE["error"] = None
    if not ss.enabled():
        return False
    try:
        import requests
        s = sess or requests
        r = s.get(_url(), headers=ss._h(), timeout=20)
        sha = r.json().get("sha") if r.status_code == 200 else None
        body = {"message": f"테마 저장: {df['테마'].nunique()}개 테마, {len(df)}행",
                "content": base64.b64encode(b).decode()}
        if sha:
            body["sha"] = sha
        s.put(_url(), headers=ss._h(), json=body, timeout=30).raise_for_status()
        return True
    except Exception as e:
        REMOTE["error"] = f"{type(e).__name__}: {e}"
        return False


def normalize(df: pd.DataFrame, meta: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """코드 정리(6자리·A 접두어), 종목명만 있으면 코드 찾기, 이름 채우기. (정리된 표, 경고 목록)"""
    warn = []
    df = df.copy()
    for c in COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[COLS].fillna("").astype(str)
    df["테마"] = df["테마"].str.strip()
    names = meta["name"].astype(str)
    by_name = {}
    for code, nm in names.items():               # 같은 이름이 여럿이면 마지막(대개 최근 상장) 우선
        by_name[nm.strip()] = code
    codes = []
    for code, nm in zip(df["종목코드"].str.strip(), df["종목명"].str.strip()):
        c = code.upper().lstrip("A")
        if c:
            c = "A" + c.zfill(6)
        elif nm:
            c = by_name.get(nm, "")
            if not c:
                warn.append(f"종목명을 찾지 못함: {nm}")
        codes.append(c)
    df["종목코드"] = codes
    unk = [c for c in df["종목코드"] if c and c not in names.index]
    if unk:
        warn.append("데이터에 없는 종목코드: " + ", ".join(sorted(set(unk))[:20]))
    df.loc[df["종목코드"].isin(names.index), "종목명"] = df["종목코드"].map(names)
    df = df[(df["테마"] != "") & (df["종목코드"] != "")]
    for col in ("편입일", "제외일"):
        v = df[col].str.strip().str.replace(".", "-", regex=False).str.replace("/", "-", regex=False)
        d = pd.to_datetime(v.where(v != ""), errors="coerce")
        bad = (v != "") & d.isna()
        if bad.any():
            warn.append(f"{col} 형식이 잘못된 {int(bad.sum())}행은 날짜를 비웠습니다 (YYYY-MM-DD)")
        df[col] = d.dt.strftime("%Y-%m-%d").fillna("")
    inv = (df["편입일"] != "") & (df["제외일"] != "") & (df["제외일"] <= df["편입일"])
    if inv.any():
        warn.append(f"제외일이 편입일보다 빠르거나 같은 {int(inv.sum())}행: " + ", ".join(df.loc[inv, "종목명"].head(5)))
    dup = df.duplicated(["테마", "종목코드", "편입일"])
    if dup.any():
        warn.append(f"같은 테마·같은 편입일 중복 {int(dup.sum())}행 제거")
        df = df[~dup]
    return df.sort_values(["테마", "종목명", "편입일"]).reset_index(drop=True), warn


def membership(fs, rows: pd.DataFrame) -> pd.DataFrame:
    """한 테마의 행들 → 날짜×종목 소속 여부: 편입일~제외일 전날이면서 그날 종가 기준 시총 ≥ MIN_CAP.
    t일 소속은 t일 종가까지의 정보로 정해지고, 테마 지수는 t일 소속 종목의 t+1일 수익률을 쓴다."""
    idx = fs.C.index
    cols = sorted({c for c in rows["종목코드"] if c in fs.C.columns})
    m = pd.DataFrame(False, index=idx, columns=cols)
    for r in rows.itertuples(index=False):
        if r.종목코드 not in m.columns:
            continue
        on = np.ones(len(idx), bool)
        if r.편입일:
            on &= idx >= pd.Timestamp(r.편입일)
        if r.제외일:
            on &= idx < pd.Timestamp(r.제외일)
        m[r.종목코드] |= on
    if getattr(fs.ds, "CAP", None) is not None and len(cols):
        m &= (fs.ds.CAP[cols] >= MIN_CAP).reindex(idx).fillna(False).values
    return m


def current_cap(fs) -> pd.Series:
    return fs.ds.CAP.iloc[-1] if getattr(fs.ds, "CAP", None) is not None else pd.Series(dtype=float)


def _ret(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else np.nan


def theme_index(fs, rows, how="equal") -> pd.Series:
    """테마 지수(시작 1): 매일 그날 소속(편입일~제외일, 시총 1,000억+)이면서 거래된 종목의 동일가중(또는 전일 시총 가중) 수익률.
    rows: 그 테마의 행(DataFrame) 또는 종목코드 목록(기간·시총 조건 없이 전 기간)."""
    if isinstance(rows, pd.DataFrame):
        m = membership(fs, rows)
        cols = list(m.columns)
    else:
        cols = [c for c in rows if c in fs.C.columns]
        m = None
    if not cols:
        return pd.Series(dtype=float)
    R = fs.R[cols] if m is None else fs.R[cols].where(m.shift(1, fill_value=False).values)
    if how == "cap" and getattr(fs.ds, "CAP", None) is not None:
        w = fs.ds.CAP[cols].shift(1).where(R.notna())
        r = (R * w).sum(axis=1) / w.sum(axis=1)
    else:
        r = R.mean(axis=1)
    return (1 + r.fillna(0)).cumprod()


def status(fs, themes: pd.DataFrame, asof=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """테마 현황표와 종목 표. 검증 전 지표 모음(점수·순위 규칙은 검증 후 확정)."""
    C = fs.C
    d = len(C.index) - 1 if asof is None else int(C.index.get_indexer([pd.Timestamp(asof)], method="pad")[0])
    ex20, ex60 = fs.excess_ret(20).iloc[d], fs.excess_ret(60).iloc[d]
    ma50 = C.rolling(50).mean().iloc[d]
    hi = fs.ds.H.rolling(252, min_periods=60).max().iloc[d]
    c = C.iloc[d]
    tv20 = fs.tvma(20).iloc[d]
    tv_all20 = fs.TV.rolling(20).mean().iloc[d].sum()
    tv_all120 = fs.TV.rolling(120).mean().iloc[d].sum()
    tv120 = fs.TV.rolling(120).mean().iloc[d]
    capd = fs.ds.CAP.iloc[d] if getattr(fs.ds, "CAP", None) is not None else pd.Series(dtype=float)
    dt = C.index[d]
    rows, mem = [], []
    for th, g in themes.groupby("테마"):
        m = membership(fs, g)
        now = m.iloc[d] if len(m.columns) else pd.Series(dtype=bool)
        cols = [x for x in m.columns if bool(now.get(x, False)) and np.isfinite(c.get(x, np.nan))]
        for x in dict.fromkeys(g["종목코드"]):            # 소속 아닌 종목: 이유와 함께 표시
            if x in cols:
                continue
            gx = g[g["종목코드"] == x]
            if x not in C.columns or not np.isfinite(c.get(x, np.nan)):
                why = "시세 없음 (상장 전·거래정지·상장폐지)"
            elif all((r.편입일 and dt < pd.Timestamp(r.편입일)) for r in gx.itertuples()):
                why = "편입일 전"
            elif all((r.제외일 and dt >= pd.Timestamp(r.제외일)) for r in gx.itertuples()):
                why = "제외일 지남"
            elif not (capd.get(x, np.nan) >= MIN_CAP):
                why = f"시가총액 {MIN_CAP:,}억 미만"
            else:
                why = "편입 기간 아님"
            mem.append({"테마": th, "상태": why, "종목코드": x, "종목명": fs.ds.meta["name"].get(x, gx["종목명"].iloc[0]),
                        "시장": fs.ds.meta["market"].get(x, ""), "종가": c.get(x, np.nan), "시가총액(억)": capd.get(x, np.nan)})
        if not cols:
            continue
        ix = theme_index(fs, g).iloc[: d + 1]
        share_now = tv20[cols].sum() / tv_all20 if tv_all20 else np.nan
        share_base = tv120[cols].sum() / tv_all120 if tv_all120 else np.nan
        rows.append({"테마": th, "종목 수": len(cols), "제외 종목": int(g["종목코드"].nunique() - len(cols)),
                     "5일": _ret(ix, 5), "20일": _ret(ix, 20), "60일": _ret(ix, 60),
                     "시장 대비 20일": float(np.nanmean(ex20[cols])), "시장 대비 60일": float(np.nanmean(ex60[cols])),
                     "테마지수 20일선 위": bool(ix.iloc[-1] > ix.iloc[-20:].mean()) if len(ix) >= 20 else None,
                     "테마지수 52주 고가 대비": float(ix.iloc[-1] / ix.iloc[-252:].max() - 1),
                     "테마지수 60일 고점 대비": float(ix.iloc[-1] / ix.iloc[-60:].max() - 1),
                     "50일선 위 비율": float(np.mean(c[cols] > ma50[cols])),
                     "52주 고가 95%+ 비율": float(np.mean(c[cols] >= 0.95 * hi[cols])),
                     "거래대금 비중(20일)": share_now, "거래대금 비중 변화": share_now / share_base - 1 if share_base else np.nan})
        t20 = _ret(ix, 20)
        hi60 = C.iloc[max(0, d - 59):d + 1][cols].max()
        for x in cols:
            mem.append({"테마": th, "상태": "소속", "종목코드": x, "종목명": fs.ds.meta["name"].get(x, ""), "시장": fs.ds.meta["market"].get(x, ""),
                        "종가": c[x], "시가총액(억)": capd.get(x, np.nan), "5일": _ret(C[x].iloc[: d + 1], 5), "20일": _ret(C[x].iloc[: d + 1], 20),
                        "시장 대비 60일": ex60.get(x, np.nan), "52주 고가 대비": c[x] / hi[x] - 1 if hi.get(x) else np.nan,
                        "60일 고점 대비": c[x] / hi60[x] - 1, "테마 대비 20일": _ret(C[x].iloc[: d + 1], 20) - t20,
                        "50일선 위": bool(c[x] > ma50[x]) if np.isfinite(ma50.get(x, np.nan)) else None,
                        "20일 평균 거래대금(억)": tv20.get(x, np.nan)})
    st = pd.DataFrame(rows)
    if len(st):
        st = st.sort_values("시장 대비 20일", ascending=False).reset_index(drop=True)
    return st, pd.DataFrame(mem)


# ------------------------------------------------------------------ 시장 국면 (검증: claude/테마섹터/하락장_반등_검증_20261229.md)
BEAR_DD, REBOUND, LOOK, AFTER = -0.15, 0.07, 60, 60


def regime(ix: pd.Series, asof=None) -> dict:
    """지수 국면. 반등 확인 = 252일 고점 대비 −15% 이하였던 60일 내 저점에서 +7% 반등한 첫날 (검증과 같은 규칙).
    상태: 반등 확인 후 N일(60거래일까지, 그 사이 저점을 다시 깨면 하락장으로) / 하락장(고점 대비 −15% 이하) / 조정(−10%) / 정상."""
    ix = ix.dropna()
    if asof is not None:
        ix = ix.loc[:pd.Timestamp(asof)]
    hi = ix.rolling(252, min_periods=120).max()
    dd = ix / hi - 1
    v, d_ = ix.values, dd.values
    events, last = [], None
    for i in range(120, len(ix)):
        j0 = max(0, i - LOOK)
        lo = j0 + int(v[j0:i + 1].argmin())
        if d_[lo] <= BEAR_DD and v[i] / v[lo] - 1 >= REBOUND and (last is None or (ix.index[i] - ix.index[last]).days > 90):
            events.append((i, lo)); last = i
    cur_dd = float(d_[-1])
    out = dict(dd=cur_dd, date=ix.index[-1], events=[(ix.index[i], ix.index[lo], float(d_[lo])) for i, lo in events])
    if events:
        i, lo = events[-1]
        n = len(ix) - 1 - i
        broke = v[i:].min() < v[lo]                     # 확인 뒤 저점을 다시 깸
        if n <= AFTER and not broke:
            out.update(state="반등초기" if n <= 20 else "반등지속", days=n, confirm=ix.index[i], trough=ix.index[lo],
                       trough_dd=float(d_[lo]), from_trough=float(v[-1] / v[lo] - 1))
            return out
    out["state"] = "하락장" if cur_dd <= BEAR_DD else "조정" if cur_dd <= -0.10 else "정상"
    return out


REGIME_TEXT = {
    "정상": ("주도 테마 = 52주 고가 근접", "고점 근처를 지키는 테마·종목이 이후에도 앞서는 경향 (2022~26 뚜렷, 2017~21 약함)."),
    "조정": ("주도 테마 = 52주 고가 근접", "고점 대비 −10~−15% 조정 구간. 정상 국면과 같은 기준을 쓰되 신뢰도는 낮게."),
    "하락장": ("단기 반등 후보 = 낙폭 과대", "하락 진행 중엔 주도주 신호가 반대로 작동: 많이 빠진 테마·종목이 다음 4주 더 오르고 강했던 쪽은 뒤늦게 밀림."),
    "반등초기": ("1개월 = 낙폭 과대 반등 / 3개월 = 52주 고가 근접", "반등 확인 후 첫 1개월은 많이 빠졌던 쪽의 기술적 반등이 강하고, 3개월로 보면 하락 내내 고점 근처를 지킨 쪽이 앞섬."),
    "반등지속": ("주도 테마 = 52주 고가 근접", "반등 확인 후 1~3개월: 하락 중에도 52주 고가 근처를 지킨 테마·종목이 이후 주도 (종목 IC 0.057, KRX 업종 0.075)."),
}


def strong_now(fs, themes: pd.DataFrame, stt: pd.DataFrame, mem: pd.DataFrame, top=5) -> dict:
    """지금 기준 순위: ① 주도 테마(52주 고가 95%+ 비율 → 지수 52주 고가 대비) ② 반등 후보 테마(60일 고점 대비 낙폭)
    ③ 주도주(주도 테마 안, 52주 고가 근접 순 + 테마 대비 20일) ④ 반등 후보 종목(반등 후보 테마 안 낙폭 큰 순)."""
    if not len(stt):
        return {}
    lead = stt.sort_values(["52주 고가 95%+ 비율", "테마지수 52주 고가 대비"], ascending=False).head(top)
    reb = stt.sort_values("테마지수 60일 고점 대비").head(top)
    m = mem[mem["상태"] == "소속"].copy()
    lt = m[m["테마"].isin(lead["테마"])].sort_values(["52주 고가 대비", "테마 대비 20일"], ascending=False)
    lt = lt.drop_duplicates("종목코드")
    rt = m[m["테마"].isin(reb["테마"])].sort_values("60일 고점 대비").drop_duplicates("종목코드")
    return dict(lead=lead, rebound=reb, lead_stocks=lt, rebound_stocks=rt)


def market_leaders(fs, themes: pd.DataFrame, n=30, min_tv=5.0) -> pd.DataFrame:
    """테마와 무관하게 시총 1,000억+·20일 평균 거래대금 min_tv억+ 보통주 중 52주 고가에 가장 가까운 종목 (편향 없는 전 종목 기준)."""
    C = fs.C; d = len(C.index) - 1
    c = C.iloc[d]; hi = fs.ds.H.iloc[max(0, d - 251):d + 1].max()
    cap = fs.ds.CAP.iloc[d] if getattr(fs.ds, "CAP", None) is not None else pd.Series(np.inf, index=C.columns)
    tv = fs.tvma(20).iloc[d]
    ok = (cap >= MIN_CAP) & (tv >= min_tv) & c.notna()
    if hasattr(fs, "is_common"):
        ok &= fs.is_common.iloc[d].reindex(ok.index).fillna(False).astype(bool)
    prox = (c / hi - 1)[ok]
    ex60 = fs.excess_ret(60).iloc[d]
    lab = themes.groupby("종목코드")["테마"].apply(lambda s: ", ".join(sorted(set(s)))) if len(themes) else pd.Series(dtype=str)
    top_ = prox.sort_values(ascending=False).head(n).index
    return pd.DataFrame({"종목코드": top_, "종목명": [fs.ds.meta["name"].get(x, "") for x in top_],
                         "시장": [fs.ds.meta["market"].get(x, "") for x in top_], "종가": c[top_].values,
                         "52주 고가 대비": prox[top_].values, "시장 대비 60일": ex60.reindex(top_).values,
                         "시가총액(억)": cap[top_].values, "20일 평균 거래대금(억)": tv[top_].values,
                         "내 테마": [lab.get(x, "— (미분류)") for x in top_]})


# ------------------------------------------------------------------ 테마 안 추세 우수 종목 (주도 테마가 아니어도)
TREND_RULES = [("200일선 위", "c > ma200"), ("50일선 > 200일선", "ma50 > ma200"), ("50일선 위", "c > ma50"),
               ("60일선 위", "c > ma60"), ("60일 내 하루 +20% 초과 급등 없음", "maxr <= 0.20")]


def trend_within(fs, themes: pd.DataFrame, asof=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """테마마다 소속 종목의 추세 상태. 추세 조건 = '꾸준한 우상향 보유' 전략의 종목 관문
    (종가 > 200일선, 50일선 > 200일선, 종가 > 50·60일선, 최근 60일 하루 +20% 초과 급등 없음).
    추세 점수(0~100) = 테마 소속 전 종목 안에서 ① 추세 연속성(60일 상승일 − 하락일 비율, Da·Gurun·Warachka 2014)
    ② 90일 로그 종가 회귀 R²(기울기 > 0일 때만) ③ 52주 고가 근접도 의 백분위 평균.
    반환: (종목 표, 테마 요약). 테마 요약의 '테마 순위' = 테마 지수 52주 고가 위치 순위(테마 전략 A·B 기준)."""
    C = fs.C
    d = len(C.index) - 1 if asof is None else int(C.index.get_indexer([pd.Timestamp(asof)], method="pad")[0])
    c = C.iloc[d]
    ma = {n: C.rolling(n, min_periods=n).mean().iloc[d] for n in (50, 60, 200)}
    maxr = fs.R.rolling(60, min_periods=1).max().iloc[d]
    fip = -fs.info_discreteness(60).iloc[d]
    sl, r2 = fs.reg_trend(90)
    sl, r2 = sl.iloc[d], r2.iloc[d]
    hi = fs.ds.H.rolling(252, min_periods=60).max().iloc[d]
    r60 = C.iloc[d] / C.iloc[max(0, d - 60)] - 1
    ex60 = fs.excess_ret(60).iloc[d]
    tv20 = fs.tvma(20).iloc[d]
    capd = fs.ds.CAP.iloc[d] if getattr(fs.ds, "CAP", None) is not None else pd.Series(dtype=float)
    rows, summ = [], []
    for th, g in themes.groupby("테마"):
        m = membership(fs, g)
        if not len(m.columns):
            continue
        now = m.iloc[d]
        cols = [x for x in m.columns if bool(now.get(x, False)) and np.isfinite(c.get(x, np.nan))]
        if not cols:
            continue
        ix = theme_index(fs, g).iloc[: d + 1]
        t60 = _ret(ix, 60)
        prox_t = float(ix.iloc[-1] / ix.iloc[-252:].max()) if len(ix) >= 120 else np.nan
        summ.append({"테마": th, "소속": len(cols), "_prox": prox_t})
        for x in cols:
            v = dict(c=c[x], ma50=ma[50].get(x, np.nan), ma60=ma[60].get(x, np.nan), ma200=ma[200].get(x, np.nan), maxr=maxr.get(x, np.nan))
            fail = []
            for lab, rule in TREND_RULES:
                a, op, b = rule.split()
                lhs = v[a]; rhs = v[b] if b in v else float(b)
                if not (np.isfinite(lhs) and np.isfinite(rhs)):
                    fail.append(lab + " (데이터 부족)")
                elif not (lhs > rhs if op == ">" else lhs <= rhs):
                    fail.append(lab)
            rows.append({"테마": th, "종목코드": x, "종목명": fs.ds.meta["name"].get(x, ""), "시장": fs.ds.meta["market"].get(x, ""),
                         "추세 조건": "✅ 통과" if not fail else f"{len(TREND_RULES) - len(fail)}/{len(TREND_RULES)}",
                         "미충족": ", ".join(fail), "_pass": not fail,
                         "추세 연속성": fip.get(x, np.nan), "R²(90일)": r2.get(x, np.nan) if sl.get(x, 0) > 0 else 0.0,
                         "90일 추세 연율": sl.get(x, np.nan), "52주 고가 대비": c[x] / hi[x] - 1 if hi.get(x) else np.nan,
                         "60일": r60.get(x, np.nan), "테마 대비 60일": r60.get(x, np.nan) - t60, "시장 대비 60일": ex60.get(x, np.nan),
                         "200일선 대비": c[x] / v["ma200"] - 1 if np.isfinite(v["ma200"]) else np.nan,
                         "종가": c[x], "시가총액(억)": capd.get(x, np.nan), "20일 평균 거래대금(억)": tv20.get(x, np.nan)})
    df = pd.DataFrame(rows)
    if not len(df):
        return df, pd.DataFrame()
    u = df.drop_duplicates("종목코드").set_index("종목코드")
    pr = pd.concat([u["추세 연속성"].rank(pct=True), u["R²(90일)"].rank(pct=True), (u["52주 고가 대비"]).rank(pct=True)], axis=1).mean(axis=1)
    df["추세 점수"] = (100 * df["종목코드"].map(pr)).round(0)
    sm = pd.DataFrame(summ)
    sm["테마 순위"] = sm["_prox"].rank(ascending=False, method="min")
    agg = df.groupby("테마").agg(추세_통과=("_pass", "sum"), 평균_점수=("추세 점수", "mean"))
    sm = sm.join(agg, on="테마")
    sm["통과 비율"] = sm["추세_통과"] / sm["소속"]
    top = (df[df["_pass"]].sort_values("추세 점수", ascending=False).groupby("테마")["종목명"]
           .apply(lambda s: ", ".join(s.head(3))))
    sm["추세 우수 상위 3"] = sm["테마"].map(top).fillna("—")
    sm["테마지수 52주 고가 대비"] = sm["_prox"] - 1
    sm = (sm.rename(columns={"추세_통과": "추세 통과", "평균_점수": "평균 추세 점수"}).drop(columns="_prox")
          .sort_values(["테마 순위"]).reset_index(drop=True))
    df = df.sort_values(["_pass", "추세 점수"], ascending=[False, False]).reset_index(drop=True)
    return df, sm
