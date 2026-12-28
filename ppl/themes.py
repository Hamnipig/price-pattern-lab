"""사용자 정의 테마(섹터) — 입력·보관·현황 계산.

보관: 비공개 저장소(PPL_STRATEGY_REPO, 기본 Hamnipig/ppl-strategies)의 themes/themes.csv.
토큰(PPL_STRATEGY_TOKEN)이 없거나 실패하면 서버 임시 파일(data_dir/themes.csv)에만 둔다.
열: 테마, 종목코드, 종목명, 비고 (종목명은 저장 때 데이터셋 이름으로 채운다).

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
COLS = ["테마", "종목코드", "종목명", "비고"]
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
    dup = df.duplicated(["테마", "종목코드"])
    if dup.any():
        warn.append(f"같은 테마 안 중복 {int(dup.sum())}행 제거")
        df = df[~dup]
    return df.sort_values(["테마", "종목명"]).reset_index(drop=True), warn


def _ret(s: pd.Series, n: int) -> float:
    s = s.dropna()
    return float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else np.nan


def theme_index(fs, codes, how="equal") -> pd.Series:
    """테마 지수(시작 1): 매일 그날 거래된 구성 종목의 동일가중(또는 전일 시총 가중) 수익률."""
    cols = [c for c in codes if c in fs.C.columns]
    if not cols:
        return pd.Series(dtype=float)
    R = fs.R[cols]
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
    rows, mem = [], []
    for th, g in themes.groupby("테마"):
        cols = [x for x in g["종목코드"] if x in C.columns and np.isfinite(c.get(x, np.nan))]
        if not cols:
            continue
        ix = theme_index(fs, cols).iloc[: d + 1]
        share_now = tv20[cols].sum() / tv_all20 if tv_all20 else np.nan
        share_base = tv120[cols].sum() / tv_all120 if tv_all120 else np.nan
        rows.append({"테마": th, "종목 수": len(cols),
                     "5일": _ret(ix, 5), "20일": _ret(ix, 20), "60일": _ret(ix, 60),
                     "시장 대비 20일": float(np.nanmean(ex20[cols])), "시장 대비 60일": float(np.nanmean(ex60[cols])),
                     "테마지수 20일선 위": bool(ix.iloc[-1] > ix.iloc[-20:].mean()) if len(ix) >= 20 else None,
                     "50일선 위 비율": float(np.mean(c[cols] > ma50[cols])),
                     "52주 고가 95%+ 비율": float(np.mean(c[cols] >= 0.95 * hi[cols])),
                     "거래대금 비중(20일)": share_now, "거래대금 비중 변화": share_now / share_base - 1 if share_base else np.nan})
        for x in cols:
            mem.append({"테마": th, "종목코드": x, "종목명": fs.ds.meta["name"].get(x, ""), "시장": fs.ds.meta["market"].get(x, ""),
                        "종가": c[x], "5일": _ret(C[x].iloc[: d + 1], 5), "20일": _ret(C[x].iloc[: d + 1], 20),
                        "시장 대비 60일": ex60.get(x, np.nan), "52주 고가 대비": c[x] / hi[x] - 1 if hi.get(x) else np.nan,
                        "50일선 위": bool(c[x] > ma50[x]) if np.isfinite(ma50.get(x, np.nan)) else None,
                        "20일 평균 거래대금(억)": tv20.get(x, np.nan)})
    st = pd.DataFrame(rows)
    if len(st):
        st = st.sort_values("시장 대비 20일", ascending=False).reset_index(drop=True)
    return st, pd.DataFrame(mem)
