"""KRX OPEN API(한국거래소 공식, 무료 인증키)로 marcap에 아직 없는 최근 거래일을 데이터셋 끝에 임시로 덧붙인다.

- 서비스: 유가증권 일별매매정보(/sto/stk_bydd_trd), 코스닥 일별매매정보(/sto/ksq_bydd_trd). openapi.krx.co.kr에서
  회원가입 → 두 서비스 '이용신청' → 마이페이지에서 인증키 확인. 전일 자료는 보통 다음 날 오전 8시께 올라온다.
- 인증키는 환경변수 KRX_API_KEY 또는 Streamlit secrets의 KRX_API_KEY에서 읽는다 (저장소에 넣지 않는다).
- 수정주가 이어 붙이기: 새 날 수정종가 = 전날 수정종가 × (1 + 등락률). 등락률(FLUC_RT)은 KRX가 권리락·액면분할
  기준가로 계산한 값이라 marcap의 수정 방식과 같다. 시가·고가·저가는 그날 (수정종가 ÷ 원종가) 배수로 맞춘다.
- 덧붙인 날짜는 _provisional.txt에 적는다. 나중에 marcap으로 다시 만들면 marcap 값으로 바뀐다.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

BASE = "https://data-dbg.krx.co.kr/svc/apis/sto"
SERVICES = {"KOSPI": ("stk_bydd_trd", 1), "KOSDAQ": ("ksq_bydd_trd", 2)}
SPAC_RE = re.compile(r"스팩\s*\d*\s*호?$|스팩\d|기업인수목적")
PROV_FILE = "_provisional.txt"
EXTRA_FILE = "_krx_extra.parquet"


PROXY_KEY = "__proxy__"   # 클라우드 환경의 '네트워크 시크릿'이 요청에 인증키를 붙여 주는 경우 (키가 세션 안에 없음)


def get_key() -> str | None:
    if os.environ.get("KRX_API_KEY_VIA_PROXY") == "1":
        return PROXY_KEY
    k = os.environ.get("KRX_API_KEY")
    if k:
        return k.strip()
    try:
        import streamlit as st
        k = st.secrets.get("KRX_API_KEY")
        return str(k).strip() if k else None
    except Exception:
        return None


def _num(x):
    if x is None:
        return np.nan
    s = str(x).replace(",", "").strip()
    if s in ("", "-", "--"):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def fetch_day(date, market: str, key: str, timeout=20) -> pd.DataFrame:
    """한 거래일·한 시장의 전 종목 일별매매정보. 휴장일·아직 안 올라온 날은 빈 표."""
    import requests
    svc, _ = SERVICES[market]
    d = pd.Timestamp(date).strftime("%Y%m%d")
    headers = {} if key == PROXY_KEY else {"AUTH_KEY": key}
    r = requests.get(f"{BASE}/{svc}", params={"basDd": d}, headers=headers, timeout=timeout)
    if r.status_code in (401, 403):
        raise PermissionError(f"KRX OPEN API 인증 실패({r.status_code}): 인증키와 '{svc}' 서비스 이용신청 승인 여부를 확인하세요.")
    r.raise_for_status()
    try:
        rows = r.json().get("OutBlock_1") or []
    except json.JSONDecodeError as e:
        raise RuntimeError(f"KRX OPEN API 응답을 읽지 못했습니다: {r.text[:200]}") from e
    return parse_rows(rows, market)


def parse_rows(rows, market: str) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    code = df["ISU_CD"].astype(str).str.strip()
    code = code.where(~(code.str.startswith("KR") & (code.str.len() == 12)), code.str[3:9])   # 표준코드면 단축코드로
    out = pd.DataFrame({
        "code": "A" + code.str.zfill(6),
        "name": df.get("ISU_NM", pd.Series([""] * len(df))).astype(str),
        "sect": df.get("SECT_TP_NM", pd.Series([""] * len(df))).astype(str),
        "C": df["TDD_CLSPRC"].map(_num), "O": df["TDD_OPNPRC"].map(_num), "H": df["TDD_HGPRC"].map(_num),
        "L": df["TDD_LWPRC"].map(_num), "R": df["FLUC_RT"].map(_num) / 100.0,
        "TV": df["ACC_TRDVAL"].map(_num) / 1e8, "CAP": df["MKTCAP"].map(_num) / 1e8,
    })
    out["MKT"] = SERVICES[market][1]
    out = out[out.C > 0].drop_duplicates("code").set_index("code")
    for k in ("O", "H", "L"):                                   # 거래정지 등으로 0이면 종가로 (marcap과 같은 처리)
        out[k] = out[k].where(out[k] > 0, out.C)
    return out


def provisional_dates(path) -> list[str]:
    try:
        with open(os.path.join(path, PROV_FILE)) as f:
            return [x.strip() for x in f if x.strip()]
    except OSError:
        return []


def _expected_days(last: pd.Timestamp, now: pd.Timestamp | None = None) -> list[pd.Timestamp]:
    """마지막 날 다음 평일부터, 자료가 나왔을 만한 날(오전 8시 전이면 그제까지)까지."""
    now = now or pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    upto = now.normalize() - pd.Timedelta(days=1)
    if now.hour < 8:
        upto -= pd.Timedelta(days=1)
    return list(pd.bdate_range(last + pd.Timedelta(days=1), upto))


def _last_row(path):
    """큰 패널 parquet의 마지막 행만 (날짜, Series) — 전체를 DataFrame으로 올리지 않는다."""
    import pyarrow.parquet as pq
    t = pq.read_table(path)
    n = t.num_rows - 1
    idx_col = next((c for c in t.column_names if c in ("Date", "date", "__index_level_0__")), None)
    d = pd.Timestamp(t.column(idx_col)[n].as_py()) if idx_col else None
    vals = {c: t.column(c)[n].as_py() for c in t.column_names if c != idx_col}
    del t
    return d, pd.Series(vals, dtype="float64")


def append_days(data_dir, name="krx_marcap", key=None, fetch=fetch_day, now=None, log=print, max_days=40) -> list[str]:
    """데이터셋 끝 이후의 거래일을 KRX OPEN API로 덧붙인다. 덧붙인 날짜 목록을 반환.
    여러 세션이 동시에 불러도 한 번만 돌도록 파일 잠금을 건다."""
    key = key or get_key()
    if not key:
        return []
    p = os.path.join(data_dir, name)
    if not os.path.isfile(os.path.join(p, "C.parquet")):
        return []
    import fcntl
    with open(os.path.join(p, "_krx_api.lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            return _append_days_locked(p, name, key, fetch, now, log, max_days)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _append_days_locked(p, name, key, fetch, now, log, max_days):
    rp = lambda k: pd.read_parquet(os.path.join(p, f"{k}.parquet")) if os.path.isfile(os.path.join(p, f"{k}.parquet")) else None
    last_day, C_last = _last_row(os.path.join(p, "C.parquet"))
    xp0 = os.path.join(p, EXTRA_FILE)
    if os.path.isfile(xp0):
        last_day = max(last_day, pd.to_datetime(pd.read_parquet(xp0, columns=["date"])["date"]).max())
    markets = [m for m in ("KOSPI", "KOSDAQ") if name != "kospi_marcap" or m == "KOSPI"]
    days = _expected_days(last_day, now)
    if len(days) > max_days:                              # 오래된 날부터 채운다 (최근 날만 채우면 중간이 빈다). 나머지는 다음 실행에서
        log(f"보충할 날이 {len(days)}일이라 앞의 {max_days}일만 채웁니다")
        days = days[:max_days]
    got = []
    new_rows = []
    for d in days:
        parts = [fetch(d, m, key) for m in markets]
        day = pd.concat([x for x in parts if len(x)]) if any(len(x) for x in parts) else pd.DataFrame()
        if day.empty:
            log(f"{d.date()}: KRX OPEN API 자료 없음 (휴장일이거나 아직 미제공)")
            continue
        is_spac = day["name"].str.contains(SPAC_RE) | day["sect"].str.contains("SPAC", na=False)
        day = day[~is_spac]
        new_rows.append((d, day))
        got.append(str(d.date()))
    if not new_rows:
        return []
    # 메모리 절약: 큰 패널(C·H·L…)은 건드리지 않고, 덧붙일 날만 작은 파일(_krx_extra.parquet, 긴 형식)에 쌓는다.
    # load_dataset이 읽을 때 패널 끝에 붙인다. 이어 붙일 기준(전날 수정종가)은 C의 마지막 행 + 이미 쌓인 임시 행.
    xp = os.path.join(p, EXTRA_FILE)
    old = pd.read_parquet(xp) if os.path.isfile(xp) else None
    if old is not None and len(old):
        old["date"] = pd.to_datetime(old["date"])
        lastC = old[old.date == old.date.max()].set_index("code")["C"]
        lastC = lastC.combine_first(C_last)
    else:
        lastC = C_last
    recs = []
    for d, day in new_rows:
        prev = lastC.reindex(day.index)
        adjC = (prev * (1 + day["R"])).where(prev.notna() & day["R"].notna(), day["C"])   # 신규 상장·직전 공란은 원 가격
        k_ = adjC / day["C"]
        recs.append(pd.DataFrame({"date": d, "code": day.index, "C": adjC.values, "O": (day["O"] * k_).values,
                                  "H": (day["H"] * k_).values, "L": (day["L"] * k_).values, "TV": day["TV"].values,
                                  "CAP": day["CAP"].values, "MKT": day["MKT"].astype("float64").values,
                                  "admin": day["sect"].fillna("").str.contains("관리종목").values, "R": day["R"].values,
                                  "name": day["name"].values}))
        lastC = adjC.combine_first(lastC)
    ext = pd.concat(([old] if old is not None else []) + recs, ignore_index=True)
    ext["date"] = pd.to_datetime(ext["date"])
    ext = ext.drop_duplicates(["date", "code"], keep="last").sort_values(["date", "code"]).reset_index(drop=True)
    tmp = xp + ".tmp"
    ext.to_parquet(tmp)
    os.replace(tmp, xp)                                   # 쓰는 도중 다른 세션이 반쯤 쓴 파일을 읽지 않도록
    # 대용 지수: 전일 시가총액 가중 일간 수익률 (build_dataset과 같은 정의)
    index = rp("index"); index.index = pd.to_datetime(index.index)
    cap_prev = _last_row(os.path.join(p, "CAP.parquet"))[1] if os.path.isfile(os.path.join(p, "CAP.parquet")) else None
    if old is not None and len(old):
        cap_prev = old[old.date == old.date.max()].set_index("code")["CAP"].combine_first(cap_prev) if cap_prev is not None else \
            old[old.date == old.date.max()].set_index("code")["CAP"]
    for (d, day), rec in zip(new_rows, recs):
        rets = {}
        for m in markets:
            r_ = day["R"].where(day["MKT"] == SERVICES[m][1]).dropna()
            w_ = cap_prev.reindex(r_.index) if cap_prev is not None else pd.Series(1.0, index=r_.index)
            w_ = w_.where(w_ > 0).dropna(); r_ = r_.reindex(w_.index)
            rets[m] = float((w_ * r_).sum() / w_.sum()) if len(w_) and w_.sum() > 0 else 0.0
        before = index[index.index < d]
        last_ix = before.iloc[-1]                          # 같은 날을 다시 써도 수익률이 두 번 곱해지지 않게 그 전날 기준
        new_ix = {c: last_ix[c] * (1 + rets.get(c, rets.get("KOSPI", 0.0))) for c in index.columns if c != "BENCH"}
        if "BENCH" in index.columns:
            new_ix["BENCH"] = last_ix["BENCH"] * (1 + rets.get("KOSPI", 0.0))
        index.loc[d] = pd.Series(new_ix)
        cap_prev = rec.set_index("code")["CAP"].combine_first(cap_prev) if cap_prev is not None else rec.set_index("code")["CAP"]
    index.to_parquet(os.path.join(p, "index.parquet"))
    prov = provisional_dates(p) + got
    with open(os.path.join(p, PROV_FILE), "w") as f:
        f.write("\n".join(sorted(set(prov))))
    log(f"KRX OPEN API로 {', '.join(got)} 자료를 임시로 덧붙였습니다.")
    return got
