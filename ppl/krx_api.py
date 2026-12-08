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


def get_key() -> str | None:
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
    r = requests.get(f"{BASE}/{svc}", params={"basDd": d}, headers={"AUTH_KEY": key}, timeout=timeout)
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


def append_days(data_dir, name="krx_marcap", key=None, fetch=fetch_day, now=None, log=print, max_days=10) -> list[str]:
    """데이터셋 끝 이후의 거래일을 KRX OPEN API로 덧붙인다. 덧붙인 날짜 목록을 반환."""
    key = key or get_key()
    if not key:
        return []
    p = os.path.join(data_dir, name)
    if not os.path.isfile(os.path.join(p, "C.parquet")):
        return []
    rp = lambda k: pd.read_parquet(os.path.join(p, f"{k}.parquet")) if os.path.isfile(os.path.join(p, f"{k}.parquet")) else None
    C = rp("C"); C.index = pd.to_datetime(C.index)
    markets = [m for m in ("KOSPI", "KOSDAQ") if name != "kospi_marcap" or m == "KOSPI"]
    days = _expected_days(C.index.max(), now)[-max_days:]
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
    # 메모리 절약: 패널을 하나씩 읽어 덧붙이고 바로 저장·해제한다 (웹 서버 메모리 한도 대비)
    lastC = C.iloc[-1].astype("float64")
    cols = list(C.columns)
    for _, day in new_rows:
        cols += [c for c in day.index if c not in cols]
    rows = {k: [] for k in ("C", "O", "H", "L", "TV", "CAP", "MKT", "sect")}
    for d, day in new_rows:
        raw = day.reindex(cols)
        prev = lastC.reindex(cols)
        adjC = (prev * (1 + raw["R"])).where(prev.notna() & raw["R"].notna(), raw["C"])   # 신규 상장·직전 공란은 원 가격
        k_ = adjC / raw["C"]
        rows["C"].append(adjC.rename(d))
        for k in ("O", "H", "L"):
            rows[k].append((raw[k] * k_).rename(d))
        for k in ("TV", "CAP", "MKT"):
            rows[k].append(raw[k].astype("float64").rename(d))
        rows["sect"].append(raw["sect"].fillna("").rename(d))
        lastC = adjC
    C = pd.concat([C.reindex(columns=cols), pd.DataFrame(rows["C"])])
    C.to_parquet(os.path.join(p, "C.parquet"))
    del C
    prev_cap = None
    for k in ("O", "H", "L", "TV", "CAP", "MKT", "admin"):
        v = rp(k)
        if v is None:
            continue
        v.index = pd.to_datetime(v.index)
        v = v.reindex(columns=cols)
        if k == "CAP":
            prev_cap = v.iloc[-1].astype("float64")
        if k == "admin":
            last = v.iloc[-1].fillna(False).astype(bool)
            add = []
            for (d, _), sect in zip(new_rows, rows["sect"]):
                last = sect.str.contains("관리종목") | last
                add.append(last.rename(d))
            v = pd.concat([v.fillna(False).astype(bool), pd.DataFrame(add).astype(bool)])
        else:
            dt = v.dtypes.iloc[0] if len(v.dtypes) else "float64"
            v = pd.concat([v, pd.DataFrame(rows[k]).astype(dt)])
        v.to_parquet(os.path.join(p, f"{k}.parquet"))
        del v
    # 대용 지수: 전일 시가총액 가중 일간 수익률 (build_dataset과 같은 정의)
    index = rp("index"); index.index = pd.to_datetime(index.index)
    capw = prev_cap
    for (d, day), cap_row, mkt_row in zip(new_rows, rows["CAP"], rows["MKT"]):
        R = day["R"].reindex(cols)
        rets = {}
        for m in markets:
            r_ = R.where(mkt_row == SERVICES[m][1])
            w_ = (capw if capw is not None else pd.Series(1.0, index=cols)).where(r_.notna())
            rets[m] = float((w_ * r_).sum() / w_.sum()) if w_.sum() > 0 else 0.0
        last_ix = index.iloc[-1]
        new_ix = {c: last_ix[c] * (1 + rets.get(c, rets.get("KOSPI", 0.0))) for c in index.columns if c != "BENCH"}
        if "BENCH" in index.columns:
            new_ix["BENCH"] = last_ix["BENCH"] * (1 + rets.get("KOSPI", 0.0))
        index.loc[d] = pd.Series(new_ix)
        capw = cap_row
    index.to_parquet(os.path.join(p, "index.parquet"))
    meta = rp("meta")
    for _, day in new_rows:
        nc = [c for c in day.index if c not in meta.index]
        if nc:
            add = pd.DataFrame({"name": day.loc[nc, "name"], "market": ["KOSPI" if x == 1 else "KOSDAQ" for x in day.loc[nc, "MKT"]]})
            add.index.name = meta.index.name
            meta = pd.concat([meta, add])
    meta.to_parquet(os.path.join(p, "meta.parquet"))
    prov = provisional_dates(p) + got
    with open(os.path.join(p, PROV_FILE), "w") as f:
        f.write("\n".join(sorted(set(prov))))
    log(f"KRX OPEN API로 {', '.join(got)} 자료를 임시로 덧붙였습니다.")
    return got
