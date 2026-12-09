"""FinanceData/marcap 공개 데이터 → 표준 데이터셋 (메모리 절약형, 연도별 처리).

marcap(https://github.com/FinanceData/marcap)은 KRX 전 종목 일별 시세를 매일 쌓는 공개 저장소다.
날짜마다 그날 상장 종목이 모두 들어 있어 상장폐지 종목이 포함된다. 로그인이 필요 없어
웹 배포(Streamlit Cloud)에서도 앱이 스스로 데이터를 받아 만들 수 있다.
"""
from __future__ import annotations
import os, glob, time, urllib.request
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .data import Dataset, save_dataset
from .krx import adjust_panels, normalize_code

RAW_URL = "https://raw.githubusercontent.com/FinanceData/marcap/master/data/marcap-{year}.parquet"
MARKET_MAP = {"KOSPI": ["KOSPI"], "KOSDAQ": ["KOSDAQ", "KOSDAQ GLOBAL"]}
FIELDS = {"Open": "O", "High": "H", "Low": "L", "Close": "C", "Amount": "TV", "ChangesRatio": "R", "Marcap": "CAP"}


def download_years(years, cache_dir, refresh_current=True, log=print):
    """연도별 marcap parquet를 내려받아 cache_dir에 둔다. 올해 파일은 매번(또는 refresh_current) 새로 받는다."""
    os.makedirs(cache_dir, exist_ok=True)
    this_year = pd.Timestamp.today().year
    paths = []
    for y in years:
        p = os.path.join(cache_dir, f"marcap-{y}.parquet")
        stale = refresh_current and y >= this_year - 0 and (not os.path.isfile(p) or time.time() - os.path.getmtime(p) > 6 * 3600)
        if not os.path.isfile(p) or stale:
            tmp = p + ".tmp"
            log(f"marcap {y} 내려받는 중…")
            for attempt in range(4):                   # 익명 다운로드는 IP 단위 속도 제한(429)이 있어 재시도
                try:
                    with urllib.request.urlopen(RAW_URL.format(year=y), timeout=120) as r, open(tmp, "wb") as f:
                        while True:
                            chunk = r.read(1 << 20)
                            if not chunk:
                                break
                            f.write(chunk)
                    os.replace(tmp, p)
                    break
                except Exception as e:
                    if os.path.isfile(p) and y >= this_year:     # 올해 파일 갱신 실패 → 기존 파일로 계속
                        log(f"marcap {y} 갱신 실패({e}), 이전에 받은 파일을 씁니다.")
                        break
                    if attempt == 3:
                        raise
                    time.sleep(10 * (attempt + 1))
        paths.append(p)
    return paths


def _read_year(path, allowed, start, end):
    cols = ["Date", "Code", "Name", "Market", "Dept"] + list(FIELDS)
    t = pq.read_table(path, columns=cols, filters=[("Market", "in", allowed)])
    df = t.to_pandas(strings_to_categorical=True)
    df = df[(df["Date"] >= start) & (df["Date"] <= end)]
    if df.empty:
        return None
    df["Code"] = df["Code"].astype(str).map(normalize_code)
    df = df.drop_duplicates(["Date", "Code"], keep="last")
    wide = {}
    for src, k in FIELDS.items():
        wide[k] = df.pivot(index="Date", columns="Code", values=src).astype("float64" if k in ("C", "R") else "float32")
    dept = df["Dept"].astype(str)
    df["_admin"] = dept.str.contains("관리종목|투자주의환기", na=False)
    wide["ADMIN"] = df.pivot(index="Date", columns="Code", values="_admin").fillna(False).astype(bool)
    df["_mkt"] = df["Market"].astype(str).map(lambda m: 2 if m.startswith("KOSDAQ") else (1 if m == "KOSPI" else 0)).astype("int8")
    wide["MKT"] = df.pivot(index="Date", columns="Code", values="_mkt").astype("float32")
    names = df.groupby("Code", observed=True)["Name"].last().astype(str)
    mk = df.groupby(["Code", "Market"], observed=True).size()
    # 이름에 '스팩'이 들어간 일반 기업(예: 아인스팩씨엔에스)을 잘못 빼지 않도록 '…스팩', '…스팩N호' 형태만 스팩으로 본다
    is_spac = df["Name"].astype(str).str.contains(r"스팩\s*\d*\s*호?$|스팩\d|기업인수목적", regex=True) | dept.str.contains("SPAC", na=False)
    df["_spac"] = is_spac.values
    # 스팩은 '그날' 기준으로 표시: 스팩 합병 상장 기업은 같은 코드를 이어 쓰므로 합병 후 기간은 남겨야 한다
    wide["SPAC"] = df.pivot(index="Date", columns="Code", values="_spac").fillna(False).astype(bool)
    spac = set(df.loc[is_spac, "Code"])
    return wide, names, mk, spac


def build_dataset(paths, markets=("KOSPI", "KOSDAQ"), start="2015-12-01", end="2100-01-01", name="krx_marcap",
                  keep_spac=False, threshold=0.01, index_from=None, log=print, chunk=400):
    allowed = sum((MARKET_MAP[m] for m in markets), [])
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    parts, names, mks, spac = [], {}, [], set()
    for p in sorted(paths):
        r = _read_year(p, allowed, s, e)
        if r is None:
            continue
        w, nm, mk, sp = r
        parts.append(w); names.update(nm.to_dict()); mks.append(mk); spac |= sp
    if not parts:
        raise ValueError("해당 기간·시장의 marcap 자료가 없습니다.")
    keys = list(parts[0].keys())
    wide = {}
    for k in keys:                                     # 필드별로 이어 붙이고 연도 조각은 바로 해제
        wide[k] = pd.concat([pt.pop(k) for pt in parts], axis=0, sort=True).sort_index()
    del parts
    cols = wide["C"].columns.sort_values()
    idx_dates = wide["C"].index
    wide = {k: v.reindex(index=idx_dates, columns=cols) for k, v in wide.items()}
    spac_m = wide.pop("SPAC").fillna(False).astype(bool)
    if keep_spac:
        spac_m[:] = False
    # 수정주가: 종목끼리 독립이므로 chunk 종목씩 계산 (최대 메모리 절감)
    adj = {k: [] for k in ("O", "H", "L", "C", "TV")}
    ev_parts = []
    for i in range(0, len(cols), chunk):
        cc = cols[i:i + chunk]
        C_ = wide["C"][cc].where((wide["C"][cc] > 0) & ~spac_m[cc])      # 스팩 기간은 비움
        raw = {"C": C_, "R": wide["R"][cc] / 100.0, "TV": (wide["TV"][cc] / 1e8).where(C_.notna())}
        for k in ("O", "H", "L"):
            raw[k] = wide[k][cc].where(wide[k][cc] > 0, C_).where(C_.notna())
        a, e_ = adjust_panels(raw, threshold)
        for k in adj:
            adj[k].append(a[k].astype("float32") if k == "TV" else a[k])   # 가격은 float64 유지
        ev_parts.append(e_)
        del raw, a
    adj = {k: pd.concat(v, axis=1) for k, v in adj.items()}
    events = pd.concat(ev_parts, ignore_index=True) if ev_parts else pd.DataFrame(columns=["date", "code", "factor"])
    C = adj["C"]
    R_all = wide.pop("R").where(~spac_m) / 100.0
    for k in ("O", "H", "L", "C", "TV"):
        wide.pop(k, None)
    mk = pd.concat(mks).groupby(level=[0, 1]).sum()
    std = {v: k for k, vs in MARKET_MAP.items() for v in vs}
    mk = mk.rename(index=lambda x: std.get(x, x), level=1).groupby(level=[0, 1]).sum()
    market = mk.groupby(level=0).idxmax().map(lambda t: t[1])
    keep = C.columns[C.notna().any()]                       # 스팩으로만 있던 종목은 빠지고, 합병 후 기업은 남음
    n_spac_only = len(cols) - len(keep)
    del spac_m
    meta = pd.DataFrame({"name": pd.Series(names).reindex(keep), "market": market.reindex(keep)})
    # 지수: 전일 시가총액 가중 일간 수익률(가격지수, 배당 미포함)
    capw = wide["CAP"].shift(1)
    idx = {}
    for m in markets:                                       # 그날 소속 시장 기준 (시장 이전 종목 반영)
        r_ = R_all.where(wide["MKT"] == {"KOSPI": 1, "KOSDAQ": 2}[m])
        w_ = capw.astype("float64").where(r_.notna())
        ret = (w_ * r_).sum(axis=1, min_count=1) / w_.sum(axis=1, min_count=1)
        idx[m] = 1000 * (1 + ret.fillna(0)).cumprod()
    index = pd.DataFrame(idx)
    index["BENCH"] = index["KOSPI"] if "KOSPI" in index else index.iloc[:, 0]
    if index_from:
        ref = pd.read_parquet(os.path.join(index_from, "index.parquet"))
        ref.index = pd.to_datetime(ref.index)
        for c in ref.columns:
            base = ref[c].dropna()
            pm = "KOSDAQ" if (c == "KOSDAQ" and "KOSDAQ" in index) else ("KOSPI" if "KOSPI" in index else index.columns[0])
            out = base.reindex(index.index)
            lastd = base.index.max()
            after = index.index[index.index > lastd]
            if len(after) and lastd in index.index:
                out.loc[after] = base.loc[lastd] * index.loc[after, pm] / index.loc[lastd, pm]
                log(f"지수 {c}: {lastd.date()} 이후 {len(after)}일은 marcap 시가총액 가중 수익률로 이어 붙임")
            index[c] = out
    del capw, R_all
    cap_eok = (wide.pop("CAP") / 1e8).astype("float32")      # 원 → 억원
    ds = Dataset(name=name, C=adj["C"][keep], H=adj["H"][keep], L=adj["L"][keep], O=adj["O"][keep],
                 TV=adj["TV"][keep], meta=meta, index=index, admin=wide["ADMIN"].reindex(index=C.index)[keep].fillna(False),
                 CAP=cap_eok.reindex(index=C.index)[keep],
                 MKT=wide["MKT"].reindex(index=C.index)[keep].astype("float32"))
    ds.notes["source"] = "FinanceData/marcap"
    ds.notes["spac_only_dropped"] = int(n_spac_only)
    return ds, events[events.code.isin(keep)], n_spac_only


# 데이터셋 형식 버전. 만드는 방법이 바뀌면 올린다 → 웹에 남은 예전 데이터셋을 자동으로 다시 만든다
#  2: 시가총액(CAP)·시점별 시장(MKT) 추가
#  3: 스팩은 '그날' 기준으로만 제외(스팩 합병 상장 기업 유지), 대용 지수를 그날 소속 시장 기준으로 계산
FORMAT_VERSION = 3


def dataset_format(path) -> int:
    try:
        with open(os.path.join(path, "_format.txt")) as f:
            return int(f.read().strip() or 0)
    except (OSError, ValueError):
        return 0


def needs_rebuild(path) -> bool:
    return not os.path.isfile(os.path.join(path, "C.parquet")) or dataset_format(path) < FORMAT_VERSION


def write_format(path):
    with open(os.path.join(path, "_format.txt"), "w") as f:
        f.write(str(FORMAT_VERSION))


def ensure_web_dataset(data_dir, name="krx_marcap", markets=("KOSPI", "KOSDAQ"), start="2015-12-01", refresh=False, log=print):
    """데이터 폴더에 name 데이터셋이 없거나 예전 형식이거나 refresh면 marcap을 받아 만든다. 만든 폴더 경로를 반환."""
    p = os.path.join(data_dir, name)
    if not refresh and not needs_rebuild(p):
        return p
    os.makedirs(data_dir, exist_ok=True)
    import fcntl
    with open(os.path.join(data_dir, f"_{name}_build.lock"), "w") as lk:   # 여러 세션이 동시에 받지 않도록 (메모리·호출 절약)
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            if not refresh and not needs_rebuild(p):             # 기다리는 동안 다른 세션이 이미 만들었으면 그대로 쓴다
                return p
            return _ensure_locked(data_dir, name, markets, start, refresh, log)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _ensure_locked(data_dir, name, markets, start, refresh, log):
    p = os.path.join(data_dir, name)
    from .datastore import fetch_snapshot, get_token
    if name == "krx_marcap" and get_token():
        # 공개 marcap 저장소가 사라졌으므로(2026-12, 404) 비공개 저장소의 기준 파일을 먼저 쓴다
        try:
            fetch_snapshot(data_dir, name, log=log)
            _after_build(data_dir, name, p, log)
            return p
        except Exception as e:
            log(f"비공개 저장소 기준 파일 받기 실패: {type(e).__name__}: {e} — 공개 marcap을 시도합니다")
    years = range(pd.Timestamp(start).year, pd.Timestamp.today().year + 1)
    paths = download_years(years, os.path.join(data_dir, "_marcap_cache"), refresh_current=True, log=log)
    ds, events, _ = build_dataset(paths, markets, start, name=name, log=log)
    save_dataset(ds, data_dir)
    events.to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    write_format(p)
    del ds, events
    _after_build(data_dir, name, p, log)
    return p


def _after_build(data_dir, name, p, log):
    for f in ("_provisional.txt", "_krx_extra.parquet"):   # 새로 만들었으니 예전 임시(KRX OPEN API) 자료는 지운다
        try:
            os.remove(os.path.join(p, f))
        except OSError:
            pass
    from .data import release_memory
    release_memory()
    try:                                                # 기준 파일에 아직 없는 최근 거래일은 KRX OPEN API(인증키 있을 때)로 채운다
        from .krx_api import append_days
        append_days(data_dir, name, log=log, max_days=80)
    except Exception as e:                              # 네트워크·인증 실패는 기준 파일 데이터로 계속
        log(f"KRX OPEN API 보충 실패: {type(e).__name__}: {e}")
