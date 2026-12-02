"""KRX 전 종목 일별 시세 수집기 (상장폐지 종목 포함) → 표준 데이터셋.

사용 예 (본인 KRX Data Marketplace 계정 필요, pykrx 1.2.9 로그인 기능 사용):
  # 0) 먼저 최근 5거래일로 로그인·응답 형식 확인
  python scripts/collect_krx.py --markets KOSDAQ --trial 5 --name kq_trial
  python scripts/collect_krx.py --markets KOSDAQ --start 20151230 --name kosdaq_krx \
      --index-from data/kospi_delisted
  # KOSPI도 함께 (시가 포함) 받아 한 데이터셋으로
  python scripts/collect_krx.py --markets KOSPI KOSDAQ --start 20151230 --name krx_all --sector
  # 기존 DataGuide KOSPI 데이터셋에 KOSDAQ만 붙이기
  python scripts/collect_krx.py --markets KOSDAQ --merge-with data/kospi_delisted --name kospi_kosdaq

동작
  1) KOSPI 지수 일봉으로 거래일 목록을 만든다.
  2) 거래일마다 시장별 '전 종목 시세' 1회 조회 → krx_cache/ 에 CSV로 저장 (중단 후 재실행 시 이어받음).
  3) 등락률(기준가 대비)로 권리 변동일을 찾아 수정주가를 만든다 (ppl/krx.py 설명 참고).
  4) 월 1회 업종 분류 스냅샷으로 종목명·업종을 채운다 (--sector).
  5) data/<이름>/ 에 표준 형식으로 저장하고 요약·권리 변동 로그를 남긴다.
"""
from __future__ import annotations
import argparse, getpass, os, sys, threading, time
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ppl.data import Dataset, save_dataset, load_dataset, DATA_DIR
from ppl.krx import snapshots_to_panels, adjust_panels, validate_against, normalize_code

INDEX_TICKERS = {"KOSPI_COMPOSITE": "1001", "KOSPI": "1028", "KOSDAQ": "2203"}   # 코스피, 코스피200, 코스닥150


# ----------------------------------------------------------------------------- 로그인
def login_pykrx():
    """프로젝트 수집 노트북과 같은 방식(pykrx 1.2.9 auth)으로 본인 계정 로그인."""
    import requests
    original = requests.sessions.Session.request
    if not getattr(original, "_krx_timeout_wrapper", False):
        def wrapped(self, *a, **kw):
            kw.setdefault("timeout", (10, 30))
            return original(self, *a, **kw)
        wrapped._krx_timeout_wrapper = True
        requests.sessions.Session.request = wrapped
    from pykrx import stock
    from pykrx.website.comm import auth, webio
    if not os.environ.get("KRX_ID"):
        os.environ["KRX_ID"] = input("KRX 회원 ID: ").strip()
    if not os.environ.get("KRX_PW"):
        os.environ["KRX_PW"] = getpass.getpass("KRX 비밀번호 (표시되지 않음): ")
    lock = threading.RLock()
    webio.get_session = lambda: auth.get_auth_session()

    def ensure(force=False, buffer_seconds=600):
        with lock:
            s = None if force else auth.get_auth_session()
            if s is None or not s.is_valid(buffer_seconds=buffer_seconds):
                s = auth.build_krx_session(os.environ["KRX_ID"], os.environ["KRX_PW"])
                if s is None:
                    raise RuntimeError("KRX 로그인 실패")
                auth.set_auth_session(s)
            return s
    ensure(force=True)
    print("KRX 로그인 완료", flush=True)
    return stock, ensure


# ----------------------------------------------------------------------------- 조회 + 캐시
def _retry(fn, *a, attempts=3, sleep=2.0, **kw):
    last = None
    for i in range(attempts):
        try:
            return fn(*a, **kw)
        except Exception as e:                                   # 네트워크/세션 오류
            last = e
            time.sleep(sleep * (i + 1))
    raise RuntimeError(f"{getattr(fn, '__name__', fn)} 실패: {last}")


def _read_cache(path, numeric=True):
    df = pd.read_csv(path, dtype=str)
    df = df.set_index(df.columns[0])
    df.index = df.index.astype(str).str.zfill(6)
    if numeric:
        df = df.apply(pd.to_numeric, errors="coerce")
    return df


def trading_days(stock, start, end):
    df = _retry(stock.get_index_ohlcv_by_date, start, end, INDEX_TICKERS["KOSPI_COMPOSITE"])
    return [d.strftime("%Y%m%d") for d in pd.DatetimeIndex(df.index)]


def fetch_snapshot(stock, date, market, cache_dir, sleep, ensure=None):
    path = os.path.join(cache_dir, f"ohlcv_{market}_{date}.csv")
    if os.path.isfile(path):
        return _read_cache(path), False
    if ensure:
        ensure()
    df = _retry(stock.get_market_ohlcv, date, market=market)
    if df is None or df.empty:
        raise RuntimeError(f"{date} {market}: 빈 응답")
    need = {"시가", "고가", "저가", "종가", "거래대금", "등락률"}
    if not need.issubset(df.columns):
        raise RuntimeError(f"{date} {market}: 열 부족 {list(df.columns)}")
    df.index = df.index.astype(str).str.zfill(6)
    tmp = path + ".tmp"
    df.to_csv(tmp)
    os.replace(tmp, path)
    time.sleep(sleep)
    return df, True


def fetch_sector(stock, date, market, cache_dir, sleep):
    path = os.path.join(cache_dir, f"sector_{market}_{date}.csv")
    if os.path.isfile(path):
        return _read_cache(path, numeric=False)
    df = _retry(stock.get_market_sector_classifications, date, market)
    df.index = df.index.astype(str).str.zfill(6)
    df.to_csv(path)
    time.sleep(sleep)
    return df


def fetch_index(stock, start, end, cache_dir):
    path = os.path.join(cache_dir, f"index_{start}_{end}.csv")
    if os.path.isfile(path):
        return pd.read_csv(path, index_col=0, parse_dates=True)
    out = {}
    for k, t in (("KOSPI", INDEX_TICKERS["KOSPI"]), ("KOSDAQ", INDEX_TICKERS["KOSDAQ"])):
        try:
            out[k] = _retry(stock.get_index_ohlcv_by_date, start, end, t)["종가"]
        except Exception as e:
            print(f"  지수 {k}({t}) 조회 실패: {e}")
    df = pd.DataFrame(out)
    df.index = pd.DatetimeIndex(df.index)
    df.to_csv(path)
    return df


# ----------------------------------------------------------------------------- 본체
def collect(stock, markets, start, end, name, out_dir=DATA_DIR, cache_dir="krx_cache", sleep=0.4,
            sector=False, keep_spac=False, index_from=None, merge_with=None, validate_with=None,
            threshold=0.01, ensure=None, log=print, trial_days=None):
    os.makedirs(cache_dir, exist_ok=True)
    days = trading_days(stock, start, end)
    if trial_days:
        days = days[-int(trial_days):]
        start = days[0]
        log(f"시험 실행: 최근 {len(days)}거래일만 받습니다.")
    log(f"거래일 {len(days)}일 ({days[0]} ~ {days[-1]}) · 시장 {markets}")
    panels_by_mkt, market_of = {}, {}
    t0 = time.time()
    for m in markets:
        snaps, new = {}, 0
        for j, d in enumerate(days, 1):
            df, fetched = fetch_snapshot(stock, d, m, cache_dir, sleep, ensure)
            snaps[d] = df
            new += fetched
            if j % 100 == 0 or j == len(days):
                el = time.time() - t0
                log(f"  {m} {j}/{len(days)}일 · 새 조회 {new} · {el / 60:.1f}분 경과", )
        p = snapshots_to_panels(snaps)
        panels_by_mkt[m] = p
        for c in p["C"].columns:
            market_of[c] = m
    # 시장 합치기
    keys = ("O", "H", "L", "C", "TV", "R")
    raw = {k: pd.concat([panels_by_mkt[m][k] for m in markets], axis=1) for k in keys}
    raw = {k: v.loc[:, ~v.columns.duplicated()] for k, v in raw.items()}
    adj, events = adjust_panels(raw, threshold)
    # 종목명·업종 (월초 스냅샷)
    names, sec_snaps = {}, {}
    month_days = pd.Series(days, index=pd.to_datetime(days)).groupby(pd.to_datetime(days).to_period("M")).first().tolist()
    if sector:
        for m in markets:
            for d in month_days:
                try:
                    s = fetch_sector(stock, d, m, cache_dir, sleep)
                except Exception as e:
                    log(f"  업종 {m} {d} 실패: {e}")
                    continue
                s.index = [normalize_code(t) for t in s.index]
                if "종목명" in s:
                    names.update(s["종목명"].dropna().to_dict())
                if "업종명" in s:
                    sec_snaps.setdefault(pd.Timestamp(d), {}).update(s["업종명"].dropna().to_dict())
    cols = adj["C"].columns
    missing = [c for c in cols if c not in names]
    for c in missing:
        try:
            nm = stock.get_market_ticker_name(c[1:])
            names[c] = nm if isinstance(nm, str) and nm.strip() else c
        except Exception:
            names[c] = c
    meta = pd.DataFrame({"name": pd.Series(names).reindex(cols), "market": pd.Series(market_of).reindex(cols)})
    if not keep_spac:
        spac = meta.index[meta["name"].fillna("").str.contains("스팩")]
        cols = cols.difference(spac)
        meta = meta.loc[cols]
        log(f"  스팩 {len(spac)}종목 제외")
    sector_df = None
    if sec_snaps:
        s = pd.DataFrame(sec_snaps).T.sort_index()
        sector_df = s.reindex(adj["C"].index, method="ffill").reindex(columns=cols)
    # 지수
    idx = fetch_index(stock, start, end, cache_dir)
    if index_from:
        ref = pd.read_parquet(os.path.join(index_from, "index.parquet"))
        ref.index = pd.to_datetime(ref.index)
        for c in ref.columns:
            idx[c] = ref[c].reindex(idx.index) if c not in idx else idx[c].fillna(ref[c].reindex(idx.index))
    if "BENCH" not in idx:
        idx["BENCH"] = idx.get("KOSPI")
        log("  벤치마크: KOSPI200 가격지수 (TR 아님). --index-from 으로 TR 지수를 가져올 수 있습니다.")
    ds = Dataset(name=name, C=adj["C"][cols], H=adj["H"][cols], L=adj["L"][cols], O=adj["O"][cols],
                 TV=adj["TV"][cols], meta=meta, index=idx, sector=sector_df)
    if merge_with:
        base = load_dataset(os.path.basename(merge_with.rstrip("/")), os.path.dirname(merge_with.rstrip("/")) or ".")
        dup = ds.C.columns.intersection(base.C.columns)
        if len(dup):
            log(f"  기존 데이터셋과 겹치는 {len(dup)}종목은 기존 값을 유지합니다.")
        keep = ds.C.columns.difference(base.C.columns)
        alld = base.C.index.union(ds.C.index)
        cat = lambda a, b: pd.concat([a.reindex(alld), b.reindex(alld)[keep]], axis=1) if b is not None and a is not None else None
        O_base = base.O if base.O is not None else pd.DataFrame(np.nan, index=base.C.index, columns=base.C.columns)
        ds = Dataset(name=name, C=cat(base.C, ds.C), H=cat(base.H, ds.H), L=cat(base.L, ds.L), TV=cat(base.TV, ds.TV),
                     O=cat(O_base, ds.O),
                     meta=pd.concat([base.meta, ds.meta.loc[keep]]),
                     index=base.index.reindex(alld).combine_first(ds.index.reindex(alld)),
                     sector=None)
        if base.O is None:
            log("  기존 데이터셋에는 시가가 없어, 그 종목들은 백테스트에서 HLC3로 체결합니다.")
    save_dataset(ds, out_dir)
    p = os.path.join(out_dir, name)
    events.to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    last = ds.C.apply(lambda s: s.last_valid_index())
    gone = int((last < ds.C.index[-1] - pd.Timedelta(days=20)).sum())
    summary = {"저장": p, "기간": f"{ds.C.index[0].date()} ~ {ds.C.index[-1].date()}", "종목 수": ds.C.shape[1],
               "시장별": ds.meta["market"].value_counts().to_dict(), "중도 자료 종료(상폐 등)": gone,
               "권리 변동 조정 건수": len(events)}
    if validate_with:
        ref = load_dataset(os.path.basename(validate_with.rstrip("/")), os.path.dirname(validate_with.rstrip("/")) or ".")
        summary["검증(다른 출처 수정주가와 비교)"] = validate_against(adj["C"], ref.C)
    for k, v in summary.items():
        log(f"{k}: {v}")
    return ds, events, summary


def main():
    today = datetime.now(ZoneInfo("Asia/Seoul")).strftime("%Y%m%d")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--markets", nargs="+", default=["KOSDAQ"], choices=["KOSPI", "KOSDAQ"])
    ap.add_argument("--start", default="20151230")
    ap.add_argument("--end", default=today)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--cache", default="krx_cache")
    ap.add_argument("--sleep", type=float, default=0.4, help="새 조회 사이 대기(초)")
    ap.add_argument("--sector", action="store_true", help="월초 업종 분류·종목명 스냅샷 수집")
    ap.add_argument("--keep-spac", action="store_true", help="스팩 종목도 포함")
    ap.add_argument("--index-from", default=None, help="index.parquet를 가져올 기존 데이터셋 폴더 (TR 벤치마크 등)")
    ap.add_argument("--merge-with", default=None, help="이 데이터셋에 새로 받은 종목을 합쳐 저장")
    ap.add_argument("--validate-with", default=None, help="수정주가를 비교할 기존 데이터셋 폴더 (예: DataGuide KOSPI)")
    ap.add_argument("--threshold", type=float, default=0.01, help="권리 변동 판정 임계값 (기준가/직전종가 − 1)")
    ap.add_argument("--trial", type=int, default=None, metavar="N", help="최근 N거래일만 받아 로그인·응답 형식을 먼저 확인")
    a = ap.parse_args()
    stock, ensure = login_pykrx()
    collect(stock, a.markets, a.start, a.end, a.name, a.out, a.cache, a.sleep, a.sector, a.keep_spac,
            a.index_from, a.merge_with, a.validate_with, a.threshold, ensure=ensure, trial_days=a.trial)


if __name__ == "__main__":
    main()
