"""marcap(FinanceData/marcap) 공개 데이터셋 → 표준 데이터셋 (로그인 불필요, 상장폐지 포함).

marcap은 KRX '전 종목 시세'를 매일 쌓은 공개 저장소입니다 (https://github.com/FinanceData/marcap).
각 날짜에 그날 상장돼 있던 종목이 모두 들어 있어 상장폐지 종목이 자연히 포함되고,
시가·고가·저가·종가·거래대금·등락률·소속부(관리종목 여부)를 제공합니다.

사용 예:
  # 1) marcap 저장소의 필요한 연도만 받기 (약 270MB)
  git clone --depth 1 --filter=blob:none --sparse https://github.com/FinanceData/marcap.git marcap
  cd marcap && git sparse-checkout set --no-cone "/data/marcap-201[5-9].parquet" "/data/marcap-202*.parquet" && cd ..
  # 2) KOSPI+KOSDAQ 표준 데이터셋 만들기 (지수·TR 벤치마크는 DataGuide 데이터셋에서 가져와 이후 구간을 이어 붙임)
  python scripts/collect_marcap.py --marcap-dir marcap/data --markets KOSPI KOSDAQ --name krx_marcap \
      --index-from data/kospi_delisted --validate-with data/kospi_delisted
  # 업데이트: cd marcap && git pull && cd .. 후 2)를 다시 실행

수정주가: ppl/krx.py 의 등락률(기준가 대비) 방식. 권리 변동 로그는 data/<이름>/corporate_actions.csv.
"""
from __future__ import annotations
import argparse, glob, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ppl.data import Dataset, save_dataset, load_dataset, DATA_DIR
from ppl.krx import long_to_panels, adjust_panels, validate_against, cap_weighted_index, normalize_code

MARKET_MAP = {"KOSPI": ["KOSPI"], "KOSDAQ": ["KOSDAQ", "KOSDAQ GLOBAL"]}


def load_marcap(marcap_dir, start, end, markets):
    files = sorted(glob.glob(os.path.join(marcap_dir, "marcap-*.parquet")))
    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    files = [f for f in files if int(os.path.basename(f)[7:11]) in years]
    if not files:
        raise FileNotFoundError(f"{marcap_dir}에 marcap-YYYY.parquet 파일이 없습니다.")
    cols = ["Date", "Code", "Name", "Market", "Dept", "Open", "High", "Low", "Close", "Volume", "Amount",
            "ChangesRatio", "Marcap"]
    df = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df[(df.Date >= pd.Timestamp(start)) & (df.Date <= pd.Timestamp(end))]
    allowed = sum((MARKET_MAP[m] for m in markets), [])
    df = df[df.Market.isin(allowed)].copy()
    df["Code"] = df["Code"].map(normalize_code)
    df["MarketStd"] = df["Market"].map({v: k for k, vs in MARKET_MAP.items() for v in vs})
    return df


def build(marcap_dir, markets, start, end, name, out_dir=DATA_DIR, index_from=None, validate_with=None,
          keep_spac=False, threshold=0.01, log=print):
    df = load_marcap(marcap_dir, start, end, markets)
    log(f"marcap 행 {len(df):,} · {df.Date.min().date()} ~ {df.Date.max().date()} · 종목 {df.Code.nunique():,}")
    raw = long_to_panels(df)
    adj, events = adjust_panels(raw, threshold)
    cols = adj["C"].columns
    last = df.sort_values("Date").groupby("Code").last()
    market = df.groupby("Code")["MarketStd"].agg(lambda s: s.value_counts().index[0])   # 가장 오래 속한 시장
    meta = pd.DataFrame({"name": last["Name"].reindex(cols), "market": market.reindex(cols)})
    dept = df.pivot_table(index="Date", columns="Code", values="Dept", aggfunc="last").reindex(index=adj["C"].index, columns=cols)
    admin = dept.fillna("").apply(lambda s: s.str.contains("관리종목|투자주의환기")).astype(bool)
    if not keep_spac:
        spac_codes = df.loc[df["Name"].str.contains("스팩", na=False) | df["Dept"].fillna("").str.contains("SPAC"), "Code"].unique()
        cols = cols.difference(spac_codes)
        meta = meta.loc[cols]
        log(f"스팩 {len(spac_codes)}종목 제외")
    # 지수: 시가총액 가중 대용지수 + (선택) 기존 데이터셋 지수에 이어 붙이기
    proxy = pd.DataFrame({m: cap_weighted_index(df, MARKET_MAP[m]) for m in markets})
    idx = proxy.copy()
    if "KOSPI" in idx:
        idx["BENCH"] = idx["KOSPI"]
    if index_from:
        ref = pd.read_parquet(os.path.join(index_from, "index.parquet"))
        ref.index = pd.to_datetime(ref.index)
        for c in ref.columns:
            base = ref[c].dropna()
            pm = "KOSDAQ" if c == "KOSDAQ" and "KOSDAQ" in proxy else ("KOSPI" if "KOSPI" in proxy else proxy.columns[0])
            s = base.reindex(idx.index.union(base.index)).loc[idx.index.min():]
            lastd = base.index.max()
            after = proxy.index[proxy.index > lastd]
            if len(after) and lastd in proxy.index:
                s.loc[after] = base.loc[lastd] * proxy.loc[after, pm] / proxy.loc[lastd, pm]
                log(f"지수 {c}: {lastd.date()} 이후 {len(after)}일은 marcap 시가총액 가중 수익률로 이어 붙임")
            idx[c] = s.reindex(idx.index)
    else:
        log("지수: marcap 시가총액 가중 대용지수 사용 (BENCH=KOSPI 대용, 배당 미포함)")
    ds = Dataset(name=name, C=adj["C"][cols], H=adj["H"][cols], L=adj["L"][cols], O=adj["O"][cols],
                 TV=adj["TV"][cols], meta=meta, index=idx, admin=admin[cols])
    save_dataset(ds, out_dir)
    p = os.path.join(out_dir, name)
    events[events.code.isin(cols)].to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    lastv = ds.C.apply(lambda s: s.last_valid_index())
    summ = {"저장": p, "기간": f"{ds.C.index[0].date()} ~ {ds.C.index[-1].date()}", "종목 수": ds.C.shape[1],
            "시장별": meta["market"].value_counts().to_dict(),
            "중도 자료 종료(상폐 등)": int((lastv < ds.C.index[-1] - pd.Timedelta(days=20)).sum()),
            "권리 변동 조정 건수": int(events.code.isin(cols).sum()),
            "관리종목·투자주의환기 지정 종목-일": int(ds.admin.values.sum())}
    if validate_with:
        ref = load_dataset(os.path.basename(validate_with.rstrip("/\\")), os.path.dirname(validate_with.rstrip("/\\")) or ".")
        summ["검증(다른 출처 수정주가와 비교)"] = validate_against(ds.C, ref.C)
    for k, v in summ.items():
        log(f"{k}: {v}")
    return ds, events, summ


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--marcap-dir", required=True, help="marcap-YYYY.parquet 파일이 있는 폴더 (예: marcap/data)")
    ap.add_argument("--markets", nargs="+", default=["KOSPI", "KOSDAQ"], choices=["KOSPI", "KOSDAQ"])
    ap.add_argument("--start", default="2015-12-01")
    ap.add_argument("--end", default="2100-01-01")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=DATA_DIR)
    ap.add_argument("--index-from", default=None)
    ap.add_argument("--validate-with", default=None)
    ap.add_argument("--keep-spac", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.01)
    a = ap.parse_args()
    build(a.marcap_dir, a.markets, a.start, a.end, a.name, a.out, a.index_from, a.validate_with, a.keep_spac, a.threshold)


if __name__ == "__main__":
    main()
