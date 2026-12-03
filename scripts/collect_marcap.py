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
from ppl.krx import validate_against

from ppl.marcap import build_dataset


def build(marcap_dir, markets, start, end, name, out_dir=DATA_DIR, index_from=None, validate_with=None,
          keep_spac=False, threshold=0.01, log=print):
    paths = sorted(glob.glob(os.path.join(marcap_dir, "marcap-*.parquet")))
    if not paths:
        raise FileNotFoundError(f"{marcap_dir}에 marcap-YYYY.parquet 파일이 없습니다.")
    years = range(pd.Timestamp(start).year, min(pd.Timestamp(end).year, 2100) + 1)
    paths = [p_ for p_ in paths if int(os.path.basename(p_)[7:11]) in years]
    ds, events, n_spac = build_dataset(paths, markets, start, end, name, keep_spac, threshold, index_from, log)
    if not keep_spac:
        log(f"스팩 {n_spac}종목 제외")
    save_dataset(ds, out_dir)
    from ppl.marcap import write_format
    write_format(os.path.join(out_dir, name))
    p = os.path.join(out_dir, name)
    events.to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    lastv = ds.C.apply(lambda s_: s_.last_valid_index())
    summ = {"저장": p, "기간": f"{ds.C.index[0].date()} ~ {ds.C.index[-1].date()}", "종목 수": ds.C.shape[1],
            "시장별": ds.meta["market"].value_counts().to_dict(),
            "중도 자료 종료(상폐 등)": int((lastv < ds.C.index[-1] - pd.Timedelta(days=20)).sum()),
            "권리 변동 조정 건수": len(events),
            "관리종목·투자주의환기 지정 종목-일": int(ds.admin.values.sum())}
    if not index_from:
        log("지수: marcap 시가총액 가중 대용지수 (가격지수, 배당 미포함). BENCH = KOSPI 대용")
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
