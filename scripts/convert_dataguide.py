"""DataGuide 시계열 엑셀 → 표준 데이터셋 폴더 변환.

사용 예:
  python scripts/convert_dataguide.py --kospi 코스피_상폐포함_raw_20261111_1.xlsx 코스피_상폐포함_raw_20261111_2.xlsx 코스피_상폐포함_raw_20261111_3.xlsx \
      --index 코스피_코스닥_지수_work.xlsx --name kospi_delisted
  python scripts/convert_dataguide.py --krx300 krx300_팩터_raw_1.xlsx --index 코스피_코스닥_지수_work.xlsx \
      --kospi-codes data/kospi_delisted/meta.parquet --name krx300

엑셀 형식: 8행 Code, 9행 Name, 14행 'D A T E', 15행부터 데이터 (DataGuide 기본 출력).
시트명: 종가 / 시가 / 고가 / 저가 / 거래대금(십억원) / 업종명. 거래대금은 억원으로 바꿔 저장한다.
"""
import argparse, os, sys
import numpy as np, pandas as pd, openpyxl
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppl.data import Dataset, save_dataset, DATA_DIR

SHEETS = {"종가": "C", "시가": "O", "고가": "H", "저가": "L", "거래대금": "TV", "업종명": "sector", "시총": "CAP"}
INDEX_MAP = {"코스피 200": "KOSPI", "코스닥 150": "KOSDAQ", "코스피 200 TR": "BENCH"}


def read_sheet(path, ws):
    rows = list(ws.iter_rows(values_only=True))
    codes, names = rows[7][1:], rows[8][1:]
    data = [r for r in rows[14:] if r[0] is not None]
    df = pd.DataFrame([r[1:] for r in data], index=pd.to_datetime([r[0] for r in data]), columns=list(codes))
    df = df.loc[:, [isinstance(c, str) for c in df.columns]]
    return df, {c: n for c, n in zip(codes, names) if isinstance(c, str)}


def read_book(paths):
    out, names = {}, {}
    for p in paths:
        wb = openpyxl.load_workbook(p, read_only=True)
        for ws in wb.worksheets:
            if ws.title in SHEETS:
                df, nm = read_sheet(p, ws)
                out[SHEETS[ws.title]] = df
                names.update(nm)
                print("  읽음:", os.path.basename(p), ws.title, df.shape)
    return out, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kospi", nargs="*", default=[], help="KOSPI(상폐 포함) 엑셀들")
    ap.add_argument("--kosdaq", nargs="*", default=[], help="KOSDAQ(상폐 포함) 엑셀들")
    ap.add_argument("--krx300", nargs="*", default=[], help="시장 혼합 엑셀 (시장 구분은 --kospi-codes로)")
    ap.add_argument("--kospi-codes", default=None, help="KOSPI 종목코드 목록이 든 meta.parquet (혼합 엑셀용)")
    ap.add_argument("--index", required=True, help="지수 엑셀 (코스피 200, 코스닥 150, 코스피 200 TR 열)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default=DATA_DIR)
    a = ap.parse_args()

    panels, names, market = {}, {}, {}
    for paths, mk in ((a.kospi, "KOSPI"), (a.kosdaq, "KOSDAQ"), (a.krx300, None)):
        if not paths:
            continue
        b, nm = read_book(paths)
        names.update(nm)
        if mk is None:
            kc = set(pd.read_parquet(a.kospi_codes).index) if a.kospi_codes else set()
            for c in b["C"].columns:
                market[c] = "KOSPI" if c in kc else "KOSDAQ"
        else:
            for c in b["C"].columns:
                market[c] = mk
        for k, df in b.items():
            panels[k] = df if k not in panels else pd.concat([panels[k], df], axis=1)
    for k in ("C", "O", "H", "L", "TV", "CAP"):
        if k in panels:
            panels[k] = panels[k].apply(pd.to_numeric, errors="coerce").astype("float64")
    if "TV" in panels:
        panels["TV"] = panels["TV"] * 10.0                     # 십억원 -> 억원
    if "CAP" in panels:
        panels["CAP"] = panels["CAP"] * 10.0                   # 십억원 -> 억원 (DataGuide 시총 단위가 십억원일 때)
    wb = openpyxl.load_workbook(a.index, read_only=True)
    idx, inm = read_sheet(a.index, wb.worksheets[0])
    idx.columns = [inm[c] for c in idx.columns]
    idx = idx.apply(pd.to_numeric, errors="coerce")
    idx = idx[[c for c in INDEX_MAP if c in idx]].rename(columns=INDEX_MAP)
    cols = panels["C"].columns
    meta = pd.DataFrame({"name": pd.Series(names).reindex(cols), "market": pd.Series(market).reindex(cols)})
    ds = Dataset(name=a.name, C=panels["C"], H=panels["H"], L=panels["L"], TV=panels["TV"], O=panels.get("O"),
                 sector=panels.get("sector"), meta=meta, index=idx, CAP=panels.get("CAP"))
    save_dataset(ds, a.out)
    print("저장:", os.path.join(a.out, a.name), meta.market.value_counts().to_dict())


if __name__ == "__main__":
    main()
