"""두 데이터셋(예: marcap 기반 기준 파일 vs KRX 원본으로 새로 만든 것)을 공통 기간·종목에서 패널별로 대조한다.

    python scripts/compare_datasets.py --a-dir ../ppl-data --b-dir /tmp/krxbuild --name krx_marcap
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PPL_LOWMEM"] = "0"
from ppl.data import load_dataset  # noqa: E402


def match(a: pd.DataFrame, b: pd.DataFrame, rtol=1e-6, atol=0.0):
    both = a.notna() & b.notna()
    eq = (np.isclose(a.where(both), b.where(both), rtol=rtol, atol=atol) & both.values)
    nan_mismatch = int((a.isna() ^ b.isna()).values.sum())
    n = int(both.values.sum())
    bad = both & ~pd.DataFrame(eq, index=a.index, columns=a.columns)
    by_code = bad.sum().sort_values(ascending=False)
    return {"비교 칸": n, "일치율(%)": round(100 * eq.sum() / max(n, 1), 5), "한쪽만 값 있음": nan_mismatch,
            "불일치 많은 종목": {k: int(v) for k, v in by_code[by_code > 0].head(8).items()}}


def compare(a_dir, b_dir, name):
    A, B = load_dataset(name, a_dir), load_dataset(name, b_dir)
    end = min(A.C.index[-1], B.C.index[-1])
    idx = A.C.index[A.C.index <= end].intersection(B.C.index)
    ca, cb = set(A.C.columns), set(B.C.columns)
    cols = sorted(ca & cb)
    rep = {"A 기간": f"{A.C.index[0].date()}~{A.C.index[-1].date()}", "B 기간": f"{B.C.index[0].date()}~{B.C.index[-1].date()}",
           "공통 비교 기간": f"{idx[0].date()}~{idx[-1].date()} ({len(idx)}일)",
           "A만 있는 날": [str(d.date()) for d in A.C.index[A.C.index <= end].difference(B.C.index)][:10],
           "B만 있는 날(공통 기간 안)": [str(d.date()) for d in B.C.index[B.C.index <= end].difference(A.C.index)][:10],
           "종목 수 A/B/공통": [len(ca), len(cb), len(cols)], "A만 있는 종목": sorted(ca - cb)[:10], "B만 있는 종목": sorted(cb - ca)[:10]}
    sl = lambda X, k: getattr(X, k).reindex(index=idx, columns=cols).astype("float64")
    for k in ("C", "O", "H", "L"):
        rep[f"가격 {k}"] = match(sl(A, k), sl(B, k))
    ra = sl(A, "C").pct_change(fill_method=None)
    rb = sl(B, "C").pct_change(fill_method=None)
    rep["일간 수익률 (차이 ≤ 1e-9)"] = match(ra, rb, rtol=0, atol=1e-9)
    rep["거래대금 TV"] = match(sl(A, "TV"), sl(B, "TV"), rtol=1e-6)
    rep["시가총액 CAP"] = match(sl(A, "CAP"), sl(B, "CAP"), rtol=1e-6)
    rep["시장 MKT"] = match(sl(A, "MKT"), sl(B, "MKT"))
    adm_a = A.admin.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    adm_b = B.admin.reindex(index=idx, columns=cols).fillna(False).astype(bool)
    rep["관리종목 표시 일치율(%)"] = round(100 * float((adm_a == adm_b).values.mean()), 5)
    for c in ("KOSPI", "KOSDAQ", "BENCH"):
        if c in A.index.columns and c in B.index.columns:
            x = A.index[c].reindex(idx).pct_change(); y = B.index[c].reindex(idx).pct_change()
            rep[f"지수 {c} 일간 수익률 최대 차이"] = float((x - y).abs().max())
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--name", default="krx_marcap")
    a = ap.parse_args()
    print(json.dumps(compare(a.a_dir, a.b_dir, a.name), ensure_ascii=False, indent=1, default=str))
