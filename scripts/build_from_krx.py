"""KRX OPEN API 원본(비공개 데이터 저장소 raw/)으로 krx_marcap 데이터셋을 만든다.

원본은 marcap과 같은 열 이름으로 저장돼 있어, marcap으로 만들던 것과 같은 구축 코드(ppl.marcap.build_dataset)를
그대로 쓴다: 상장폐지 포함, 시점별 시장, 스팩 제외, 권리변동 소급 수정주가, 시총 가중 대용지수.

    python scripts/build_from_krx.py --raw-dir ../ppl-data-repo/raw --out-dir /tmp/krxbuild
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PPL_LOWMEM", "0")

from ppl.data import save_dataset  # noqa: E402
from ppl.marcap import build_dataset, write_format  # noqa: E402


INDEX_MAP = {"KOSPI": "코스피 200", "KOSDAQ": "코스닥 150", "BENCH": "코스피 200"}   # 예전 DataGuide 지수 파일과 같은 구성
# (DataGuide의 BENCH는 '코스피 200 TR'이었으나 KRX OPEN API 시리즈 지수에 TR이 없어 가격지수로 둔다 → 벤치마크 수익률이 배당만큼 낮음)


def index_ref(raw_dir, tmp):
    """raw/index-*.parquet·daily_index/*.parquet → build_dataset(index_from=)이 읽는 index.parquet. 없으면 None (대용지수 사용)."""
    import pandas as pd
    fs = sorted(glob.glob(os.path.join(raw_dir, "index-*.parquet"))) + sorted(glob.glob(os.path.join(raw_dir, "daily_index", "*.parquet")))
    if not fs:
        return None
    df = pd.concat([pd.read_parquet(f, columns=["Date", "Name", "Close"]) for f in fs], ignore_index=True)
    wide = df.drop_duplicates(["Date", "Name"], keep="last").pivot(index="Date", columns="Name", values="Close")
    ref = pd.DataFrame({k: wide[v] for k, v in INDEX_MAP.items() if v in wide.columns}).sort_index()
    ref.index = pd.to_datetime(ref.index)
    os.makedirs(tmp, exist_ok=True)
    ref.to_parquet(os.path.join(tmp, "index.parquet"))
    return tmp


def raw_paths(raw_dir):
    return sorted(glob.glob(os.path.join(raw_dir, "krx-*.parquet"))) + sorted(glob.glob(os.path.join(raw_dir, "daily", "*.parquet")))


def build(raw_dir, out_dir, name="krx_marcap", start="2015-12-01", log=print):
    paths = raw_paths(raw_dir)
    if not paths:
        raise SystemExit(f"원본이 없습니다: {raw_dir}")
    t = time.time()
    import tempfile
    ix = index_ref(raw_dir, tempfile.mkdtemp())
    ds, events, n_spac = build_dataset(paths, ("KOSPI", "KOSDAQ"), start, name=name, log=log, index_from=ix)
    save_dataset(ds, out_dir)
    p = os.path.join(out_dir, name)
    events.to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    write_format(p)
    info = {"name": name, "files": len(paths), "start": str(ds.C.index[0].date()), "end": str(ds.C.index[-1].date()),
            "n_days": int(len(ds.C)), "n_codes": int(ds.C.shape[1]), "events": int(len(events)), "spac_only": int(n_spac),
            "index": "KRX 시리즈 지수(코스피 200·코스닥 150)" if ix else "시가총액 가중 대용지수",
            "sec": round(time.time() - t, 1)}
    log(json.dumps(info, ensure_ascii=False))
    return p, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default="krx_marcap")
    a = ap.parse_args()
    build(a.raw_dir, a.out_dir, a.name)
