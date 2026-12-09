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


def raw_paths(raw_dir):
    return sorted(glob.glob(os.path.join(raw_dir, "krx-*.parquet"))) + sorted(glob.glob(os.path.join(raw_dir, "daily", "*.parquet")))


def build(raw_dir, out_dir, name="krx_marcap", start="2015-12-01", log=print):
    paths = raw_paths(raw_dir)
    if not paths:
        raise SystemExit(f"원본이 없습니다: {raw_dir}")
    t = time.time()
    ds, events, n_spac = build_dataset(paths, ("KOSPI", "KOSDAQ"), start, name=name, log=log)
    save_dataset(ds, out_dir)
    p = os.path.join(out_dir, name)
    events.to_csv(os.path.join(p, "corporate_actions.csv"), index=False, encoding="utf-8-sig")
    write_format(p)
    info = {"name": name, "files": len(paths), "start": str(ds.C.index[0].date()), "end": str(ds.C.index[-1].date()),
            "n_days": int(len(ds.C)), "n_codes": int(ds.C.shape[1]), "events": int(len(events)), "spac_only": int(n_spac),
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
