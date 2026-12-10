"""KRX 원본(raw/)에 새 거래일이 생겼으면 데이터셋을 처음부터 다시 만들어 기준 파일(snapshot 브랜치)로 올린다.
비공개 데이터 저장소의 GitHub Actions(매일 수집 워크플로)가 부른다. 매번 원본 전체에서 다시 만들므로
권리변동 소급 수정주가가 항상 '한 번에 전체 구축'한 것과 같다.

    python scripts/krx_daily_publish.py --raw-dir raw --old-manifest old_manifest.json [--force]
종료 코드: 0 올림·건너뜀, 3 점검 실패(올리지 않음)
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import shutil
import sys
import tempfile

import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_from_krx import build  # noqa: E402
from scripts.publish_snapshot import publish  # noqa: E402


def latest_raw_day(raw_dir) -> dt.date:
    days = [dt.datetime.strptime(os.path.basename(f)[:8], "%Y%m%d").date() for f in glob.glob(os.path.join(raw_dir, "daily", "*.parquet"))]
    for f in glob.glob(os.path.join(raw_dir, "krx-*.parquet")):
        col = pq.read_table(f, columns=["Date"]).column("Date")
        days.append(max(col.to_pylist()).date())
    return max(days)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--old-manifest", default="")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    old = {}
    if a.old_manifest and os.path.isfile(a.old_manifest):
        old = json.load(open(a.old_manifest, encoding="utf-8"))
    latest = latest_raw_day(a.raw_dir)
    rep = {"원본 마지막 날": str(latest), "기존 기준 파일": {k: old.get(k) for k in ("tag", "end", "n_days", "n_codes", "source")}}
    from_krx = "KRX OPEN API" in str(old.get("source", ""))
    has_idx = bool(glob.glob(os.path.join(a.raw_dir, "index-*.parquet")))
    idx_ok = (not has_idx) or str(old.get("index", "")).startswith("KRX 시리즈")
    if not a.force and from_krx and idx_ok and old.get("end") and str(latest) <= old["end"]:
        rep["결과"] = "건너뜀: 새 거래일 없음"
        print(json.dumps(rep, ensure_ascii=False)); return 0
    out = tempfile.mkdtemp()
    try:
        path, info = build(a.raw_dir, out)
        rep["새 구축"] = info
        problems = []
        if info["end"] != str(latest):
            problems.append(f"구축 마지막 날 {info['end']} ≠ 원본 마지막 날 {latest}")
        if old.get("n_days") and info["n_days"] < int(old["n_days"]):
            problems.append(f"거래일 수가 줄었음 {old['n_days']} → {info['n_days']}")
        if old.get("n_codes") and info["n_codes"] < 0.98 * int(old["n_codes"]):
            problems.append(f"종목 수가 크게 줄었음 {old['n_codes']} → {info['n_codes']}")
        if problems:
            rep["결과"] = "실패: 점검 문제 — 올리지 않음"; rep["문제"] = problems
            print(json.dumps(rep, ensure_ascii=False)); return 3
        kw = {"repo": a.repo} if a.repo else {}
        man = publish(out, "krx_marcap", fold=False, extra={
            "published": str(dt.date.today()), "source": "KRX OPEN API 일별매매정보 원본(raw/)으로 전체 구축",
            "events": info["events"], "index": info["index"]}, **kw)
        rep["결과"] = f"올림: {man['tag']} ({man['start']} ~ {man['end']}, {man['n_days']}일, {man['n_codes']}종목)"
        print(json.dumps(rep, ensure_ascii=False)); return 0
    finally:
        shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
