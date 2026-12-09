"""월간 기준 파일 갱신: 비공개 저장소의 기준 파일 + KRX OPEN API 보충분을 합쳐 snapshot 브랜치를 새로 올린다.

실행일 규칙: 매월 5일. 5일이 주말·공휴일·KRX 휴장일이면 그 직후 영업일. (정기 작업은 5~12일 매일 이 스크립트를
부르고, 스크립트가 '오늘이 실행일 이후이고 이번 달에 아직 안 했는지'를 판단한다 → 앞선 실행이 실패해도 다음 날 다시 시도.)

    python scripts/monthly_snapshot.py                 # 규칙대로 (실행일이 아니거나 이미 했으면 건너뜀)
    python scripts/monthly_snapshot.py --force         # 날짜 규칙·중복 확인 없이 지금 갱신
    python scripts/monthly_snapshot.py --dry-run       # 받고·채우고·점검만, 올리지 않음

KRX 인증키: 환경변수 KRX_API_KEY, 또는 클라우드 환경의 네트워크 시크릿(KRX_API_KEY_VIA_PROXY=1, 키가 세션 안에 없음).
종료 코드: 0 성공·건너뜀, 2 인증키 없음, 3 점검 실패(올리지 않음).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from ppl.datastore import BRANCH, REPO_DEFAULT  # noqa: E402

KST = dt.timezone(dt.timedelta(hours=9))


def krx_holidays(years):
    """KRX 휴장일 근사: 법정 공휴일(holidays 패키지, 대체공휴일·선거일 포함) + 연말 휴장(12/31)."""
    try:
        import holidays
        hs = set(holidays.KR(years=years).keys())
    except ImportError:
        print("경고: holidays 패키지가 없어 주말만 휴일로 봅니다 (pip install holidays)")
        hs = set()
    hs |= {dt.date(y, 12, 31) for y in years}
    return hs


def is_business_day(d: dt.date, hs) -> bool:
    return d.weekday() < 5 and d not in hs


def run_day(year, month, hs) -> dt.date:
    d = dt.date(year, month, 5)
    while not is_business_day(d, hs):
        d += dt.timedelta(days=1)
    return d


def expected_trading_days(after: dt.date, upto: dt.date, hs):
    d, out = after + dt.timedelta(days=1), []
    while d <= upto:
        if is_business_day(d, hs):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--name", default="krx_marcap")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--today", help="시험용 오늘 날짜 YYYY-MM-DD (KST)")
    a = ap.parse_args()
    now = dt.datetime.now(KST)
    today = dt.date.fromisoformat(a.today) if a.today else now.date()
    hs = krx_holidays([today.year - 1, today.year, today.year + 1])
    rd = run_day(today.year, today.month, hs)
    report = {"today": str(today), "run_day": str(rd)}
    if not a.force and today < rd:
        report["result"] = "건너뜀: 이번 달 실행일 전"
        print(json.dumps(report, ensure_ascii=False)); return 0

    from ppl.krx_api import append_days, get_key, provisional_dates
    if not get_key():
        report["result"] = "실패: KRX 인증키 없음 (KRX_API_KEY 또는 네트워크 시크릿 + KRX_API_KEY_VIA_PROXY=1)"
        print(json.dumps(report, ensure_ascii=False)); return 2

    work = tempfile.mkdtemp()
    try:
        repo_dir = os.path.join(work, "repo")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", BRANCH, f"https://github.com/{a.repo}", repo_dir], check=True)
        with open(os.path.join(repo_dir, a.name, "manifest.json"), encoding="utf-8") as f:
            old = json.load(f)
        report["before"] = {"tag": old.get("tag"), "end": old.get("end"), "published": old.get("published")}
        if not a.force and str(old.get("published", ""))[:7] == today.strftime("%Y-%m"):
            report["result"] = "건너뜀: 이번 달 이미 갱신함"
            print(json.dumps(report, ensure_ascii=False)); return 0
        data_dir = os.path.join(work, "data")
        os.makedirs(data_dir)
        shutil.move(os.path.join(repo_dir, a.name), os.path.join(data_dir, a.name))
        os.remove(os.path.join(data_dir, a.name, "manifest.json"))

        logs = []
        got = []
        for _ in range(20):                                    # 밀린 날이 많아도 40일씩 끝까지
            g = append_days(data_dir, a.name, log=logs.append, max_days=40,
                            now=pd.Timestamp(now.replace(tzinfo=None)))
            if not g:
                break
            got += g
        report["appended"] = got

        # --- 점검 (하나라도 어긋나면 올리지 않는다) ---
        os.environ["PPL_LOWMEM"] = "0"
        from ppl.data import load_dataset
        ds = load_dataset(a.name, data_dir)
        old_end = dt.date.fromisoformat(old["end"])
        upto = (now - dt.timedelta(days=1 if now.hour >= 8 else 2)).date()
        exp = expected_trading_days(old_end, upto, hs)
        have = {d.date() for d in ds.C.index if d.date() > old_end}
        problems = []
        missing = [str(d) for d in exp if d not in have]
        unexpected = [str(d) for d in sorted(have) if d not in set(exp)]
        if missing:
            problems.append(f"채우지 못한 영업일 {missing}")
        if unexpected:
            report["note_unexpected_days"] = unexpected          # 휴일 달력에 없던 거래일(드묾) — 기록만
        if ds.C.index.duplicated().any() or not ds.C.index.is_monotonic_increasing:
            problems.append("날짜 중복·역순")
        new = ds.C.loc[ds.C.index.date > old_end]
        if len(new):
            n_rows = new.notna().sum(axis=1)
            if (n_rows < 2000).any():
                problems.append(f"종목 수가 적은 날 {n_rows[n_rows < 2000].to_dict()}")
            ret = ds.C.pct_change(fill_method=None).loc[new.index]
            med = ret.abs().median(axis=1)
            if (med > 0.08).any():
                problems.append(f"일간 수익률 중앙값이 비정상인 날 {med[med > 0.08].round(3).to_dict()}")
            if (ret.abs() > 0.31).sum().sum() > 0:                 # 가격제한폭 ±30% 초과 (신규상장 첫날 제외 위해 전일 값 있는 것만)
                big = ret.abs() > 0.31
                report["note_over_30pct"] = int(big.sum().sum())
        report["checks"] = {"expected_days": len(exp), "filled_days": len(have), "problems": problems}
        if problems:
            report["result"] = "실패: 점검에서 문제 발견 — 올리지 않음"
            report["log"] = logs[-10:]
            print(json.dumps(report, ensure_ascii=False, default=str)); return 3
        if not got:
            report["result"] = "건너뜀: 새로 채울 거래일 없음"
            print(json.dumps(report, ensure_ascii=False)); return 0
        if a.dry_run:
            report["result"] = "점검 통과 (dry-run, 올리지 않음)"
            print(json.dumps(report, ensure_ascii=False, default=str)); return 0
        from scripts.publish_snapshot import publish
        man = publish(data_dir, a.name, a.repo, fold=True,
                      extra={"published": str(today), "folded_krx_days": got,
                             "source": "FinanceData/marcap (2026-12 삭제) 기반 krx_marcap + KRX OPEN API 일별매매정보"})
        report["after"] = {"tag": man["tag"], "end": man["end"], "n_days": man["n_days"], "n_codes": man["n_codes"]}
        report["result"] = "성공"
        print(json.dumps(report, ensure_ascii=False, default=str)); return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
