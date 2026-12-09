"""데이터셋 기준 파일(스냅샷)을 비공개 데이터 저장소의 snapshot 브랜치에 올린다. 웹 앱은 재시작 때 이 브랜치에서 받는다.

    python scripts/publish_snapshot.py --data-dir ../ppl-data --name krx_marcap            # 그대로 올리기
    python scripts/publish_snapshot.py --data-dir ../ppl-data --name krx_marcap --fold     # KRX OPEN API 보충분을 합쳐서 올리기

- 매번 이력 없는 커밋 하나로 snapshot 브랜치를 덮어쓴다(강제 푸시). 그래서 갱신해도 저장소 크기가 쌓이지 않는다
  (GitHub 권장: 저장소 1GB 미만, 파일 100MiB 미만 — 가장 큰 파일이 약 35MB).
- main 브랜치(README)는 건드리지 않는다. 데이터는 공개 저장소(price-pattern-lab)에 절대 올리지 않는다.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ppl.datastore import BRANCH, REPO_DEFAULT, build_manifest  # noqa: E402


def fold_extra(data_dir, name, out_dir):
    """_krx_extra.parquet(임시 보충 행)를 패널에 합친 데이터셋을 out_dir/name에 쓴다."""
    os.environ["PPL_LOWMEM"] = "0"
    from ppl.data import load_dataset, save_dataset
    src = os.path.join(data_dir, name)
    ds = load_dataset(name, data_dir)
    save_dataset(ds, out_dir)
    for fn in ("corporate_actions.csv", "_format.txt"):
        if os.path.isfile(os.path.join(src, fn)):
            shutil.copy2(os.path.join(src, fn), os.path.join(out_dir, name, fn))
    return os.path.join(out_dir, name)


def git(*args, cwd):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--name", default="krx_marcap")
    ap.add_argument("--repo", default=REPO_DEFAULT)
    ap.add_argument("--fold", action="store_true", help="KRX OPEN API 보충분을 합쳐서 올린다")
    a = ap.parse_args()
    if a.repo.lower().endswith("price-pattern-lab"):
        sys.exit("공개 저장소에는 데이터를 올리지 않습니다.")
    tmp = tempfile.mkdtemp()
    try:
        path = fold_extra(a.data_dir, a.name, os.path.join(tmp, "fold")) if a.fold else os.path.join(a.data_dir, a.name)
        man = build_manifest(path, a.name, tag="")
        man["tag"] = f"{a.name}-{man['end'].replace('-', '')}"
        work = os.path.join(tmp, "repo")
        os.makedirs(os.path.join(work, a.name))
        for fn in man["files"]:
            shutil.copy2(os.path.join(path, fn), os.path.join(work, a.name, fn))
        with open(os.path.join(work, a.name, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(man, f, ensure_ascii=False, indent=1)
        with open(os.path.join(work, "README.md"), "w", encoding="utf-8") as f:
            f.write(f"# 데이터 기준 파일 (비공개)\n\n{a.name}: {man['start']} ~ {man['end']} · {man['n_days']}거래일 · "
                    f"{man['n_codes']}종목 (상장폐지 포함)\n\n원천: {man['source']}"
                    + (" + KRX OPEN API 보충분" if a.fold else "") +
                    "\n\nPrice Pattern Lab 웹 앱이 재시작 때 읽기 전용 토큰으로 받는다. 이 브랜치는 갱신 때마다 덮어쓴다.\n")
        git("init", "-q", "-b", BRANCH, cwd=work)
        git("add", "-A", cwd=work)
        git("commit", "-q", "-m", f"{man['tag']} 기준 파일", cwd=work)
        git("push", "-f", f"https://github.com/{a.repo}", f"{BRANCH}:{BRANCH}", cwd=work)
        print(f"올림: {a.repo}@{BRANCH} {man['tag']} ({sum(v['bytes'] for v in man['files'].values()) / 1e6:.0f}MB)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
