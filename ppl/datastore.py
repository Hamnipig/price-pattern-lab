"""비공개 GitHub 저장소에 올려 둔 데이터셋 기준 파일(스냅샷)을 받는다.

공개 marcap 저장소(FinanceData/marcap)가 2026-12 GitHub에서 사라져(404) 웹 앱이 재시작 뒤 데이터를 다시
만들 수 없게 됐다. 그래서 marcap으로 만들어 둔 krx_marcap 데이터셋을 비공개 저장소의 snapshot 브랜치에 올려 두고
(scripts/publish_snapshot.py, 갱신 때마다 브랜치를 덮어써 저장소 크기가 쌓이지 않음), 웹 앱은 서버 디스크가
비었을 때(재시작 직후)만 내려받는다. 그 뒤 거래일은 KRX OPEN API로 보충한다.

- 저장소: 환경변수/Streamlit secrets PPL_DATA_REPO (기본 Hamnipig/ppl-data)
- 토큰: 환경변수/Streamlit secrets PPL_DATA_TOKEN (그 저장소 하나에 Contents 읽기 권한만 있는 fine-grained token)
- 내려받기는 Contents API(raw, 파일당 100MB까지) 파일당 1회 — 재시작 1회에 API 약 13건. Git LFS(무료 월 1 GiB)는 쓰지 않는다.
- {name}/manifest.json에 파일 목록과 sha256이 있어 받은 파일을 검증한다.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil

REPO_DEFAULT = "Hamnipig/ppl-data"
API = "https://api.github.com"
MANIFEST = "manifest.json"
BRANCH = "snapshot"


def _secret(name):
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        import streamlit as st
        v = st.secrets.get(name)
        return str(v).strip() if v else None
    except Exception:
        return None


def get_token() -> str | None:
    return _secret("PPL_DATA_TOKEN")


def get_repo() -> str:
    return _secret("PPL_DATA_REPO") or REPO_DEFAULT


def _headers(token, accept="application/vnd.github+json"):
    return {"Authorization": f"Bearer {token}", "Accept": accept, "X-GitHub-Api-Version": "2022-11-28"}


def fingerprint(man: dict) -> str:
    """기준 파일 내용 식별값: 파일별 sha256을 합친 해시 (같은 날짜로 다시 만들어 올려도 내용이 바뀌면 달라짐)."""
    h = hashlib.sha256()
    for fn in sorted(man.get("files", {})):
        h.update(f"{fn}:{man['files'][fn].get('sha256')}".encode())
    return h.hexdigest()[:16]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(sess, token, repo, path, dest):
    """Contents API로 파일 원본을 조금씩 받아 dest에 쓴다."""
    tmp = dest + ".part"
    url = f"{API}/repos/{repo}/contents/{path}"
    with sess.get(url, params={"ref": BRANCH}, headers=_headers(token, "application/vnd.github.raw+json"),
                  stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, dest)


def fetch_snapshot(data_dir, name="krx_marcap", token=None, repo=None, log=print, sess=None) -> dict:
    """비공개 저장소 snapshot 브랜치의 name 데이터셋을 data_dir/name 에 받는다 (검증 후 통째로 교체). manifest(dict)를 반환."""
    import requests
    token = token or get_token()
    if not token:
        raise RuntimeError("PPL_DATA_TOKEN이 없습니다 (Streamlit secrets 또는 환경변수)")
    repo = repo or get_repo()
    sess = sess or requests.Session()
    os.makedirs(data_dir, exist_ok=True)
    work = os.path.join(data_dir, f".{name}.download")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    try:
        _download(sess, token, repo, f"{name}/{MANIFEST}", os.path.join(work, MANIFEST))
        with open(os.path.join(work, MANIFEST), encoding="utf-8") as f:
            man = json.load(f)
        if man.get("name") != name:
            raise RuntimeError(f"기준 파일 데이터셋은 {man.get('name')}입니다 ({name} 아님)")
        for fn, info in man["files"].items():
            log(f"{fn} 받는 중… ({info['bytes'] / 1e6:.1f}MB)")
            dest = os.path.join(work, fn)
            _download(sess, token, repo, f"{name}/{fn}", dest)
            if _sha256(dest) != info["sha256"]:
                raise RuntimeError(f"{fn} 검증 실패 (sha256 불일치)")
        os.remove(os.path.join(work, MANIFEST))
        with open(os.path.join(work, "_snapshot.json"), "w", encoding="utf-8") as f:
            info = {k: man.get(k) for k in ("tag", "end", "start", "n_days", "n_codes", "format", "source", "index", "published")}
            info["fingerprint"] = fingerprint(man)
            json.dump(info, f, ensure_ascii=False)
        p = os.path.join(data_dir, name)
        old = p + ".old"
        shutil.rmtree(old, ignore_errors=True)
        if os.path.isdir(p):
            os.replace(p, old)
        os.replace(work, p)
        shutil.rmtree(old, ignore_errors=True)
        log(f"{name} 기준 파일 {man.get('tag')} (~{man.get('end')}) 받기 완료")
        return man
    finally:
        shutil.rmtree(work, ignore_errors=True)


def remote_manifest(name="krx_marcap", token=None, repo=None, sess=None) -> dict:
    """비공개 저장소 기준 파일의 manifest만 읽는다 (API 1건)."""
    import requests
    token = token or get_token()
    sess = sess or requests.Session()
    r = sess.get(f"{API}/repos/{repo or get_repo()}/contents/{name}/{MANIFEST}", params={"ref": BRANCH},
                 headers=_headers(token, "application/vnd.github.raw+json"), timeout=30)
    r.raise_for_status()
    return r.json()


def snapshot_info(path) -> dict | None:
    try:
        with open(os.path.join(path, "_snapshot.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def build_manifest(path, name, tag, source="FinanceData/marcap (2026-12 삭제) 기반 krx_marcap") -> dict:
    """스냅샷 올리기용 manifest (scripts/publish_snapshot.py에서 사용)."""
    import pandas as pd
    import pyarrow.parquet as pq
    files = {}
    for fn in sorted(os.listdir(path)):
        fp = os.path.join(path, fn)
        if not os.path.isfile(fp) or fn.startswith((".", "_krx", "_provisional", "_snapshot")) or fn.endswith((".lock", ".tmp")):
            continue
        files[fn] = {"bytes": os.path.getsize(fp), "sha256": _sha256(fp)}
    t = pq.read_table(os.path.join(path, "C.parquet"))
    idx_col = next(c for c in t.column_names if c in ("Date", "date", "__index_level_0__"))
    dates = pd.to_datetime(t.column(idx_col).to_pandas())
    fmt = open(os.path.join(path, "_format.txt")).read().strip() if os.path.isfile(os.path.join(path, "_format.txt")) else None
    return {"name": name, "tag": tag, "start": str(dates.min().date()), "end": str(dates.max().date()),
            "n_days": int(len(dates)), "n_codes": int(len(t.column_names) - 1), "format": fmt, "source": source, "files": files}
