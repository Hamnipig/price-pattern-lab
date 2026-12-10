"""저장한 전략을 비공개 GitHub 저장소(기본 Hamnipig/ppl-strategies)의 strategies/*.json 으로 영구 보관한다.

웹(Streamlit Cloud) 서버의 저장 공간은 재시작 때 비워지므로, 토큰이 있으면 저장·삭제를 저장소에 바로 반영한다.
- 저장소: 환경변수/Streamlit secrets PPL_STRATEGY_REPO (기본 Hamnipig/ppl-strategies)
- 토큰: PPL_STRATEGY_TOKEN (그 저장소 하나에 Contents: Read and write 권한만 있는 fine-grained token)
- 토큰이 없거나 실패하면 서버 임시 저장만 한다 (호출 쪽에서 경고).
GitHub API: 목록 1건(5분 캐시), 불러오기 1건, 저장 2건(sha 조회 + PUT), 삭제 2건.
"""
from __future__ import annotations

import base64
import json
import time
from urllib.parse import quote

from .datastore import API, _secret

REPO_DEFAULT = "Hamnipig/ppl-strategies"
DIR = "strategies"
_cache = {"t": 0.0, "items": None}
TTL = 300


def get_token():
    return _secret("PPL_STRATEGY_TOKEN")


def get_repo():
    return _secret("PPL_STRATEGY_REPO") or REPO_DEFAULT


def enabled() -> bool:
    return bool(get_token())


def _h(raw=False):
    return {"Authorization": f"Bearer {get_token()}", "X-GitHub-Api-Version": "2022-11-28",
            "Accept": "application/vnd.github.raw+json" if raw else "application/vnd.github+json"}


def _url(name=None):
    p = DIR if name is None else f"{DIR}/{name}.json"
    return f"{API}/repos/{get_repo()}/contents/{quote(p)}"


def _invalidate():
    _cache.update(t=0.0, items=None)


def list_names(sess=None) -> list[str]:
    """저장소에 있는 전략 이름들 (5분 캐시)."""
    if _cache["items"] is not None and time.time() - _cache["t"] < TTL:
        return list(_cache["items"])
    import requests
    sess = sess or requests
    r = sess.get(_url(), headers=_h(), timeout=20)
    if r.status_code == 404:                       # 폴더가 아직 없음
        names = []
    else:
        r.raise_for_status()
        names = sorted(x["name"][:-5] for x in r.json() if x.get("type") == "file" and x["name"].endswith(".json"))
    _cache.update(t=time.time(), items=names)
    return list(names)


def load(name, sess=None) -> dict | None:
    import requests
    sess = sess or requests
    r = sess.get(_url(name), headers=_h(raw=True), timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return json.loads(r.content.decode("utf-8"))


def _sha(name, sess):
    r = sess.get(_url(name), headers=_h(), timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json().get("sha")


def save(name, spec, sess=None):
    import requests
    sess = sess or requests
    body = {"message": f"전략 저장: {name}",
            "content": base64.b64encode(json.dumps(spec, ensure_ascii=False, indent=2).encode("utf-8")).decode()}
    sha = _sha(name, sess)
    if sha:
        body["sha"] = sha
    r = sess.put(_url(name), headers=_h(), json=body, timeout=30)
    r.raise_for_status()
    _invalidate()


def delete(name, sess=None) -> bool:
    import requests
    sess = sess or requests
    sha = _sha(name, sess)
    if not sha:
        return False
    r = sess.delete(_url(name), headers=_h(), json={"message": f"전략 삭제: {name}", "sha": sha}, timeout=30)
    r.raise_for_status()
    _invalidate()
    return True
