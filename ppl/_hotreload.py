"""웹 서버(Streamlit Cloud)가 git pull 뒤 바뀐 ppl 모듈을 다시 읽지 않는 경우가 있어, 코드가 바뀌면 순서대로 다시 import한다.
각 페이지 맨 위에서 refresh()를 부른다. 바뀐 게 없으면 파일 해시만 계산하고 끝난다."""
import hashlib
import importlib
import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_ORDER = ["data", "krx", "marcap", "features", "strategy", "engine", "metrics", "analysis", "registry", "optimize",
          "presets", "insights", "live", "taa", "ui"]


def _code_hash() -> str:
    h = hashlib.sha1()
    for f in sorted(os.listdir(_DIR)):
        if f.endswith(".py"):
            h.update(f.encode())
            with open(os.path.join(_DIR, f), "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()


def refresh() -> bool:
    """코드가 바뀌었으면 ppl 하위 모듈을 다시 읽고 캐시를 비운다. 다시 읽었으면 True."""
    pkg = sys.modules.get("ppl")
    if pkg is None:
        return False
    cur = _code_hash()
    if getattr(pkg, "__code_hash__", None) == cur:
        return False
    first = getattr(pkg, "__code_hash__", None) is None and getattr(pkg, "__fresh_import__", False)
    if not first:
        for name in _ORDER:
            mod = sys.modules.get(f"ppl.{name}")
            if mod is not None:
                importlib.reload(mod)
        importlib.reload(pkg)
        try:                                            # 예전 클래스로 만든 캐시 객체(FeatureStore 등)를 버린다
            import streamlit as st
            st.cache_resource.clear()
            st.cache_data.clear()
        except Exception:
            pass
    pkg = sys.modules["ppl"]
    pkg.__code_hash__ = cur
    return not first
