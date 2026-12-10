import base64
import json

from ppl import presets, strategy_store as ss


class _R:
    def __init__(self, code, js=None, content=b""):
        self.status_code, self._js, self.content = code, js, content

    def json(self):
        return self._js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeGH:
    """GitHub Contents API 흉내 (strategies/ 폴더)."""
    def __init__(self):
        self.files = {}

    def _name(self, url):
        tail = url.split("/contents/", 1)[1]
        from urllib.parse import unquote
        tail = unquote(tail)
        return None if tail == "strategies" else tail[len("strategies/"):-5]

    def get(self, url, headers=None, timeout=None):
        n = self._name(url)
        if n is None:
            return _R(200, [{"type": "file", "name": f"{k}.json"} for k in self.files]) if self.files else _R(404)
        if n not in self.files:
            return _R(404)
        raw, sha = self.files[n]
        return _R(200, {"sha": sha}, raw) if "raw" not in headers["Accept"] else _R(200, None, raw)

    def put(self, url, headers=None, json=None, timeout=None):
        n = self._name(url)
        if n in self.files:
            assert json.get("sha") == self.files[n][1]
        self.files[n] = (base64.b64decode(json["content"]), f"sha{len(self.files)}{n}")
        return _R(201)

    def delete(self, url, headers=None, json=None, timeout=None):
        n = self._name(url)
        assert json["sha"] == self.files[n][1]
        del self.files[n]
        return _R(200)


def test_remote_roundtrip(tmp_path, monkeypatch):
    fake = FakeGH()
    monkeypatch.setenv("PPL_STRATEGY_TOKEN", "tok")
    monkeypatch.setattr(presets, "STRAT_DIR", str(tmp_path / "local"))
    import requests
    for m in ("get", "put", "delete"):
        monkeypatch.setattr(requests, m, getattr(fake, m))
    ss._invalidate()
    spec = presets.BUILTIN["v3 추세추종 (최종안)"](); spec["name"] = "내 전략 A"
    presets.save_strategy(spec)
    assert presets.REMOTE["error"] is None and "내 전략 A" in fake.files
    presets.save_strategy(spec)                                     # 덮어쓰기 (sha 사용)
    # 서버 재시작 흉내: 로컬 파일 삭제 → 저장소에서 목록·불러오기
    import shutil
    shutil.rmtree(tmp_path / "local")
    ss._invalidate()
    assert presets.list_user_strategies() == ["내 전략 A"]
    assert presets.load_strategy("내 전략 A", user=True)["name"] == "내 전략 A"
    assert presets.delete_strategy("내 전략 A") and not fake.files


def test_no_token_local_only(tmp_path, monkeypatch):
    monkeypatch.delenv("PPL_STRATEGY_TOKEN", raising=False)
    monkeypatch.setattr(presets, "STRAT_DIR", str(tmp_path))
    spec = presets.BUILTIN["v3 추세추종 (최종안)"](); spec["name"] = "B"
    presets.save_strategy(spec)
    assert presets.list_user_strategies() == ["B"] and presets.REMOTE["error"] is None
