import json
import os

import pandas as pd
import pytest

from ppl import datastore
from ppl.data import load_dataset, make_sample_dataset, save_dataset


class _Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, n):
        for i in range(0, len(self.data), n):
            yield self.data[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Sess:
    """GitHub Contents API 흉내: repo/contents/{path}?ref=snapshot → 파일 원본."""
    def __init__(self, root):
        self.root, self.calls = root, []

    def get(self, url, params=None, headers=None, stream=False, timeout=None):
        self.calls.append((url, params, headers))
        assert headers["Authorization"] == "Bearer tok" and "raw" in headers["Accept"]
        assert params == {"ref": datastore.BRANCH}
        rel = url.split("/contents/", 1)[1]
        fp = os.path.join(self.root, rel)
        if not os.path.isfile(fp):
            return _Resp(b"", 404)
        return _Resp(open(fp, "rb").read())


@pytest.fixture
def snapshot(tmp_path):
    src = tmp_path / "src"
    ds = make_sample_dataset(n_kospi=6, n_kosdaq=4, start="2024-01-02", end="2024-03-29")
    ds.name = "krx_marcap"
    save_dataset(ds, str(src))
    (src / "krx_marcap" / "_format.txt").write_text("3")
    man = datastore.build_manifest(str(src / "krx_marcap"), "krx_marcap", tag="krx_marcap-20240329")
    (src / "krx_marcap" / "manifest.json").write_text(json.dumps(man))
    return src, man


def test_fetch_snapshot_downloads_and_verifies(tmp_path, snapshot):
    src, man = snapshot
    dest = tmp_path / "data"
    os.makedirs(dest / "krx_marcap")
    (dest / "krx_marcap" / "_krx_extra.parquet").write_bytes(b"old")      # 예전 데이터는 통째로 교체
    sess = _Sess(str(src))
    got = datastore.fetch_snapshot(str(dest), token="tok", repo="o/r", log=lambda *a: None, sess=sess)
    assert got["end"] == "2024-03-29" and man["files"]["C.parquet"]["sha256"]
    files = set(os.listdir(dest / "krx_marcap"))
    assert "_krx_extra.parquet" not in files and "manifest.json" not in files and "_snapshot.json" in files
    assert len(sess.calls) == 1 + len(man["files"])                         # 파일당 1회
    a = load_dataset("krx_marcap", str(dest)); b = load_dataset("krx_marcap", str(src))
    pd.testing.assert_frame_equal(a.C, b.C)
    assert datastore.snapshot_info(str(dest / "krx_marcap"))["tag"] == "krx_marcap-20240329"


def test_fetch_snapshot_rejects_corrupt_file(tmp_path, snapshot):
    src, man = snapshot
    with open(src / "krx_marcap" / "H.parquet", "ab") as f:
        f.write(b"x")
    dest = tmp_path / "data"
    with pytest.raises(RuntimeError, match="검증 실패"):
        datastore.fetch_snapshot(str(dest), token="tok", repo="o/r", log=lambda *a: None, sess=_Sess(str(src)))
    assert not os.path.isdir(dest / "krx_marcap")                          # 검증 실패 시 데이터셋을 만들지 않는다
    assert not any(n.startswith(".") for n in os.listdir(dest))


def test_no_token_raises(tmp_path, monkeypatch):
    monkeypatch.delenv("PPL_DATA_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="PPL_DATA_TOKEN"):
        datastore.fetch_snapshot(str(tmp_path), token=None, sess=_Sess(str(tmp_path)))
