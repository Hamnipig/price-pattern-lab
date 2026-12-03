import os, sys
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PPL_AUTO_MARCAP", "0")          # 테스트에서 네트워크 수집 생략
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def sample_dir(tmp_path_factory):
    from ppl.data import make_sample_dataset, save_dataset
    d = tmp_path_factory.mktemp("data")
    ds = make_sample_dataset(n_kospi=40, n_kosdaq=20, start="2017-01-02", end="2021-12-31")
    save_dataset(ds, str(d))
    return str(d)


@pytest.fixture(scope="session")
def store(sample_dir):
    from ppl import load_dataset, FeatureStore
    return FeatureStore(load_dataset("sample", sample_dir))
