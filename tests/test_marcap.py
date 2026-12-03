import os, importlib.util
import numpy as np
import pandas as pd
from ppl.data import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("collect_marcap", os.path.join(ROOT, "scripts", "collect_marcap.py"))
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def _fake_marcap(tmp_path):
    days = pd.bdate_range("2020-01-02", periods=260)
    rng = np.random.default_rng(1)
    rows = []
    for code, mkt, name in (("000010", "KOSDAQ", "분할"), ("000020", "KOSDAQ GLOBAL", "글로벌"),
                            ("000030", "KOSPI", "폐지"), ("000040", "KOSDAQ", "가나스팩")):
        r = rng.normal(0.001, 0.02, len(days))
        px = 10000 * np.cumprod(1 + r)
        if code == "000010":
            px[100:] /= 10
        for i, d in enumerate(days):
            if code == "000030" and i >= 150:
                break
            c = round(px[i])
            rows.append(dict(Date=d, Code=code, Name=name, Market=mkt,
                             Dept="관리종목(소속부없음)" if (code == "000020" and 50 <= i < 60) else ("SPAC(소속부없음)" if code == "000040" else "중견기업부"),
                             Open=c, High=c * 1.01, Low=c * 0.99, Close=c, Volume=1e5, Amount=3e9,
                             ChangesRatio=round(r[i] * 100, 2), Marcap=c * 1e7))
    df = pd.DataFrame(rows)
    d = tmp_path / "marcap"
    d.mkdir()
    df.to_parquet(d / "marcap-2020.parquet")
    df.assign(Date=df.Date + pd.offsets.YearBegin(1) * 0).head(0).to_parquet(d / "marcap-2021.parquet")
    return str(d), days, rng


def test_build_from_marcap(tmp_path):
    mdir, days, _ = _fake_marcap(tmp_path)
    ds, ev, summ = cm.build(mdir, ["KOSPI", "KOSDAQ"], "2020-01-01", "2021-12-31", "mc", out_dir=str(tmp_path / "data"),
                            log=lambda *a: None)
    loaded = load_dataset("mc", str(tmp_path / "data"))
    assert set(loaded.C.columns) == {"A000010", "A000020", "A000030"}          # 스팩 제외
    assert loaded.meta.loc["A000020", "market"] == "KOSDAQ"                    # KOSDAQ GLOBAL → KOSDAQ
    assert loaded.admin is not None and loaded.admin["A000020"].sum() == 10
    assert list(ev.code) == ["A000010"] and abs(ev.factor.iloc[0] - 0.1) < 0.002
    assert loaded.C["A000030"].iloc[150:].isna().all()
    assert {"KOSPI", "KOSDAQ", "BENCH"} <= set(loaded.index.columns)
