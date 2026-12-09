import datetime as dt
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

from ppl.data import load_dataset, make_sample_dataset, save_dataset
from ppl.krx_api import append_days, parse_rows

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", f"{name}.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


ms = _load("monthly_snapshot")
ps = _load("publish_snapshot")


def test_run_day_rule():
    hs = ms.krx_holidays([2026, 2027])
    assert ms.run_day(2027, 1, hs) == dt.date(2027, 1, 5)        # 화요일 → 그날
    assert ms.run_day(2026, 12, hs) == dt.date(2026, 12, 7)      # 12/5 토 → 월요일
    assert ms.run_day(2026, 5, hs) == dt.date(2026, 5, 6)        # 5/5 어린이날 → 다음 날
    assert ms.run_day(2026, 10, hs) == dt.date(2026, 10, 6)      # 10/5 개천절 대체공휴일 → 다음 날
    assert ms.run_day(2027, 9, hs) == dt.date(2027, 9, 6)        # 9/5 일 → 월요일
    assert not ms.is_business_day(dt.date(2026, 12, 31), hs)     # 연말 휴장


def test_fold_keeps_appended_days(tmp_path):
    ds = make_sample_dataset(n_kospi=30, n_kosdaq=10, start="2024-01-02", end="2024-06-28")
    ds.name = "krx_marcap"
    save_dataset(ds, str(tmp_path / "d"))
    days = pd.bdate_range(ds.C.index[-1] + pd.Timedelta(days=1), periods=3)

    def fake(d, market, key):
        if market == "KOSDAQ":
            return pd.DataFrame()
        last = ds.C.iloc[-1]
        rows = [dict(ISU_CD=c[1:], ISU_NM=c, SECT_TP_NM="", TDD_CLSPRC=f"{last[c]:.0f}", TDD_OPNPRC=f"{last[c]:.0f}",
                     TDD_HGPRC=f"{last[c]:.0f}", TDD_LWPRC=f"{last[c]:.0f}", FLUC_RT="1.00", ACC_TRDVAL="1,000,000,000",
                     MKTCAP="100,000,000,000") for c in ds.C.columns[:20] if np.isfinite(last[c])]
        return parse_rows(rows, "KOSPI")

    got = append_days(str(tmp_path / "d"), key="x", fetch=fake, now=days[-1] + pd.Timedelta(days=1, hours=9), log=lambda *a: None)
    assert len(got) == 3
    merged = load_dataset("krx_marcap", str(tmp_path / "d"))
    out = ps.fold_extra(str(tmp_path / "d"), "krx_marcap", str(tmp_path / "f"))
    assert not os.path.isfile(os.path.join(out, "_krx_extra.parquet"))
    folded = load_dataset("krx_marcap", str(tmp_path / "f"))
    pd.testing.assert_frame_equal(folded.C, merged.C, check_freq=False)
    pd.testing.assert_frame_equal(folded.H, merged.H, check_freq=False)
    assert folded.C.index[-1] == days[-1]
    c = next(x for x in ds.C.columns[:20] if np.isfinite(ds.C[x].iloc[-1]))
    assert abs(folded.C.loc[days[-1], c] / ds.C[c].iloc[-1] - 1.01 ** 3) < 1e-9
