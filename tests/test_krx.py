"""KRX 수집기: 가짜 pykrx 응답으로 수정주가·상장폐지·거래정지 처리를 검증 (실제 KRX 접속 없음)."""
import os, sys, importlib.util
import numpy as np
import pandas as pd
import pytest
from ppl.krx import snapshots_to_panels, adjust_panels, normalize_code
from ppl.data import load_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("collect_krx", os.path.join(ROOT, "scripts", "collect_krx.py"))
ck = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ck)

DAYS = pd.bdate_range("2020-01-02", periods=300)


def _snap(o, h, l, c, tv, r):
    return {"시가": o, "고가": h, "저가": l, "종가": c, "거래량": tv / max(c, 1), "거래대금": tv, "등락률": r}


class FakeStock:
    """3종목: 000010 = 120일째 1:5 액면분할, 000020 = 200일째 상장폐지, 000030 = 50~52일 거래정지.
    000040 = 스팩(제외 대상)."""

    def __init__(self, market="KOSDAQ"):
        rng = np.random.default_rng(0)
        self.true_ret = {t: rng.normal(0.001, 0.02, len(DAYS)) for t in ("000010", "000020", "000030", "000040")}
        self.calls = 0

    def get_index_ohlcv_by_date(self, start, end, ticker):
        d = DAYS[(DAYS >= pd.Timestamp(start)) & (DAYS <= pd.Timestamp(end))]
        return pd.DataFrame({"종가": np.linspace(100, 120, len(d))}, index=d)

    def _raw(self, t):
        r = self.true_ret[t].copy()
        px = 10000 * np.cumprod(1 + r)
        if t == "000010":
            px[120:] = px[120:] / 5                      # 분할 후 비수정 가격은 1/5
        return px, r

    def get_market_ohlcv(self, date, market="KOSDAQ"):
        self.calls += 1
        i = DAYS.get_loc(pd.Timestamp(date))
        rows = {}
        for t in self.true_ret:
            if t == "000020" and i >= 200:
                continue                                 # 상장폐지
            px, r = self._raw(t)
            c = round(px[i])
            rr = round(r[i] * 100, 2)                     # KRX 등락률: 기준가 대비 %, 소수 둘째 자리
            if t == "000030" and 50 <= i <= 52:
                rows[t] = _snap(0, 0, 0, round(px[49]), 0, 0.0)
                continue
            if t == "000030" and i == 53:
                rr = round((px[53] / px[49] - 1) * 100, 2)
            rows[t] = _snap(c * 0.995, c * 1.01, c * 0.99, c, 5e9, rr)
        return pd.DataFrame(rows).T

    def get_market_sector_classifications(self, date, market):
        names = {"000010": "분할회사", "000020": "폐지회사", "000030": "정지회사", "000040": "가나스팩1호"}
        return pd.DataFrame({"종목명": names, "업종명": {k: "IT" for k in names}})

    def get_market_ticker_name(self, t):
        return ""


def test_panels_and_adjustment():
    fs = FakeStock()
    snaps = {d.strftime("%Y%m%d"): fs.get_market_ohlcv(d.strftime("%Y%m%d")) for d in DAYS}
    p = snapshots_to_panels(snaps)
    adj, ev = adjust_panels(p)
    # 분할일 하나만 이벤트로 잡혀야 한다
    assert set(ev.code) == {"A000010"}
    assert abs(ev.factor.iloc[0] - 0.2) < 0.002
    # 수정 종가 수익률이 실제 수익률과 일치 (반올림 오차 이내)
    a = adj["C"]["A000010"].pct_change().iloc[1:].values
    t = fs.true_ret["000010"][1:]
    assert np.nanmax(np.abs(a - t)) < 0.002
    # 상장폐지 종목은 200일째부터 NaN
    assert adj["C"]["A000020"].iloc[199] > 0 and adj["C"]["A000020"].iloc[200:].isna().all()
    # 거래정지일: 시고저 = 종가, 거래대금 0
    st = adj["O"]["A000030"].iloc[50:53]
    assert (st == adj["C"]["A000030"].iloc[50:53]).all()
    assert (p["TV"]["A000030"].iloc[50:53] == 0).all()
    assert abs(p["TV"]["A000010"].iloc[0] - 50.0) < 1e-9        # 5e9원 = 50억원


def test_collect_end_to_end(tmp_path):
    fs = FakeStock()
    cache = tmp_path / "cache"
    ds, ev, summ = ck.collect(fs, ["KOSDAQ"], "20200102", DAYS[-1].strftime("%Y%m%d"), "kq_test",
                              out_dir=str(tmp_path / "data"), cache_dir=str(cache), sleep=0, sector=True,
                              log=lambda *a: None)
    loaded = load_dataset("kq_test", str(tmp_path / "data"))
    assert set(loaded.C.columns) == {"A000010", "A000020", "A000030"}      # 스팩 제외
    assert (loaded.meta["market"] == "KOSDAQ").all()
    assert loaded.meta.loc["A000020", "name"] == "폐지회사"
    assert loaded.O is not None and loaded.sector is not None
    assert summ["중도 자료 종료(상폐 등)"] == 1
    assert os.path.isfile(tmp_path / "data" / "kq_test" / "corporate_actions.csv")
    # 두 번째 실행은 캐시만 사용 (새 조회 0)
    fs2 = FakeStock()
    ck.collect(fs2, ["KOSDAQ"], "20200102", DAYS[-1].strftime("%Y%m%d"), "kq_test2",
               out_dir=str(tmp_path / "data"), cache_dir=str(cache), sleep=0, log=lambda *a: None)
    assert fs2.calls == 0


def test_collect_merge_with(tmp_path, sample_dir):
    fs = FakeStock()
    ds, _, _ = ck.collect(fs, ["KOSDAQ"], "20200102", DAYS[-1].strftime("%Y%m%d"), "merged",
                          out_dir=str(tmp_path / "data"), cache_dir=str(tmp_path / "c"), sleep=0,
                          merge_with=os.path.join(sample_dir, "sample"), log=lambda *a: None)
    loaded = load_dataset("merged", str(tmp_path / "data"))
    assert "A000010" in loaded.C.columns and loaded.C.shape[1] > 3
    assert {"KOSPI", "KOSDAQ"} <= set(loaded.meta["market"])


def test_normalize_code():
    assert normalize_code("5930") == "A005930"
    assert normalize_code("A005930") == "A005930"
    assert normalize_code(35720) == "A035720"
