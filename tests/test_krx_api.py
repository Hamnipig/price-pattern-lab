"""KRX OPEN API로 최근 거래일 덧붙이기: 수정주가 연결, 신규 상장, 스팩 제외, 지수·메타 갱신 (네트워크 없이 가짜 응답으로)."""
import numpy as np
import pandas as pd
from ppl.data import make_sample_dataset, save_dataset, load_dataset
from ppl.krx_api import append_days, parse_rows, provisional_dates, _expected_days


def _rows(ds, d, split_code):
    last = ds.C.iloc[-1]
    rows = []
    for i, c in enumerate(ds.C.columns[:30]):
        if not np.isfinite(last[c]):
            continue
        raw_prev = last[c] * (0.5 if c == split_code else 1.0)            # 2:1 분할 → 원가격 기준 전일가가 절반
        r = 0.01 * ((i % 5) - 2)
        close = raw_prev * (1 + r)
        rows.append(dict(ISU_CD=c[1:], ISU_NM=f"종목{i}", SECT_TP_NM="", TDD_CLSPRC=f"{close:,.0f}",
                         TDD_OPNPRC=f"{raw_prev:,.0f}", TDD_HGPRC=f"{close * 1.02:,.0f}", TDD_LWPRC=f"{raw_prev * 0.98:,.0f}",
                         FLUC_RT=f"{r * 100:.2f}", ACC_TRDVAL="12,300,000,000", MKTCAP="1,000,000,000,000"))
    rows.append(dict(ISU_CD="999990", ISU_NM="새상장", SECT_TP_NM="", TDD_CLSPRC="10,000", TDD_OPNPRC="9,000",
                     TDD_HGPRC="11,000", TDD_LWPRC="8,800", FLUC_RT="11.11", ACC_TRDVAL="5,000,000,000", MKTCAP="300,000,000,000"))
    rows.append(dict(ISU_CD="888880", ISU_NM="하나머스트스팩", SECT_TP_NM="", TDD_CLSPRC="2,000", TDD_OPNPRC="2,000",
                     TDD_HGPRC="2,000", TDD_LWPRC="2,000", FLUC_RT="0", ACC_TRDVAL="100", MKTCAP="10"))
    return rows


def test_append_days(tmp_path):
    ds = make_sample_dataset(n_kospi=30, n_kosdaq=10, start="2024-01-02", end="2024-06-28")
    ds.name = "krx_marcap"
    save_dataset(ds, str(tmp_path))
    last = ds.C.index[-1]
    nxt = pd.bdate_range(last + pd.Timedelta(days=1), periods=1)[0]
    cols30 = list(ds.C.columns[:30])
    valid = [c for c in cols30 if np.isfinite(ds.C.iloc[-1][c])]
    split = valid[3]
    rr = lambda c: 0.01 * ((cols30.index(c) % 5) - 2)

    def fake(d, market, key):
        if market == "KOSDAQ" or d != nxt:
            return pd.DataFrame()
        return parse_rows(_rows(ds, d, split), "KOSPI")

    got = append_days(str(tmp_path), key="x", fetch=fake, now=nxt + pd.Timedelta(days=1, hours=9), log=lambda *a: None)
    assert got == [str(nxt.date())]
    ds2 = load_dataset("krx_marcap", str(tmp_path))
    assert ds2.C.index[-1] == nxt
    c0 = valid[0]
    assert abs(ds2.C.loc[nxt, c0] / ds.C.loc[last, c0] - (1 + rr(c0))) < 1e-9         # 수정종가 = 전일 × (1+등락률)
    assert abs(ds2.C.loc[nxt, split] / ds.C.loc[last, split] - (1 + rr(split))) < 1e-9  # 분할이 있어도 등락률로 이어짐
    raw_close = float(parse_rows(_rows(ds, nxt, split), "KOSPI").loc[split, "C"])
    assert abs(ds2.C.loc[nxt, split] / raw_close - 2.0) < 0.01                         # 분할 종목: 수정/원 = 2배
    assert ds2.H.loc[nxt, split] >= ds2.C.loc[nxt, split] > 0
    assert "A999990" in ds2.C.columns and ds2.C.loc[nxt, "A999990"] == 10000           # 신규 상장
    assert "A888880" not in ds2.C.columns                                              # 스팩 제외
    assert ds2.meta.loc["A999990", "name"] == "새상장"
    assert ds2.index.index[-1] == nxt and np.isfinite(ds2.index.iloc[-1]).all()
    assert abs(ds2.TV.loc[nxt, c0] - 123.0) < 1e-6                                      # 원 → 억원
    assert provisional_dates(str(tmp_path / "krx_marcap")) == [str(nxt.date())]
    # 다시 부르면 덧붙일 날이 없음
    assert append_days(str(tmp_path), key="x", fetch=fake, now=nxt + pd.Timedelta(days=1, hours=9), log=lambda *a: None) == []


def test_no_key_does_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("KRX_API_KEY", raising=False)
    assert append_days(str(tmp_path), key=None, fetch=lambda *a: 1 / 0) == []


def test_expected_days_before_8am():
    now = pd.Timestamp("2026-12-08 07:30")                    # 화요일 오전 7시 반 → 월요일 자료는 아직
    assert _expected_days(pd.Timestamp("2026-12-04"), now) == []
    now = pd.Timestamp("2026-12-08 10:00")
    assert _expected_days(pd.Timestamp("2026-12-04"), now) == [pd.Timestamp("2026-12-07")]


def test_duplicate_extra_rows_are_tolerated(tmp_path):
    ds = make_sample_dataset(n_kospi=10, n_kosdaq=0, start="2024-01-02", end="2024-03-29")
    ds.name = "krx_marcap"
    save_dataset(ds, str(tmp_path))
    last = ds.C.index[-1]
    nxt = pd.bdate_range(last + pd.Timedelta(days=1), periods=1)[0]
    c0 = [c for c in ds.C.columns if np.isfinite(ds.C.iloc[-1][c])][0]
    row = dict(date=nxt, code=c0, C=1.0, O=1.0, H=1.0, L=1.0, TV=1.0, CAP=1.0, MKT=1.0, admin=False, R=0.0, name="x")
    pd.DataFrame([row, row]).to_parquet(tmp_path / "krx_marcap" / "_krx_extra.parquet")     # 동시 실행으로 생긴 중복
    ds2 = load_dataset("krx_marcap", str(tmp_path))
    assert ds2.C.index[-1] == nxt and ds2.C.loc[nxt, c0] == 1.0


def test_backlog_fills_oldest_first(tmp_path):
    """보충할 날이 한도보다 많으면 오래된 날부터 채워 중간이 비지 않고, 다음 실행에서 이어서 채운다."""
    ds = make_sample_dataset(n_kospi=30, n_kosdaq=10, start="2024-01-02", end="2024-06-28")
    ds.name = "krx_marcap"
    save_dataset(ds, str(tmp_path))
    days = pd.bdate_range(ds.C.index[-1] + pd.Timedelta(days=1), periods=5)
    asked = []

    def fake(d, market, key):
        asked.append(d)
        return pd.DataFrame() if market == "KOSDAQ" else parse_rows(_rows(ds, d, None), "KOSPI")

    now = days[-1] + pd.Timedelta(days=1, hours=9)
    got = append_days(str(tmp_path), key="x", fetch=fake, now=now, log=lambda *a: None, max_days=3)
    assert got == [str(d.date()) for d in days[:3]]
    got2 = append_days(str(tmp_path), key="x", fetch=fake, now=now, log=lambda *a: None, max_days=3)
    assert got2 == [str(d.date()) for d in days[3:]]
    assert list(load_dataset("krx_marcap", str(tmp_path)).C.index[-5:]) == list(days)
