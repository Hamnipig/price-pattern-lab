"""데이터셋 로딩.

표준 데이터셋 폴더 형식 (data/<데이터셋명>/):
    C.parquet   수정종가   (index=날짜, columns=종목코드)   필수
    H.parquet   수정고가                                    필수
    L.parquet   수정저가                                    필수
    TV.parquet  거래대금 (억원)                             필수
    O.parquet   수정시가                                    선택 (없으면 HLC3 체결만 가능)
    meta.parquet  index=종목코드, columns=[name, market]     필수 (market: 'KOSPI' | 'KOSDAQ')
    sector.parquet 업종명 (wide)                            선택 (업종 한도에 사용)
    admin.parquet  관리종목·투자주의환기 지정 여부 (bool wide) 선택 (유니버스에서 제외)
    CAP.parquet    시가총액 (억원)                          선택 (시총 상위 N 유니버스에 사용)
    MKT.parquet    그날 소속 시장 (int8: 1=KOSPI, 2=KOSDAQ) 선택 (시장 이전 종목의 시점별 유니버스)
    index.parquet  columns 중 'KOSPI','KOSDAQ'(국면 판정용 지수), 'BENCH'(벤치마크, TR 권장)

DataGuide 엑셀은 scripts/convert_dataguide.py 로 이 형식으로 변환한다.
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

DATA_DIR = os.environ.get("PPL_DATA", "./data")


def low_memory_mode() -> bool:
    """메모리 한도가 작은 환경(예: Streamlit Community Cloud)이면 True.
    PPL_LOWMEM=1/0 으로 강제할 수 있다. 저메모리 모드에서는 거래대금과 계산 지표를 float32로 저장해
    메모리를 약 40% 줄이지만, 경계 사례 몇 건의 판정이 바뀌어 성과 수치가 소폭(관측상 연 ±0.2%p) 달라질 수 있다."""
    env = os.environ.get("PPL_LOWMEM")
    if env in ("0", "1"):
        return env == "1"
    for f in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(f).read().strip()
            if v.isdigit() and int(v) < 4 * 1024 ** 3:
                return True
        except OSError:
            pass
    return False


@dataclass
class Dataset:
    name: str
    C: pd.DataFrame
    H: pd.DataFrame
    L: pd.DataFrame
    TV: pd.DataFrame
    meta: pd.DataFrame
    index: pd.DataFrame
    O: pd.DataFrame | None = None
    sector: pd.DataFrame | None = None
    admin: pd.DataFrame | None = None          # 관리종목·투자주의환기 지정(bool)
    CAP: pd.DataFrame | None = None            # 시가총액(억원)
    MKT: pd.DataFrame | None = None            # 그날 소속 시장 1=KOSPI 2=KOSDAQ (시점별)
    notes: dict = field(default_factory=dict)

    @property
    def market(self) -> pd.Series:
        return self.meta["market"].reindex(self.C.columns).fillna("KOSPI")

    @property
    def markets(self) -> list[str]:
        return sorted(self.market.unique().tolist())

    @property
    def bench(self) -> pd.Series:
        col = "BENCH" if "BENCH" in self.index else self.index.columns[0]
        return self.index[col].reindex(self.C.index).ffill()

    def index_for(self, market: str) -> pd.Series:
        col = market if market in self.index else ("KOSPI" if "KOSPI" in self.index else self.index.columns[0])
        return self.index[col].reindex(self.C.index).ffill()

    def summary(self) -> dict:
        C = self.C
        alive = C.notna().sum(axis=1)
        last = C.apply(lambda s: s.last_valid_index())
        return {
            "기간": f"{C.index[0].date()} ~ {C.index[-1].date()}",
            "거래일 수": len(C),
            "종목 수": C.shape[1],
            "시장별 종목 수": self.market.value_counts().to_dict(),
            "일평균 상장 종목": int(alive.mean()),
            "중도 상장폐지(자료 종료) 종목": int((last < C.index[-1] - pd.Timedelta(days=20)).sum()),
            "시가 자료": self.O is not None,
            "업종 자료": self.sector is not None,
            "관리종목 자료": self.admin is not None,
            "시가총액 자료": self.CAP is not None,
            "시점별 시장 소속": self.MKT is not None,
            "지수 열": list(self.index.columns),
        }


def list_datasets(data_dir: str = DATA_DIR) -> list[str]:
    if not os.path.isdir(data_dir):
        return []
    return sorted(d for d in os.listdir(data_dir)
                  if os.path.isfile(os.path.join(data_dir, d, "C.parquet")))


def _rp(path):
    return pd.read_parquet(path) if os.path.isfile(path) else None


def release_memory():
    """gc 후 해제된 힙을 운영체제에 돌려준다 (리눅스 glibc). 큰 데이터셋을 만든 직후 메모리 한도 초과 방지."""
    import gc
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_dataset(name: str, data_dir: str = DATA_DIR) -> Dataset:
    p = os.path.join(data_dir, name)
    C = pd.read_parquet(f"{p}/C.parquet")
    C.index = pd.to_datetime(C.index)
    C = C.loc[:, C.notna().any()]
    C = C[C.notna().sum(axis=1) >= max(1, int(0.05 * C.shape[1]))]      # 거의 전 종목이 공란인 날 제거
    X = _rp(f"{p}/_krx_extra.parquet")                # KRX OPEN API 임시 행 (긴 형식) → 패널 끝에 붙인다
    if X is not None and len(X):
        X["date"] = pd.to_datetime(X["date"])
        X = X[X["date"] > C.index.max()].drop_duplicates(["date", "code"], keep="last")
        if len(X):
            C = pd.concat([C, X.pivot(index="date", columns="code", values="C")])
    else:
        X = None
    al = lambda df: None if df is None else df.reindex(index=C.index, columns=C.columns)
    ds = Dataset(
        name=name, C=C,
        H=al(_rp(f"{p}/H.parquet")), L=al(_rp(f"{p}/L.parquet")), TV=al(_rp(f"{p}/TV.parquet")),
        O=al(_rp(f"{p}/O.parquet")), sector=al(_rp(f"{p}/sector.parquet")), admin=al(_rp(f"{p}/admin.parquet")),
        CAP=al(_rp(f"{p}/CAP.parquet")), MKT=al(_rp(f"{p}/MKT.parquet")),
        meta=_rp(f"{p}/meta.parquet"), index=_rp(f"{p}/index.parquet"),
    )
    if X is not None and len(X):
        for k in ("H", "L", "O", "TV", "CAP", "MKT", "admin"):
            df = getattr(ds, k)
            if df is None:
                continue
            pv = X.pivot(index="date", columns="code", values=k).reindex(columns=df.columns)
            df.loc[pv.index] = pv.astype(df.dtypes.iloc[0]).values if k != "admin" else pv.fillna(False).astype(bool).values
        if ds.meta is not None:
            nm = X.drop_duplicates("code", keep="last").set_index("code")
            add = nm.loc[[c for c in nm.index if c not in ds.meta.index]]
            if len(add):
                extra = pd.DataFrame({"name": add["name"], "market": add["MKT"].map({1.0: "KOSPI", 2.0: "KOSDAQ"})})
                extra.index.name = ds.meta.index.name
                ds.meta = pd.concat([ds.meta, extra])
    for k in (("TV", "CAP") if low_memory_mode() else ()):  # 저메모리 모드: 거래대금 float32 (가격은 정밀도 유지)
        v = getattr(ds, k)
        if v is not None and (v.dtypes == "float64").all():
            setattr(ds, k, v.astype("float32"))
    ds.index.index = pd.to_datetime(ds.index.index)
    ds.index = ds.index.reindex(C.index).ffill()
    for k in ("C", "H", "L", "TV"):
        if getattr(ds, k) is None:
            raise FileNotFoundError(f"{p}/{k}.parquet 없음")
    return ds


def save_dataset(ds: Dataset, data_dir: str = DATA_DIR):
    p = os.path.join(data_dir, ds.name)
    os.makedirs(p, exist_ok=True)
    for k in ("C", "H", "L", "TV", "O", "sector", "admin", "CAP", "MKT"):
        df = getattr(ds, k)
        if df is not None:
            df.to_parquet(f"{p}/{k}.parquet")
    ds.meta.to_parquet(f"{p}/meta.parquet")
    ds.index.to_parquet(f"{p}/index.parquet")


def make_sample_dataset(n_kospi=120, n_kosdaq=60, start="2015-01-02", end="2025-12-31", seed=7) -> Dataset:
    """실데이터 없이 앱·테스트를 돌리기 위한 합성 데이터 (추세·국면·상장폐지 포함)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    T = len(dates)
    # 시장 국면: 상승/하락 구간이 번갈아 나오는 지수
    regime = np.sign(np.sin(np.arange(T) / 180.0) + 0.3)
    mkt_ret = 0.0004 * regime + rng.normal(0, 0.011, T)
    cols, metas = [], []
    Cs, Hs, Ls, Os, TVs = {}, {}, {}, {}, {}
    for m, n, vol in (("KOSPI", n_kospi, 0.018), ("KOSDAQ", n_kosdaq, 0.028)):
        for j in range(n):
            code = f"{'A' if m == 'KOSPI' else 'Q'}{j:05d}0"
            beta = rng.uniform(0.6, 1.4)
            drift = rng.normal(0.0002, 0.0004)
            # 종목별 추세 국면 (자기상관 있는 드리프트)
            local = np.cumsum(rng.normal(0, 0.00004, T))
            r = beta * mkt_ret + drift + local + rng.normal(0, vol, T)
            r = np.clip(r, -0.29, 0.29)
            px = 10000 * np.exp(np.cumsum(r))
            rng_ = np.abs(rng.normal(0, vol * 0.8, T)) * px
            o = px / np.exp(r) * (1 + rng.normal(0, vol * 0.3, T))
            h = np.maximum.reduce([px, o]) + rng_ * 0.5
            l = np.minimum.reduce([px, o]) - rng_ * 0.5
            tv = np.exp(rng.normal(np.log(80 if m == "KOSPI" else 40), 0.6, T)) * (1 + 3 * np.abs(r) / vol * 0.2)
            life = slice(0, T)
            if rng.random() < 0.08:                       # 상장폐지
                cut = rng.integers(T // 3, T - 50)
                life = slice(0, cut)
            s = np.full(T, np.nan)
            for d_, arr in ((Cs, px), (Hs, h), (Ls, l), (Os, o), (TVs, tv)):
                v = s.copy(); v[life] = arr[life]; d_[code] = v
            metas.append((code, f"샘플{m}{j}", m))
    mk = lambda d: pd.DataFrame(d, index=dates)
    meta = pd.DataFrame(metas, columns=["code", "name", "market"]).set_index("code")
    idx_k = 1000 * np.exp(np.cumsum(mkt_ret))
    idx_q = 1000 * np.exp(np.cumsum(1.3 * mkt_ret + rng.normal(0, 0.004, T)))
    index = pd.DataFrame({"KOSPI": idx_k, "KOSDAQ": idx_q, "BENCH": idx_k * np.exp(np.arange(T) * 0.00008)}, index=dates)
    sec = pd.DataFrame(np.repeat(np.array([f"업종{i % 8}" for i in range(len(meta))])[None, :], T, 0),
                       index=dates, columns=meta.index)
    C = mk(Cs)
    shares = pd.Series(np.exp(rng.normal(np.log(2e6), 1.0, len(meta))), index=meta.index)    # 발행주식수(가상)
    cap = (C * shares / 1e8).astype("float32")                                            # 억원
    return Dataset(name="sample", C=C, H=mk(Hs), L=mk(Ls), O=mk(Os), TV=mk(TVs),
                   meta=meta, index=index, sector=sec, CAP=cap, notes={"synthetic": True})
