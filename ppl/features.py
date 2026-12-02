"""지표 캐시. 같은 (지표, 기간) 조합은 한 번만 계산한다.

모든 지표는 t일 종가까지의 정보만 사용한다 (룩어헤드 없음).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data import Dataset


class FeatureStore:
    def __init__(self, ds: Dataset):
        self.ds = ds
        self._c: dict = {}
        C = ds.C
        self.C, self.H, self.L, self.TV, self.O = C, ds.H, ds.L, ds.TV, ds.O
        self.R = C.pct_change(fill_method=None)
        self.tradable = (ds.TV > 0) & C.notna()
        self.HLC3 = (ds.H + ds.L + C) / 3
        self.market = ds.market
        self.is_kosdaq = pd.DataFrame(np.repeat((self.market == "KOSDAQ").values[None, :], len(C), 0),
                                      index=C.index, columns=C.columns)
        self.is_common = pd.DataFrame(np.repeat(np.array([str(c)[-1] == "0" for c in C.columns])[None, :], len(C), 0),
                                      index=C.index, columns=C.columns)

    def _get(self, key, fn):
        if key not in self._c:
            self._c[key] = fn()
        return self._c[key]

    # --- 가격 ---
    def ma(self, n):
        return self._get(("ma", n), lambda: self.C.rolling(n, min_periods=n).mean())

    def std_ret(self, n):
        return self._get(("sd", n), lambda: self.R.rolling(n, min_periods=n).std())

    def atr(self, n=20):
        def f():
            Cp = self.C.shift(1)
            tr = np.fmax(np.fmax(self.H - self.L, (self.H - Cp).abs()), (self.L - Cp).abs())
            return tr.rolling(n, min_periods=n).mean()
        return self._get(("atr", n), f)

    def hh_prev(self, n):
        """직전 n일(t 미포함) 최고 종가."""
        return self._get(("hh", n), lambda: self.C.shift(1).rolling(n, min_periods=n).max())

    def ll_prev(self, n):
        return self._get(("ll", n), lambda: self.C.shift(1).rolling(n, min_periods=n).min())

    def near_high(self, n=252):
        return self._get(("nh", n), lambda: self.C / self.C.rolling(n, min_periods=n).max())

    def mom(self, n):
        return self._get(("mom", n), lambda: self.C / self.C.shift(n) - 1)

    def risk_adj_mom(self, n):
        return self._get(("ram", n), lambda: self.mom(n) / (self.std_ret(n) * np.sqrt(n)))

    def rsi(self, n):
        def f():
            d = self.C.diff()
            up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
            return 100 - 100 / (1 + up / dn.replace(0, np.nan))
        return self._get(("rsi", n), f)

    def zscore(self, n):
        return self._get(("z", n), lambda: (self.C - self.ma(n)) / self.C.rolling(n, min_periods=n).std())

    # --- 거래대금 ---
    def tvma(self, n=20):
        return self._get(("tvma", n), lambda: self.TV.rolling(n, min_periods=n).mean())

    def tv_ratio(self, n=20):
        """TV_t / TVMA_n(t) — t 포함 평균 (모델 원문 정의)."""
        return self._get(("tvr", n), lambda: self.TV / self.tvma(n))

    # --- 횡단면 ---
    def xs_quantile_by_market(self, df, mask, q):
        out = pd.DataFrame(np.nan, index=df.index, columns=df.columns)
        for m in self.market.unique():
            cols = self.market.index[self.market == m]
            qq = df[cols].where(mask[cols]).quantile(q, axis=1)
            out[cols] = np.repeat(qq.values[:, None], len(cols), axis=1)
        return out

    def pct_rank(self, df, mask):
        return df.where(mask).rank(axis=1, pct=True)
