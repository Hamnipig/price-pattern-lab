"""지표 캐시. 같은 (지표, 기간) 조합은 한 번만 계산한다.

모든 지표는 t일 종가까지의 정보만 사용한다 (룩어헤드 없음).
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from .data import Dataset, low_memory_mode


class FeatureStore:
    def __init__(self, ds: Dataset):
        self.ds = ds
        self._c: dict = {}
        self.lowmem = low_memory_mode()
        C = ds.C
        self.C, self.H, self.L, self.TV, self.O = C, ds.H, ds.L, ds.TV, ds.O
        self.R = C.pct_change(fill_method=None)
        if self.lowmem:
            self.R = self.R.astype("float32")
        self.tradable = (ds.TV > 0) & C.notna()
        self.HLC3 = (ds.H + ds.L + C) / 3
        if self.lowmem:
            self.HLC3 = self.HLC3.astype("float32")
        self.market = ds.market
        self.is_kosdaq = pd.DataFrame(np.repeat((self.market == "KOSDAQ").values[None, :], len(C), 0),
                                      index=C.index, columns=C.columns)
        self.is_common = pd.DataFrame(np.repeat(np.array([str(c)[-1] == "0" for c in C.columns])[None, :], len(C), 0),
                                      index=C.index, columns=C.columns)

    def _get(self, key, fn):
        if key not in self._c:
            v = fn()
            if self.lowmem and isinstance(v, pd.DataFrame) and v.shape[1] > 10 and (v.dtypes == "float64").all():
                v = v.astype("float32")                # 메모리 절반 (웹 무료 서버 한도 대응)
            self._c[key] = v
        return self._c[key]

    # --- 시장 대비 (상대강도) ---
    def mkt_index_panel(self):
        """종목별 '그날 소속 시장' 지수 (시점별 MKT가 있으면 그 날짜 기준, 없으면 현재 시장)."""
        def f():
            C = self.C
            k = self.ds.index_for("KOSPI").reindex(C.index).values[:, None]
            q = self.ds.index_for("KOSDAQ").reindex(C.index).values[:, None]
            M = getattr(self.ds, "MKT", None)
            if M is not None:
                Mm = M.reindex(index=C.index, columns=C.columns).ffill().bfill()
                isq = (Mm == 2).values | (Mm.isna().values & self.is_kosdaq.values)
            else:
                isq = self.is_kosdaq.values
            return pd.DataFrame(np.where(isq, q, k), index=C.index, columns=C.columns)
        return self._get("mktidx", f)

    def rs_line(self):
        """상대강도선 = 종가 ÷ 소속 시장 지수."""
        return self._get("rsline", lambda: self.C / self.mkt_index_panel())

    def excess_ret(self, n):
        """n일 수익률 − 같은 기간 소속 시장 지수 수익률."""
        def f():
            I = self.mkt_index_panel()
            return (self.C / self.C.shift(n) - 1) - (I / I.shift(n) - 1)
        return self._get(("exret", n), f)

    def info_discreteness(self, n):
        """Da·Gurun·Warachka(2014) 정보 불연속성 ID = sign(n일 수익률) × (하락일 비율 − 상승일 비율).
        음수일수록 '작은 상승이 꾸준히 쌓인' 연속형 추세."""
        def f():
            r = self.C.pct_change(fill_method=None)
            pos = (r > 0).astype(float).rolling(n, min_periods=n).mean()
            neg = (r < 0).astype(float).rolling(n, min_periods=n).mean()
            return np.sign(self.C / self.C.shift(n) - 1) * (neg - pos)
        return self._get(("fip", n), f)

    def bottom_alert(self):
        """바닥 반등 알림 (2026-12 검토용). 1=급락 뒤 거래량 동반 급반등, 2=크게 밀린 뒤 50일선 회복,
        3=하락 추세 뒤 20일선 돌파·안착(직전 20일 중 15일 이상 20일선 아래 & 60일선 하락 중 → 20일선 상향 돌파 →
          돌파일 포함 3일 연속 20일선 위 & 20일선 5일 전보다 상승 & 5일 평균 거래대금 ≥ 60일 평균 × 1.2),
        4=20일선 돌파 후 추세 지속·초기(바닥권 돌파: 직전 20일 중 12일 이상 20일선 아래 & 52주 고점 대비 −20% 이하 →
          5거래일 전 20일선 상향 돌파 → 돌파일부터 6일 연속 20일선 위 & 20일선 5일 전보다 상승 & 돌파일 종가보다 위 &
          최근 6일 최고 종가의 97% 이상 & 20일선 대비 이격 10% 이하(초기) & 시장 대비 5일 초과수익 > 0 &
          10일 평균 거래대금 ≥ 60일 평균 × 1.2), 0=없음.
        실데이터 점검: 알림 종목은 이후 60일 수익률 중앙값이 낮고 −20% 손실 확률이 높다 → 매수 신호가 아니라 '재료 확인' 목록."""
        def f():
            f32 = lambda x: x.astype("float32", copy=False)
            C = f32(self.C)
            dd = C / f32(self.ds.H).rolling(252, min_periods=200).max() - 1
            TV = f32(self.ds.TV)
            tvr = TV.rolling(5).mean() / TV.rolling(60).mean()
            del TV
            vol_ok = (tvr >= 1.5).values
            del tvr
            s1 = ((dd <= -0.40) & (C / f32(self.ds.L).rolling(20).min() - 1 >= 0.20) & (C / C.shift(5) - 1 >= 0.15)).values & vol_ok
            ma50 = C.rolling(50).mean()
            gap = C / ma50 - 1
            s2 = ((dd <= -0.30) & (C > ma50) & (C.shift(1) <= ma50.shift(1)) & (gap.rolling(20).min().shift(1) <= -0.20)).values & vol_ok
            del dd, ma50, gap
            ma20 = C.rolling(20).mean(); ma60 = C.rolling(60).mean()
            above = C > ma20
            cross = above & ~above.shift(1, fill_value=False)
            down_before = ((~above).astype("float32").shift(1).rolling(20).sum() >= 15) & (ma60 < ma60.shift(20))
            cross_ok = (cross & down_before).shift(2, fill_value=False)                        # 2일 전 돌파
            held = above.astype("float32").rolling(3).sum() >= 3                               # 돌파일 포함 3일 연속 위
            TV = f32(self.ds.TV)
            vol2 = (TV.rolling(5).mean() >= 1.2 * TV.rolling(60).mean()).values
            del TV
            s3 = (cross_ok & held & (ma20 > ma20.shift(5))).values & vol2
            del down_before, cross_ok, held
            # 4: 20일선 돌파 후 추세 지속(초기) — 돌파 5거래일 뒤에 판정
            k = 5
            dd = C / f32(self.ds.H).rolling(252, min_periods=200).max() - 1
            pre = ((~above).astype("float32").shift(1).rolling(20).sum() >= 12) & (dd <= -0.20)
            del dd
            c4 = (cross & pre).shift(k, fill_value=False)
            c4 &= above.astype("float32").rolling(k + 1).sum() >= k + 1
            c4 &= (ma20 > ma20.shift(5)) & (C > C.shift(k)) & (C >= 0.97 * C.rolling(k + 1).max())
            c4 &= (C / ma20 - 1) <= 0.10
            c4 &= f32(self.excess_ret(5)) > 0
            TV = f32(self.ds.TV)
            vol4 = (TV.rolling(10).mean() >= 1.2 * TV.rolling(60).mean()).values
            del TV
            s4 = c4.values & vol4
            del ma20, ma60, above, cross, pre, c4
            return pd.DataFrame(np.where(s1, 1, np.where(s2, 2, np.where(s3, 3, np.where(s4, 4, 0)))).astype("int8"),
                                index=C.index, columns=C.columns)
        return self._get("bottom_alert", f)

    def bottom_alert_recent(self, n=60):
        """최근 n거래일 안에 바닥 반등 알림이 있었는지."""
        # 경고·제외 관문은 검증한 1·2번 알림만 쓴다 (3·4번 20일선 돌파 계열은 검토 목록 전용)
        return self._get(("bottom_alert_recent", n),
                         lambda: self.bottom_alert().isin([1, 2]).astype("float32").rolling(n, min_periods=1).max().fillna(0) > 0)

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

    def hh_high_prev(self, n):
        """직전 n일(t 미포함) 최고 '고가'."""
        return self._get(("hhh", n), lambda: self.H.shift(1).rolling(n, min_periods=n).max())

    def ema(self, n):
        return self._get(("ema", n), lambda: self.C.ewm(span=n, adjust=False, min_periods=n).mean())

    def macd(self, fast=12, slow=26, sig=9):
        """MACD = EMA(fast) − EMA(slow), 신호선 = MACD의 EMA(sig). (MACD, 신호선) — 가격 단위라 비교는 부호·교차만 쓴다."""
        def f():
            m = (self.C.ewm(span=fast, adjust=False, min_periods=slow).mean()
                 - self.C.ewm(span=slow, adjust=False, min_periods=slow).mean())
            return m, m.ewm(span=sig, adjust=False, min_periods=sig).mean()
        return self._get(("macd", fast, slow, sig), f)

    def reg_trend(self, n=90):
        """로그 종가의 n일 선형회귀: (연율화 기울기, R²). Clenow(2015) '조정 기울기' = 연율 기울기 × R² 재료.
        연율 기울기 = exp(일 기울기 × 252) − 1. 창 안에 빈 값이 있으면 NaN."""
        def f():
            y = np.log(self.C.where(self.C > 0)).astype("float64")
            t = pd.Series(np.arange(len(y), dtype="float64"), index=y.index)
            Sy = y.rolling(n, min_periods=n).sum()
            Syy = (y * y).rolling(n, min_periods=n).sum()
            Sty = y.mul(t, axis=0).rolling(n, min_periods=n).sum()
            t0 = t - (n - 1)                                   # 창 첫날의 t
            Sxy = Sty.sub(Sy.mul(t0, axis=0))                  # x = t − t0 (0..n−1)
            sx, sxx = n * (n - 1) / 2, (n - 1) * n * (2 * n - 1) / 6
            cov = Sxy - sx * Sy / n
            varx = sxx - sx * sx / n
            vary = Syy - Sy * Sy / n
            slope = cov / varx
            r2 = (cov * cov / (varx * vary)).where(vary > 1e-12).clip(0, 1)
            return (np.exp(slope * 252) - 1).astype("float32"), r2.astype("float32")
        return self._get(("regtrend", n), f)

    def mom_skip(self, n, skip):
        """Skip-k 모멘텀: C(t-skip)/C(t-n) - 1 (예: 12개월 수익률에서 최근 1개월 제외)."""
        return self._get(("momskip", n, skip), lambda: self.C.shift(skip) / self.C.shift(n) - 1)

    # --- 시장 폭 (종목을 한 표씩 세는 bottom-up 지표, 단위 %) ---
    def breadth(self, kind, mask, mask_key, fast=20, slow=40, ma_n=200, hl_n=252, smooth=1):
        """시장별 시장 폭 시계열. 반환 DataFrame(index=날짜, columns=시장).
        kind: net_adv (순상승비율) | trend (추세 폭) | above_ma (N일선 위 비중) | hi_lo (신고가−신저가)."""
        key = ("breadth", kind, fast, slow, ma_n, hl_n, smooth, mask_key)
        def f():
            C = self.C
            if kind == "net_adv":
                R = self.R.where(mask)
                valid = R.notna()
                num = (R > 0).astype(float) - (R < 0).astype(float)
            elif kind == "trend":
                # '전일보다 상승' 판정은 정밀도에 민감해 float64로 따로 계산 (캐시하지 않음)
                C64 = C.astype("float64")
                mf = C64.rolling(fast, min_periods=fast).mean()
                ms = C64.rolling(slow, min_periods=slow).mean()
                u = (mf > ms) & (mf.diff() > 0) & (ms.diff() > 0)
                d = (mf < ms) & (mf.diff() < 0) & (ms.diff() < 0)
                valid = ms.notna() & ms.shift(1).notna() & mask
                num = u.astype(float) - d.astype(float)
            elif kind == "trend_pos":
                C64 = C.astype("float64")
                mf = C64.rolling(fast, min_periods=fast).mean()
                ms = C64.rolling(slow, min_periods=slow).mean()
                valid = ms.notna() & ms.shift(1).notna() & mask
                num = ((mf > ms) & (mf.diff() > 0) & (ms.diff() > 0)).astype(float)
            elif kind == "above_ma":
                m = self.ma(ma_n)
                valid = m.notna() & mask
                num = (C > m).astype(float)
            elif kind == "hi_lo":
                hi = C.rolling(hl_n, min_periods=hl_n).max()
                lo = C.rolling(hl_n, min_periods=hl_n).min()
                valid = hi.notna() & mask
                num = (C >= hi).astype(float) - (C <= lo).astype(float)
            else:
                raise KeyError(kind)
            num = num.where(valid)
            out = {}
            for mk in self.market.unique():
                cols = self.market.index[self.market == mk]
                n_ = valid[cols].sum(axis=1)
                v = 100 * num[cols].sum(axis=1) / n_.where(n_ >= 20)
                out[mk] = v.rolling(smooth, min_periods=smooth).mean() if smooth > 1 else v
            return pd.DataFrame(out)
        return self._get(key, f)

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
