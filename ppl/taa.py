"""월간 전술적 자산배분(TAA) — 13612W 상대모멘텀 + VAA Breadth + 시장신호 + 조건부 섹터 결합 + 앙상블 + 위험상한.

RODI LAB 4강 'Sector Plus' 노트북의 규칙을 그대로 옮기고, 자산 구성·파라미터를 설정으로 바꿀 수 있게 일반화했다.
  - 서브모델: fallback(상대모멘텀 상위 N, 빈 슬롯은 현금), breadth(bad asset 수 b → 안전비중 min(1, b/B)),
              signal(시장신호 양수 개수 → 위험비중 100/50/0%)
  - 결합: 기본 모델의 위험비중이 조건을 만족하는 달에만 섹터 모델로 교체
  - 앙상블: 모델별 비중표의 가중합 → 위험자산 총비중 상한(넘는 만큼 현금으로)
  - 수익률: t월 말 비중 × (t+1)월 수익률 (비중을 한 달 늦춰 적용, 미래 정보 없음)
"""
from __future__ import annotations
import copy
import io
import numpy as np
import pandas as pd

TYPES = {"fallback": "상대모멘텀 상위 N (빈 슬롯은 현금)",
         "breadth": "VAA Breadth (bad asset 수로 위험비중 조절)",
         "signal": "시장신호 (양수 신호 수로 위험비중 100/50/0%)"}


# ----------------------------------------------------------------------------- 데이터
class TAAData:
    """universes: 이름 → {"ret": 월간 수익률(소수), "score": 13612W 점수}. ref: 시장신호(양수 = 좋음)."""

    def __init__(self, universes: dict, ref: pd.DataFrame | None = None, source: str = ""):
        self.universes = universes
        self.ref = ref
        self.source = source

    @property
    def assets(self):
        out = []
        for u in self.universes.values():
            out += [c for c in u["ret"].columns if c not in out]
        return out

    def returns_all(self) -> pd.DataFrame:
        """노트북의 combined_returns: 첫 universe 기준, 나머지 universe의 새 자산만 옆에 붙이고 결측은 0."""
        names = list(self.universes)
        out = self.universes[names[0]]["ret"]
        for n in names[1:]:
            r = self.universes[n]["ret"]
            out = out.join(r.drop(columns=out.columns.intersection(r.columns)), how="outer")
        return out.fillna(0.0)

    def summary(self) -> dict:
        r = self.returns_all()
        return {"기간": f"{r.index[0]} ~ {r.index[-1]}", "월 수": len(r), "자산 수": r.shape[1],
                "universe": {k: list(v["ret"].columns) for k, v in self.universes.items()},
                "시장신호": list(self.ref.columns) if self.ref is not None else [], "출처": self.source}


def _bytes(file) -> bytes:
    if hasattr(file, "getvalue"):
        return file.getvalue()
    if hasattr(file, "read"):
        return file.read()
    with open(file, "rb") as f:
        return f.read()


def _month_index(idx):
    return pd.to_datetime(pd.Index(idx).astype(str)).to_period("M")


def _split_blocks(df: pd.DataFrame):
    """열 이름 규칙(x, x.1, x.2)으로 [월수익률, 12개월, 13612W] 블록과 나머지(시장신호)를 나눈다."""
    cols = [c for c in df.columns if isinstance(c, str)]
    base = [c for c in cols if f"{c}.1" in cols and f"{c}.2" in cols]
    b1 = [f"{c}.1" for c in base]
    b2 = [f"{c}.2" for c in base]
    used = set(base) | set(b1) | set(b2)
    ref = [c for c in cols if c not in used and not c.startswith("Unnamed") and not c.isdigit()]
    ret = df[base]
    m12 = df[b1].set_axis(base, axis=1)
    score = df[b2].set_axis(base, axis=1)
    return ret, m12, score, df[ref] if ref else None


def load_ra_raw(file, start="2005") -> TAAData:
    """RODI LAB 형식 엑셀(ra_raw1.xlsx): 시트 raw_9assets(기본 자산군) + raw_8sector(섹터), 3번째 행이 머리글.
    각 시트 = [월간수익률 | 12개월 | 13612W] 블록 + 시장신호 열(EM_equity, EM_bond)."""
    raw = _bytes(file)
    xl = pd.ExcelFile(io.BytesIO(raw))
    uni, ref = {}, None
    for sheet, name in (("raw_9assets", "base"), ("raw_8sector", "sector")):
        if sheet not in xl.sheet_names:
            continue
        df = pd.read_excel(xl, sheet_name=sheet, header=2)
        df = df.set_index(df.columns[0])
        df = df[df.index.notna()]
        df.index = _month_index(df.index)
        df.index.name = "date"
        df = df[~df.index.duplicated(keep="last")]
        ret, _, score, r = _split_blocks(df)
        uni[name] = {"ret": ret.loc[start:].astype(float), "score": score.loc[start:].astype(float)}
        if name == "base" and r is not None:
            ref = r.loc[start:].astype(float)
    if not uni:
        raise ValueError("raw_9assets / raw_8sector 시트를 찾지 못했습니다.")
    return TAAData(uni, ref, "RODI LAB 형식 (엑셀의 13612W 사용)")


def momentum_13612w(ret: pd.DataFrame) -> pd.DataFrame:
    """13612W = (12·r1 + 4·r3 + 2·r6 + 1·r12) / 4 (Keller & Keuning 2017, VAA). r_k = 최근 k개월 누적 수익률."""
    g = np.log1p(ret)

    def rk(k):
        return np.expm1(g.rolling(k, min_periods=k).sum())
    return (12 * rk(1) + 4 * rk(3) + 2 * rk(6) + rk(12)) / 4


def load_prices(file, kind="price", start=None) -> pd.DataFrame:
    """일반 형식: 첫 열 날짜, 나머지 열 = 자산별 가격(또는 월간 수익률). 월말로 맞춰 월간 수익률을 돌려준다."""
    name = getattr(file, "name", str(file))
    raw = _bytes(file)
    df = pd.read_csv(io.BytesIO(raw)) if name.lower().endswith(".csv") else pd.read_excel(io.BytesIO(raw))
    df = df.set_index(df.columns[0])
    df.index = pd.to_datetime(df.index)
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    if kind == "price":
        m = df.resample("ME").last()
        ret = m.pct_change(fill_method=None)
    else:
        ret = df.groupby(df.index.to_period("M")).apply(lambda x: (1 + x).prod(min_count=1) - 1)
        ret.index = ret.index.to_timestamp("M") if isinstance(ret.index, pd.PeriodIndex) else ret.index
    ret.index = _month_index(ret.index)
    if start:
        ret = ret.loc[start:]
    return ret


def data_from_returns(ret: pd.DataFrame, groups: dict, signal_assets=(), source="일반 형식 (13612W 직접 계산)") -> TAAData:
    """월간 수익률 한 표 + universe별 자산 목록 → TAAData. 시장신호는 지정 자산의 13612W."""
    score = momentum_13612w(ret)
    uni = {g: {"ret": ret[[c for c in cols if c in ret]], "score": score[[c for c in cols if c in ret]]}
           for g, cols in groups.items() if cols}
    ref = score[[c for c in signal_assets if c in score]] if signal_assets else None
    return TAAData(uni, ref if ref is not None and ref.shape[1] else None, source)


# ----------------------------------------------------------------------------- 서브모델 (노트북 규칙 그대로)
def model_fallback(ret, score, cash, n=4, warmup=12):
    w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
    for d in ret.index[warmup:]:
        cur = score.loc[d]
        sel = cur[cur >= cur[cash]]
        top = sel.nlargest(n).index
        w.loc[d, top] = 1 / n
        if len(top) < n:
            w.loc[d, cash] += 1 - len(top) / n
    return w


def model_breadth(ret, score, cash, n=4, B=4, breadth_assets=None, warmup=12, log=None):
    w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
    for d in ret.index[warmup:]:
        cur = score.loc[d]
        if breadth_assets is None:
            uni = cur.drop(labels=[cash], errors="ignore")
        else:
            uni = cur.loc[[a for a in breadth_assets if a in cur.index]]
        bad = int((uni <= 0).sum())
        safe = min(1.0, bad / B)
        risky = 1.0 - safe
        sel = cur[cur >= cur[cash]]
        top = sel.nlargest(n).index
        if len(top) > 0:
            w.loc[d, top] = risky / len(top)
        w.loc[d, cash] += safe
        if log is not None:
            log[d] = bad
    return w


def model_signal(ret, score, cash, signals: pd.DataFrame, n=4, warmup=12):
    w = pd.DataFrame(0.0, index=ret.index, columns=ret.columns)
    for d in ret.index[warmup:]:
        s = signals.loc[d]
        risky = 1.0 if (s > 0).all() else (0.5 if (s > 0).any() else 0.0)
        safe = 1.0 - risky
        cur = score.loc[d]
        top = cur.nlargest(n).index
        q = cur[top][cur[top] >= cur[cash]]
        if len(q) > 0:
            w.loc[d, q.index] = risky / n
            un = risky - len(q) * risky / n
        else:
            un = risky
        w.loc[d, cash] += safe + un
    return w


def combine_conditional(w_base, w_alt, risky, rule="eq1", thr=0.75):
    """기본 모델 위험비중이 100%(eq1) 또는 thr 초과(gt)인 달에는 대체(섹터) 모델 비중으로 교체."""
    allc = w_base.columns.union(w_alt.columns)
    a = w_base.reindex(columns=allc, fill_value=0.0)
    b = w_alt.reindex(columns=allc, fill_value=0.0).reindex(index=a.index, fill_value=0.0)
    rw = a[[x for x in risky if x in a.columns]].sum(axis=1)
    mask = np.isclose(rw, 1.0) if rule == "eq1" else (rw > thr).values
    out = a.copy()
    out.loc[mask] = b.loc[mask]
    return out, pd.Series(mask, index=a.index)


def cap_risky(w, risky, cash, cap=0.7):
    out = w.copy()
    cols = [x for x in risky if x in out.columns]
    tot = out[cols].sum(axis=1)
    scale = (cap / tot).clip(upper=1).fillna(1.0)
    out[cols] = out[cols].mul(scale, axis=0)
    out[cash] += (tot - cap).clip(lower=0)
    return out


# ----------------------------------------------------------------------------- 사양 · 실행
def preset_sector_plus():
    """RODI LAB 4강 Sector Plus (노트북 기본값)."""
    base_risky = ["sp", "nasdaq", "Dm", "india", "nikkei", "gold"]
    sector_risky = base_risky + ["kr_semicon", "kr_cosmetics", "kr_bank", "kr_healthcare", "us_tech", "us_semicon",
                                 "sp_growth", "tesla_chain"]
    return {
        "name": "Sector Plus (RODI 4강)",
        "cash": "t_bill", "safe": ["t_3y", "t_1y", "t_bill"],
        "risky": {"base": base_risky, "sector": sector_risky},
        "warmup": 12,
        "models": [
            {"id": "1_1", "type": "fallback", "universe": "base", "n": 4},
            {"id": "1_2", "type": "breadth", "universe": "base", "n": 4, "B": 4, "breadth": "base"},
            {"id": "1_3", "type": "signal", "universe": "base", "n": 4},
            {"id": "2_1", "type": "fallback", "universe": "sector", "n": 3},
            {"id": "2_2", "type": "breadth", "universe": "sector", "n": 3, "B": 6, "breadth": "sector"},
        ],
        "overlays": [
            {"id": "1_1→2_1", "base": "1_1", "alt": "2_1", "rule": "eq1", "thr": 1.0},
            {"id": "1_2→2_2", "base": "1_2", "alt": "2_2", "rule": "gt", "thr": 0.75},
        ],
        "ensemble": {"1_1": 1 / 6, "1_2": 1 / 6, "1_3": 1 / 6, "1_1→2_1": 0.25, "1_2→2_2": 0.25},
        "cap": 0.7, "cap_universe": "sector",
        "cost": 0.0, "eval_from": "data",
    }


def run_taa(data: TAAData, spec) -> dict:
    sp = copy.deepcopy(spec)
    cash, warm = sp["cash"], int(sp.get("warmup", 12))
    W, logs = {}, {}
    for m in sp["models"]:
        u = data.universes[m["universe"]]
        ret, sc = u["ret"], u["score"]
        if cash not in ret.columns:
            raise ValueError(f"현금(기준) 자산 '{cash}'가 universe '{m['universe']}'에 없습니다.")
        if m["type"] == "fallback":
            W[m["id"]] = model_fallback(ret, sc, cash, int(m["n"]), warm)
        elif m["type"] == "breadth":
            lg = {}
            ba = sp["risky"].get(m.get("breadth", m["universe"]))
            W[m["id"]] = model_breadth(ret, sc, cash, int(m["n"]), float(m["B"]), ba, warm, lg)
            logs[m["id"]] = pd.Series(lg, dtype=float)
        elif m["type"] == "signal":
            if data.ref is None:
                raise ValueError("시장신호 열이 없어 signal 모델을 쓸 수 없습니다.")
            W[m["id"]] = model_signal(ret, sc, cash, data.ref.reindex(ret.index), int(m["n"]), warm)
    switch = {}
    for o in sp.get("overlays", []):
        base_u = next(m["universe"] for m in sp["models"] if m["id"] == o["base"])
        W[o["id"]], switch[o["id"]] = combine_conditional(W[o["base"]], W[o["alt"]], sp["risky"][base_u],
                                                          o.get("rule", "eq1"), float(o.get("thr", 0.75)))
    ens = {k: v for k, v in sp["ensemble"].items() if v and k in W}
    first = W[next(iter(ens))]
    allc = first.columns
    for k in ens:
        allc = allc.union(W[k].columns)
    idx = first.index
    tot = sum(ens.values())
    comb = sum(W[k].reindex(index=idx, columns=allc, fill_value=0.0) * (v / tot) for k, v in ens.items())
    final = cap_risky(comb, sp["risky"][sp.get("cap_universe", "sector")], cash, float(sp["cap"])) \
        if sp.get("cap") is not None and sp["cap"] < 1 else comb
    R = data.returns_all().reindex(index=idx)
    res = {"weights": final, "pre_cap": comb, "models": W, "switch": switch, "bad_assets": logs,
           "ret_table": R, "spec": sp}
    res.update(evaluate(final, R, sp, cash))
    res["model_returns"] = pd.DataFrame({k: portfolio_returns(R, W[k].reindex(index=idx, columns=R.columns, fill_value=0.0))
                                         for k in W})
    return res


def portfolio_returns(R, w):
    return (R * w.reindex(columns=R.columns, fill_value=0.0).shift(1)).sum(axis=1)


def turnover(R, w, notebook=False):
    """편도 회전율 = Σ|실제 비중 − 목표 비중| / 2. 실제 비중 = 전월 목표 비중이 이번 달 수익률로 변한 값.
    notebook=True: 강의 노트북 계산 (수익률을 %로 보고 (100+r)/100 → 소수 수익률이면 가격 변화가 거의 반영되지 않음)."""
    w = w.reindex(columns=R.columns, fill_value=0.0)
    to = pd.Series(0.0, index=w.index)
    for i in range(1, len(w)):
        prev, cur = w.iloc[i - 1], w.iloc[i]
        g = (100 + R.iloc[i]) / 100 if notebook else 1 + R.iloc[i]
        v = (prev * g).fillna(0)
        if v.sum() <= 0:
            to.iloc[i] = 0.0 if notebook else cur.sum() / 2
            continue
        to.iloc[i] = (v / v.sum() - cur).abs().sum() / 2
    return to


def evaluate(w, R, sp, cash):
    gross = portfolio_returns(R, w)
    to = turnover(R, w)
    cost = (2 * to.shift(1).fillna(0)) * float(sp.get("cost", 0.0))     # 매매는 비중이 정해진 다음 달 초에 일어남
    net = gross - cost
    invested = w.sum(axis=1) > 0
    start = w.index[invested.values.argmax()] if invested.any() else w.index[0]
    if sp.get("eval_from") == "invested":
        net = net.loc[start + 1:]
    return {"returns": net, "gross_returns": gross, "turnover": to, "turnover_notebook": turnover(R, w, notebook=True),
            "first_invested": start}


def stats(r: pd.Series, w=None, risky=None, to=None) -> dict:
    r = r.dropna()
    if r.empty:
        return {}
    wealth = (1 + r).cumprod()
    n = len(r)
    vol = r.std() * np.sqrt(12)
    out = {"CAGR": wealth.iloc[-1] ** (12 / n) - 1, "변동성": vol,
           "Sharpe": r.mean() * 12 / vol if vol > 0 else np.nan, "MDD": (wealth / wealth.cummax() - 1).min(),
           "월 승률": (r > 0).mean(), "최악의 달": r.min(), "기간": f"{r.index[0]} ~ {r.index[-1]}"}
    out["Calmar"] = out["CAGR"] / -out["MDD"] if out["MDD"] < 0 else np.nan
    if w is not None and risky is not None:
        cols = [c for c in risky if c in w.columns]
        out["평균 위험자산 비중"] = w.loc[r.index[0]:, cols].sum(axis=1).mean()
    if to is not None:
        t = to.loc[r.index[0]:]
        out["연 회전율(편도)"] = t.groupby(t.index.year).sum().mean()
    return out


def yearly(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1)


def allocation_split(w, risky, safe):
    return pd.DataFrame({"위험자산": w[[c for c in risky if c in w]].sum(axis=1),
                         "안전자산": w[[c for c in safe if c in w]].sum(axis=1)})


def make_sample_ra_raw(path, seed=7, start="2004-01", end="2026-10"):
    """테스트·시연용 가상 ra_raw1.xlsx (실제 시장 아님). 구조는 강의 파일과 같다."""
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, end, freq="M")
    regime = np.cumsum(rng.normal(0, 1, len(idx))) * 0.002

    def series(mu, sig, beta=1.0):
        return mu + beta * regime + rng.normal(0, sig, len(idx))
    base = {"sp": series(0.007, 0.04), "nasdaq": series(0.009, 0.055, 1.3), "Dm": series(0.005, 0.045),
            "india": series(0.009, 0.06), "nikkei": series(0.004, 0.05), "t_3y": series(0.003, 0.008, 0),
            "t_1y": series(0.0025, 0.004, 0), "t_bill": np.abs(series(0.002, 0.0005, 0)), "gold": series(0.006, 0.045, -0.3)}
    sect = {"kr_semicon": series(0.01, 0.08, 1.5), "kr_cosmetics": series(0.004, 0.09), "kr_bank": series(0.005, 0.06),
            "kr_healthcare": series(0.007, 0.07), "us_tech": series(0.01, 0.06, 1.3), "us_semicon": series(0.012, 0.08, 1.6),
            "sp_growth": series(0.008, 0.05, 1.1), "tesla_chain": series(0.012, 0.12, 1.4)}
    for k in ("t_3y", "t_1y", "t_bill", "gold"):
        sect[k] = base[k]
    sig = {"EM_equity": series(0.006, 0.06), "EM_bond": series(0.004, 0.02, 0.3)}
    with pd.ExcelWriter(path) as xw:
        for sheet, d in (("raw_9assets", base), ("raw_8sector", sect)):
            ret = pd.DataFrame(d, index=idx.to_timestamp("M"))
            ret.iloc[:3, :2] = np.nan
            m12 = ret.rolling(12).apply(lambda x: np.prod(1 + x) - 1, raw=True)
            w13 = momentum_13612w(ret) * 4                        # 강의 파일처럼 /4를 하지 않은 척도 (순위·부호는 같음)
            s13 = pd.DataFrame({k: momentum_13612w(pd.DataFrame({k: v}, index=idx.to_timestamp("M")))[k] * 4
                                for k, v in sig.items()})
            out = pd.concat([ret, m12.add_suffix(".1"), w13.add_suffix(".2"), s13], axis=1)
            out.columns = [c.replace(".1", "").replace(".2", "") if False else c for c in out.columns]
            hdr = pd.DataFrame([[None] * (out.shape[1] + 1)] * 2)
            hdr.to_excel(xw, sheet_name=sheet, index=False, header=False)
            out2 = out.copy()
            out2.columns = [c.split(".")[0] for c in out.columns]   # 엑셀 머리글은 같은 이름 반복 (pandas가 .1 .2를 붙여 읽음)
            out2.index.name = None
            out2.to_excel(xw, sheet_name=sheet, startrow=2)
    return path
