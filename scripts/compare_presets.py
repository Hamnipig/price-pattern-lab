"""두 데이터셋에서 내장 프리셋 백테스트를 같은 기간으로 돌려 비교한다.

    python scripts/compare_presets.py --a-dir ../ppl-data --b-dir /tmp/krxbuild [--end 2026-12-01]
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("PPL_LOWMEM", "0")

import pandas as pd  # noqa: E402

from ppl.data import load_dataset  # noqa: E402
from ppl.engine import backtest  # noqa: E402
from ppl.features import FeatureStore  # noqa: E402
from ppl.metrics import perf_stats  # noqa: E402
from ppl.presets import BUILTIN  # noqa: E402
from ppl.strategy import build_signals  # noqa: E402

MAIN = ["v3 추세추종 (최종안)", "Jarvis v2 · Quality", "Jarvis v2 · Power", "Jarvis v2 · Impulse",
        "하락장 RS 리더 · 눌림매수 (대형·단기)", "코스닥 중소형 RS 리더 · 눌림매수 (시총 1천억+)",
        "꾸준한 우상향 보유 (이평 추세 · 지수 국면 청산)"]


def run_all(data_dir, end, names):
    ds = load_dataset("krx_marcap", data_dir)
    if end:
        ds = ds.slice(None, end) if hasattr(ds, "slice") else ds
    fs = FeatureStore(ds)
    out = {}
    for n in names:
        spec = BUILTIN[n]() if callable(BUILTIN[n]) else BUILTIN[n]
        if end:
            spec.setdefault("period", {})["end"] = end
        sig = build_signals(fs, spec)
        r = backtest(fs, sig, spec)
        res = r[0] if isinstance(r, tuple) else r
        ps = perf_stats(res.nav)
        out[n] = {"신호": int((sig.entry & sig.regime).values.sum()), "CAGR": round(100 * ps["CAGR"], 2),
                  "Sharpe": round(ps["Sharpe"], 3), "MDD": round(100 * ps["MDD"], 2), "평균노출": round(100 * float(res["gross"].mean()), 2)}
        print(n, out[n], flush=True)
        del sig, r, res
        gc.collect()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--end", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    names = list(BUILTIN) if a.all else MAIN
    A = run_all(a.a_dir, a.end, names)
    B = run_all(a.b_dir, a.end, names)
    rows = [{"전략": n, **{f"A {k}": v for k, v in A[n].items()}, **{f"B {k}": v for k, v in B[n].items()}} for n in names]
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows).to_string(index=False))
    print(json.dumps({"A": A, "B": B}, ensure_ascii=False))
