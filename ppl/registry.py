"""실험 기록: experiments/runs.jsonl (메타·지표·스펙) + experiments/navs/<id>.parquet (일간 NAV)."""
from __future__ import annotations
import json, os, time, uuid
import pandas as pd

EXP_DIR = os.environ.get("PPL_EXPERIMENTS", "./experiments")


def _clean(d):
    out = {}
    for k, v in d.items():
        try:
            json.dumps(v)
            out[k] = v
        except TypeError:
            out[k] = float(v) if hasattr(v, "__float__") else str(v)
    return out


def log_run(spec, dataset, metrics: dict, nav: pd.Series, gross: pd.Series | None = None, note="") -> str:
    os.makedirs(os.path.join(EXP_DIR, "navs"), exist_ok=True)
    rid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    rec = {"id": rid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "name": spec["name"], "dataset": dataset,
           "note": note, "metrics": {k: _clean(v) for k, v in metrics.items()}, "spec": spec}
    with open(os.path.join(EXP_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    df = pd.DataFrame({"nav": nav})
    if gross is not None:
        df["gross"] = gross
    df.to_parquet(os.path.join(EXP_DIR, "navs", f"{rid}.parquet"))
    return rid


def list_runs() -> list[dict]:
    p = os.path.join(EXP_DIR, "runs.jsonl")
    if not os.path.isfile(p):
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return out


def load_nav(rid) -> pd.DataFrame | None:
    p = os.path.join(EXP_DIR, "navs", f"{rid}.parquet")
    return pd.read_parquet(p) if os.path.isfile(p) else None


def delete_run(rid):
    runs = [r for r in list_runs() if r["id"] != rid]
    with open(os.path.join(EXP_DIR, "runs.jsonl"), "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    p = os.path.join(EXP_DIR, "navs", f"{rid}.parquet")
    if os.path.isfile(p):
        os.remove(p)


def spec_diff(a: dict, b: dict, prefix="") -> list[tuple]:
    """두 스펙의 다른 값 목록 [(경로, a값, b값)]."""
    out = []
    for k in sorted(set(a) | set(b)):
        if k == "name":
            continue
        va, vb = a.get(k), b.get(k)
        p = f"{prefix}{k}"
        if isinstance(va, dict) and isinstance(vb, dict):
            out += spec_diff(va, vb, p + ".")
        elif va != vb:
            out.append((p, va, vb))
    return out
