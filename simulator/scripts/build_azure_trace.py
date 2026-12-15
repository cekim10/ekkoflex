#!/usr/bin/env python3
"""Build a simulator request trace from the Azure Functions 2019 dataset (Shahrad et al., ATC'20).

Input:  data/azure2019/invocations_per_function_md.anon.d01.csv  (per-minute invocation counts, 2019-07-15)
        data/azure2019/function_durations_percentiles.anon.d01.csv
Output: data/azure2019/trace_<rate>.csv with columns timestamp, func_id, svc_scale

Reconstruction (stated in the paper):
  * window: the busiest W consecutive minutes of day 1;
  * functions: the top-F functions by invocations in the window, ranked (func_id 0 = most popular);
    the remaining tail is dropped and its share reported;
  * time compression: one trace minute -> `slot_s` seconds of simulated time; per-minute volume is
    scaled so that the mean arrival rate equals `rate` req/s, and each minute's requests are assigned
    to functions in proportion to that minute's per-function counts (Poisson arrivals inside a slot);
  * service time: per-function average duration relative to the invocation-weighted median,
    clipped to [1/10, 10] and renormalised so the invocation-weighted mean scale is 1. The simulator
    multiplies its base service time (8 ms mean) by this scale, so the mean load matches the synthetic runs
    while relative per-function heterogeneity follows the trace.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/azure2019")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rates", type=float, nargs="+", default=[10000.0, 20000.0, 30000.0])
    ap.add_argument("--window-min", type=int, default=60)
    ap.add_argument("--slot-s", type=float, default=0.05)
    ap.add_argument("--top-funcs", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2019)
    a = ap.parse_args()

    inv = pd.read_csv(D / "invocations_per_function_md.anon.d01.csv")
    mins = [str(i) for i in range(1, 1441)]
    m = inv[mins].to_numpy(np.int64)
    per_min = m.sum(0)
    W = a.window_min
    roll = np.convolve(per_min, np.ones(W, dtype=np.int64), mode="valid")
    start = int(np.argmax(roll))
    win = m[:, start:start + W]
    tot = win.sum(1)
    order = np.argsort(-tot)[: a.top_funcs]
    kept_share = float(tot[order].sum() / tot.sum())
    win = win[order]

    dur = pd.read_csv(D / "function_durations_percentiles.anon.d01.csv")
    keys = ["HashOwner", "HashApp", "HashFunction"]
    sel = inv.iloc[order][keys].reset_index(drop=True)
    sel = sel.merge(dur[keys + ["Average"]].drop_duplicates(keys), on=keys, how="left")
    avg = sel["Average"].to_numpy(float)
    has = np.isfinite(avg) & (avg > 0)
    w = tot[order].astype(float)
    srt = np.argsort(avg[has])
    cw = np.cumsum(w[has][srt]) / w[has].sum()
    med = float(avg[has][srt][np.searchsorted(cw, 0.5)])
    scale = np.ones(len(order))
    scale[has] = np.clip(avg[has] / med, 0.1, 10.0)
    scale /= float((scale * w).sum() / w.sum())

    rng = np.random.default_rng(a.seed)
    meta = dict(source="Azure Functions 2019, day 1 (2019-07-15)", window_start_minute=start + 1, window_minutes=W,
                slot_s=a.slot_s, top_funcs=a.top_funcs, top_funcs_share=kept_share,
                trace_inv_per_min_mean=float(per_min[start:start + W].mean()),
                trace_inv_per_min_cv_window=float(per_min[start:start + W].std() / per_min[start:start + W].mean()),
                duration_weighted_median_ms=med, functions_with_duration=int(has.sum()),
                svc_scale_p10_p50_p90=[float(x) for x in np.percentile(scale, [10, 50, 90])], traces={})
    col = win.sum(0).astype(float)
    for rate in a.rates:
        n_slot = rate * a.slot_s * col / col.mean()
        rows_t, rows_f = [], []
        for k in range(W):
            n = int(rng.poisson(n_slot[k]))
            p = win[:, k] / max(1, win[:, k].sum())
            f = rng.choice(len(order), size=n, p=p)
            t = k * a.slot_s + np.sort(rng.random(n)) * a.slot_s
            rows_t.append(t)
            rows_f.append(f)
        t = np.concatenate(rows_t)
        f = np.concatenate(rows_f)
        out = pd.DataFrame(dict(timestamp=t, func_id=f, svc_scale=scale[f]))
        p = D / f"trace_{int(rate)}.csv"
        out.to_csv(p, index=False, float_format="%.6f")
        meta["traces"][str(int(rate))] = dict(path=str(p), requests=len(out), duration_s=W * a.slot_s,
                                              distinct_funcs=int(out.func_id.nunique()),
                                              top10_func_share=float(out.func_id.value_counts().iloc[:10].sum() / len(out)))
    (D / "trace_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
