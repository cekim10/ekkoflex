#!/usr/bin/env python3
"""Parallel experiment runner for the TPDS revision experiments.

Each job = (group, label, seed, overrides). Runs are written to
<out_root>/runs/<group>/<label>/seed<k>/ and one row of metrics per run is appended to
<out_root>/results.csv. Finished runs are skipped on re-invocation (resumable).
"""
from __future__ import annotations

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ekkoflex.config import Config
from ekkoflex.sim import run_simulation

BASE_CONFIG = Path(__file__).resolve().parents[1] / "ekkoflex" / "configs" / "rev_base.json"

SYSTEMS: dict[str, dict[str, Any]] = {
    # Original Ekko (IPDPS'25): identifier-progress routing, execute at the key's root node.
    "Ekko": dict(routing_policy="greedy_progress", placement_policy="anchor"),
    # Greedy: same cost function (Algorithm 1), instantaneous argmin at every decision.
    "Greedy": dict(routing_policy="static_score", placement_policy="static_score"),
    # Po2-Hop: power-of-two choices among progress-preserving candidates at each hop.
    "Po2-Hop": dict(routing_policy="po2", placement_policy="po2"),
    # EkkoFlex: Algorithm 1 cost + Algorithm 2 adaptive selection for routing and placement.
    "EkkoFlex": dict(routing_policy="exp3", placement_policy="exp3"),
}


def run_metrics(out_dir: Path, cfg: Config) -> dict[str, Any]:
    q = pd.read_csv(out_dir / "requests.csv.gz")
    diag = json.loads((out_dir / "revision_diag.json").read_text())
    lat = q["latency_ms"].to_numpy(float)
    qw = q["queue_ms"].to_numpy(float) + q["fwd_queue_ms"].to_numpy(float)
    warm = q.iloc[len(q) // 5:]  # discard first 20% as warm-up for steady-state metrics
    wl = warm["latency_ms"].to_numpy(float)
    wq = warm["queue_ms"].to_numpy(float) + warm["fwd_queue_ms"].to_numpy(float)
    row = {
        "success_rate": float(q["success"].mean()),
        "lat_mean": float(lat.mean()),
        "lat_p50": float(np.percentile(lat, 50)),
        "lat_p95": float(np.percentile(lat, 95)),
        "lat_p99": float(np.percentile(lat, 99)),
        "queue_mean": float(qw.mean()),
        "queue_p90": float(np.percentile(qw, 90)),
        "queue_p99": float(np.percentile(qw, 99)),
        "exec_queue_mean": float(q["queue_ms"].mean()),
        "ss_lat_mean": float(wl.mean()),
        "ss_lat_p95": float(np.percentile(wl, 95)),
        "ss_queue_mean": float(wq.mean()),
        "ss_queue_p90": float(np.percentile(wq, 90)),
        "cross_zone_frac": float((q["cross_zone_hops"] > 0).mean()),
        "cross_zone_hops_mean": float(q["cross_zone_hops"].mean()),
        "cold_frac": float(q["cold_start"].astype(float).mean()),
        "hops_mean": float(q["route_hops"].mean()),
        "hops_max": int(q["route_hops"].max()),
        "exec_at_root": float((q["exec_dist"] == 0).mean()),
        "exec_within1": float((q["exec_dist"] <= 1).mean()),
        "service_mean": float(q["service_ms"].mean()),
        "rtt_mean": float(q["rtt_ms"].mean()),
        "slo_viol": float((lat > cfg.slo_ms).mean()),
    }
    row.update(diag)
    return row


def _one(job: dict[str, Any]) -> dict[str, Any]:
    out_dir = Path(job["out_dir"])
    base = Config.from_json(job.get("base_config", str(BASE_CONFIG)))
    cfg = base.override(seed=job["seed"], **job["overrides"])
    done_flag = out_dir / "row.json"
    if done_flag.exists():
        return json.loads(done_flag.read_text())
    try:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            run_simulation(cfg, out_dir)
        row = {"group": job["group"], "label": job["label"], "seed": job["seed"]}
        row.update({k: v for k, v in job.get("tags", {}).items()})
        row.update(run_metrics(out_dir, cfg))
        done_flag.write_text(json.dumps(row))
        return row
    except Exception:
        return {"group": job["group"], "label": job["label"], "seed": job["seed"], "error": traceback.format_exc()}


def run_jobs(jobs: list[dict[str, Any]], out_root: str | Path, workers: int | None = None) -> pd.DataFrame:
    out_root = Path(out_root)
    for j in jobs:
        j["out_dir"] = str(out_root / "runs" / j["group"] / j["label"].replace(" ", "_").replace("/", "_") / f"seed{j['seed']}")
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if "error" in r:
                print(f"[ERR] {r['group']}/{r['label']}/seed{r['seed']}\n{r['error']}", flush=True)
            rows.append(r)
            if i % 20 == 0 or i == len(futs):
                print(f"  {i}/{len(futs)} done", flush=True)
    df = pd.DataFrame(rows)
    res = out_root / "results.csv"
    if res.exists():
        old = pd.read_csv(res)
        key = ["group", "label", "seed"]
        old = old.merge(df[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(res, index=False)
    return df
