from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from .config import Config
from .topology import Topology
from .workload import RequestSpec


EPS = 1e-12


def _gini(x: np.ndarray) -> float:
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if np.allclose(arr, 0.0):
        return 0.0
    if np.min(arr) < 0.0:
        arr = arr - np.min(arr)
    arr = np.sort(arr)
    n = arr.size
    idx = np.arange(1, n + 1, dtype=float)
    denom = float(n * np.sum(arr))
    if denom <= 0.0:
        return float("nan")
    return float((2.0 * np.sum(idx * arr)) / denom - (n + 1.0) / n)


def _safe_entropy_from_counts(counts: np.ndarray) -> float:
    if counts.size == 0:
        return float("nan")
    p = counts / max(EPS, float(np.sum(counts)))
    p = np.clip(p, EPS, 1.0)
    return float(-np.sum(p * np.log(p)))


def summarize_workload(workload: list[RequestSpec], topology: Topology, cfg: Config) -> dict[str, Any]:
    if not workload:
        return {"n_requests": 0}
    funcs = np.array([w.func for w in workload], dtype=int)
    arrivals = np.array([w.arrival_s for w in workload], dtype=float)
    ingress = np.array([w.ingress for w in workload], dtype=int)
    keys = np.array([w.key for w in workload], dtype=float)

    func_counts = np.bincount(funcs, minlength=cfg.function_count)
    sorted_counts = np.sort(func_counts)[::-1]
    top10k = max(1, int(np.ceil(0.1 * cfg.function_count)))
    func_top10_share = float(np.sum(sorted_counts[:top10k]) / max(1, np.sum(sorted_counts)))

    iat = np.diff(arrivals)
    if iat.size == 0:
        iat = np.array([0.0], dtype=float)
    duration = max(EPS, float(arrivals[-1] - arrivals[0]))
    bin_w = max(0.1, duration / 50.0)
    edges = np.arange(arrivals[0], arrivals[-1] + bin_w, bin_w)
    hist, _ = np.histogram(arrivals, bins=edges)
    burst_cv = float(np.std(hist) / max(EPS, np.mean(hist))) if hist.size else float("nan")

    zone_ids = topology.zones[ingress]
    zone_counts = np.bincount(zone_ids, minlength=cfg.n_zones).tolist()

    # Temporal locality via run lengths of consecutive same-function requests.
    run_lengths: list[int] = []
    run = 1
    for i in range(1, funcs.size):
        if funcs[i] == funcs[i - 1]:
            run += 1
        else:
            run_lengths.append(run)
            run = 1
    run_lengths.append(run)
    rl = np.asarray(run_lengths, dtype=float)

    # Key locality stats.
    key_rounded = np.round(keys, 4)
    unique_keys_per_func: list[int] = []
    for f in range(cfg.function_count):
        mask = funcs == f
        if not np.any(mask):
            unique_keys_per_func.append(0)
        else:
            unique_keys_per_func.append(int(np.unique(key_rounded[mask]).size))
    key_counter = Counter(key_rounded.tolist())
    top_hot = max(1, int(np.ceil(0.05 * len(key_counter)))) if key_counter else 1
    hot_keys = [k for k, _ in key_counter.most_common(top_hot)]
    hot_key_frac = float(np.mean(np.isin(key_rounded, np.asarray(hot_keys)))) if key_counter else float("nan")

    return {
        "n_requests": int(len(workload)),
        "func_count_top10_share": func_top10_share,
        "func_entropy": _safe_entropy_from_counts(func_counts.astype(float)),
        "func_counts_top10": sorted_counts[:10].astype(int).tolist(),
        "interarrival_mean_s": float(np.mean(iat)),
        "interarrival_p95_s": float(np.percentile(iat, 95)),
        "arrival_bin_cv": burst_cv,
        "ingress_zone_counts": zone_counts,
        "key_unique_per_func_mean": float(np.mean(unique_keys_per_func)),
        "key_unique_per_func_p95": float(np.percentile(unique_keys_per_func, 95)),
        "hot_key_fraction": hot_key_frac,
        "run_length_mean": float(np.mean(rl)),
        "run_length_p95": float(np.percentile(rl, 95)),
    }


def summarize_execution(request_rows: list[dict[str, Any]], topology: Topology, cfg: Config) -> dict[str, Any]:
    if not request_rows:
        return {"n_requests": 0}
    lat = np.array([float(r.get("latency_ms", np.nan)) for r in request_rows], dtype=float)
    queue = np.array([float(r.get("queue_ms", np.nan)) for r in request_rows], dtype=float)
    rtt = np.array([float(r.get("rtt_ms", np.nan)) for r in request_rows], dtype=float)
    hops = np.array([float(r.get("hops", np.nan)) for r in request_rows], dtype=float)
    czh = np.array([float(r.get("cross_zone_hops", np.nan)) for r in request_rows], dtype=float)
    cold = np.array([float(bool(r.get("cold_start", False))) for r in request_rows], dtype=float)
    exec_nodes = np.array([int(r.get("exec_node", -1)) for r in request_rows], dtype=int)

    valid_exec = exec_nodes[(exec_nodes >= 0) & (exec_nodes < cfg.n_nodes)]
    exec_counts = np.bincount(valid_exec, minlength=cfg.n_nodes).astype(float)
    cache_hit_rate = 1.0 - float(np.mean(cold))
    per_node_hit = {}
    for n in range(cfg.n_nodes):
        idx = np.where(exec_nodes == n)[0]
        if idx.size == 0:
            continue
        per_node_hit[str(n)] = float(1.0 - np.mean(cold[idx]))

    return {
        "n_requests": int(len(request_rows)),
        "latency_mean_ms": float(np.nanmean(lat)),
        "latency_p95_ms": float(np.nanpercentile(lat, 95)),
        "queue_mean_ms": float(np.nanmean(queue)),
        "rtt_mean_ms": float(np.nanmean(rtt)),
        "hops_mean": float(np.nanmean(hops)),
        "cross_zone_hop_fraction": float(np.nansum(czh) / max(EPS, float(np.nansum(hops)))),
        "exec_node_gini": _gini(exec_counts),
        "exec_node_top10_share": float(np.sum(np.sort(exec_counts)[::-1][: max(1, cfg.n_nodes // 10)]) / max(EPS, np.sum(exec_counts))),
        "cache_hit_rate_overall": cache_hit_rate,
        "cold_start_fraction": float(np.mean(cold)),
        "cache_hit_rate_per_node": per_node_hit,
    }


def summarize_learning(policy_rows: list[dict[str, Any]], cost_component_samples: list[dict[str, float]] | None = None) -> dict[str, Any]:
    if not policy_rows:
        out = {"n_policy_updates": 0}
    else:
        ent = np.array([float(r.get("entropy_norm", np.nan)) for r in policy_rows], dtype=float)
        kl = np.array([float(r.get("kl", np.nan)) for r in policy_rows], dtype=float)
        gap = np.array(
            [float(r.get("best_fixed_action_gap", r.get("nash_regret_proxy", np.nan))) for r in policy_rows],
            dtype=float,
        )
        valid_gap = gap[np.isfinite(gap)]
        w = max(1, int(min(50, max(5, valid_gap.size // 5))))
        early = float(np.mean(valid_gap[:w])) if valid_gap.size else float("nan")
        late = float(np.mean(valid_gap[-w:])) if valid_gap.size else float("nan")
        out = {
            "n_policy_updates": int(len(policy_rows)),
            "entropy_norm_mean": float(np.nanmean(ent)),
            "entropy_norm_median": float(np.nanmedian(ent)),
            "kl_mean": float(np.nanmean(kl)),
            "best_fixed_action_gap_mean": float(np.nanmean(gap)),
            "best_fixed_action_gap_early_mean": early,
            "best_fixed_action_gap_late_mean": late,
            "best_fixed_action_gap_delta_early_to_late": float(early - late) if np.isfinite(early) and np.isfinite(late) else float("nan"),
        }

    if cost_component_samples:
        comp = {}
        keys = ["rtt_ms", "tail_ms", "cong_ms", "prog_ms", "locality_pen"]
        for k in keys:
            vals = np.array([float(x.get(k, np.nan)) for x in cost_component_samples], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            comp[k] = {
                "mean": float(np.mean(vals)),
                "p95": float(np.percentile(vals, 95)),
                "median": float(np.median(vals)),
            }
        out["routing_cost_component_stats"] = comp
        out["routing_cost_component_samples"] = int(len(cost_component_samples))
    return out
