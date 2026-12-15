from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .topology import Topology


@dataclass
class RequestSpec:
    req_id: int
    arrival_s: float
    key: float
    func: int
    ingress: int
    svc_scale: float = 1.0


def generate_workload(cfg: Config, topology: Topology, rng: np.random.Generator) -> list[RequestSpec]:
    if cfg.workload_model == "synthetic":
        return _generate_workload_synthetic_iid(cfg, topology, rng)
    if cfg.workload_model == "zipf":
        return _generate_workload_zipf_locality(cfg, topology, rng)
    if cfg.workload_model == "trace_like":
        return _generate_workload_trace_like(cfg, topology, rng)
    if cfg.workload_model == "trace_csv":
        return _generate_workload_trace_csv(cfg, topology, rng)
    raise ValueError(f"unsupported workload_model: {cfg.workload_model}")


def _pick_ingress(cfg: Config, topology: Topology, rng: np.random.Generator, req_idx: int) -> tuple[int, int]:
    shift_idx = int(cfg.reqs * cfg.ingress_shift_frac)
    ingress_zone = cfg.ingress_zone
    if cfg.ingress_mode == "zone_shift" and req_idx >= shift_idx:
        ingress_zone = cfg.ingress_zone_2

    if cfg.ingress_mode in {"zone", "zone_shift"}:
        zone_nodes = np.where(topology.zones == ingress_zone)[0]
        if zone_nodes.size > 0:
            ingress = int(rng.choice(zone_nodes))
            return ingress, ingress_zone
    ingress = int(rng.integers(0, cfg.n_nodes))
    return ingress, int(topology.zones[ingress])


def _build_key_sampler(cfg: Config, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    func_keys = rng.random((cfg.function_count, cfg.keys_per_func))
    hot_key_count = max(4, cfg.keys_per_func)
    hot_keys = rng.random(hot_key_count)
    return func_keys, hot_keys


def _sample_key(
    cfg: Config,
    func_id: int,
    func_keys: np.ndarray,
    hot_keys: np.ndarray,
    rng: np.random.Generator,
) -> float:
    if cfg.key_mode == "uniform":
        return float(rng.random())
    if cfg.key_mode == "hot_keys":
        if rng.random() < cfg.hotset_traffic_frac:
            base = float(rng.choice(hot_keys))
        else:
            base = float(rng.random())
        return float((base + rng.normal(0.0, 1e-4)) % 1.0)

    idx = int(rng.integers(0, cfg.keys_per_func))
    base = float(func_keys[func_id, idx])
    return float((base + rng.normal(0.0, 1e-4)) % 1.0)


def _generate_workload_synthetic_iid(cfg: Config, topology: Topology, rng: np.random.Generator) -> list[RequestSpec]:
    arrivals = []
    t = 0.0
    lam = max(1e-9, cfg.arrival_rate_rps)
    for i in range(cfg.reqs):
        t += float(rng.exponential(1.0 / lam))
        func = int(rng.integers(0, cfg.function_count))
        key = float(rng.random())
        ingress, _ = _pick_ingress(cfg, topology, rng, i)
        arrivals.append(RequestSpec(req_id=i, arrival_s=t, key=key, func=func, ingress=ingress))
    return arrivals


def _zipf_weights(ids: np.ndarray, alpha: float) -> np.ndarray:
    if ids.size == 0:
        return np.array([], dtype=float)
    ranks = np.arange(1, ids.size + 1, dtype=float)
    w = 1.0 / np.power(ranks, alpha)
    return w / np.sum(w)


def _zone_function_weights(cfg: Config, n_zones: int) -> np.ndarray:
    n_f = cfg.function_count
    hot_n = max(1, min(n_f, int(round(cfg.func_hotset_frac * n_f))))
    hot_ids = np.arange(hot_n, dtype=int)
    cold_ids = np.arange(hot_n, n_f, dtype=int)

    hot_global = _zipf_weights(hot_ids, cfg.func_zipf_alpha)
    cold_global = np.ones(cold_ids.size, dtype=float)
    if cold_global.size > 0:
        cold_global /= cold_global.sum()

    weights = np.zeros((n_zones, n_f), dtype=float)
    for z in range(n_zones):
        if hot_ids.size > 0:
            zone_subset = hot_ids[z::max(1, n_zones)]
            if zone_subset.size == 0:
                zone_subset = hot_ids
            zone_w = np.zeros(hot_ids.size, dtype=float)
            subset_idx = np.searchsorted(hot_ids, zone_subset)
            zone_w[subset_idx] = hot_global[subset_idx]
            if np.sum(zone_w) <= 0:
                zone_w = hot_global.copy()
            zone_w /= np.sum(zone_w)
            weights[z, hot_ids] = cfg.hotset_traffic_frac * zone_w
        remain = max(0.0, 1.0 - cfg.hotset_traffic_frac)
        if cold_ids.size > 0:
            weights[z, cold_ids] = remain * cold_global
        else:
            weights[z, hot_ids] += remain * hot_global
        if np.sum(weights[z]) <= 0:
            weights[z] = np.ones(n_f, dtype=float) / n_f
        else:
            weights[z] /= np.sum(weights[z])
    return weights


def _generate_workload_zipf_locality(cfg: Config, topology: Topology, rng: np.random.Generator) -> list[RequestSpec]:
    arrivals: list[RequestSpec] = []
    t = 0.0
    on_state = True
    lam_base = max(1e-9, cfg.arrival_rate_rps)
    func_weights_by_zone = _zone_function_weights(cfg, cfg.n_zones)
    func_keys, hot_keys = _build_key_sampler(cfg, rng)

    current_func: int | None = None
    p_stay = float(max(0.0, min(0.9999, (cfg.locality_run_len - 1) / max(1, cfg.locality_run_len))))

    for i in range(cfg.reqs):
        if cfg.burstiness_on and rng.random() < cfg.burst_switch_prob:
            on_state = not on_state
        burst_mult = cfg.burst_on_rate_mult if on_state else cfg.burst_off_rate_mult
        lam = max(1e-9, lam_base * burst_mult)
        t += float(rng.exponential(1.0 / lam))

        ingress, zone = _pick_ingress(cfg, topology, rng, i)
        zone_weights = func_weights_by_zone[min(max(zone, 0), cfg.n_zones - 1)]

        if cfg.temporal_locality_on and current_func is not None and rng.random() < p_stay:
            func = current_func
        else:
            func = int(rng.choice(np.arange(cfg.function_count), p=zone_weights))
            current_func = func

        key = _sample_key(cfg, func, func_keys, hot_keys, rng)
        arrivals.append(RequestSpec(req_id=i, arrival_s=t, key=key, func=func, ingress=ingress))

    return arrivals


def _generate_workload_trace_csv(cfg: Config, topology: Topology, rng: np.random.Generator) -> list[RequestSpec]:
    path = Path(str(cfg.trace_csv_path)).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"trace_csv_path not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        return []

    ts_col = "timestamp" if "timestamp" in df.columns else ("t" if "t" in df.columns else None)
    func_col = "func_id" if "func_id" in df.columns else ("func" if "func" in df.columns else None)
    zone_col = "ingress_zone" if "ingress_zone" in df.columns else ("zone" if "zone" in df.columns else None)

    if func_col is None:
        raise ValueError("trace csv must contain func_id (or func) column")

    if ts_col is None:
        lam = max(1e-9, cfg.arrival_rate_rps)
        ts = np.cumsum(rng.exponential(1.0 / lam, size=len(df)))
        df = df.copy()
        df["__timestamp"] = ts
        ts_col = "__timestamp"

    df = df.sort_values(ts_col).reset_index(drop=True)
    if cfg.reqs > 0:
        df = df.iloc[: cfg.reqs].copy()

    first_ts = float(df.iloc[0][ts_col])
    func_keys, hot_keys = _build_key_sampler(cfg, rng)
    arrivals: list[RequestSpec] = []
    prev_t = 0.0
    for i, row in df.iterrows():
        arr_t = max(0.0, float(row[ts_col]) - first_ts)
        arr_t = max(arr_t, prev_t + 1e-9)
        prev_t = arr_t

        func = int(row[func_col]) % cfg.function_count
        key = _sample_key(cfg, func, func_keys, hot_keys, rng)

        if zone_col is not None and pd.notna(row[zone_col]):
            ingress_zone = int(row[zone_col]) % max(1, cfg.n_zones)
            zone_nodes = np.where(topology.zones == ingress_zone)[0]
            ingress = int(rng.choice(zone_nodes)) if zone_nodes.size > 0 else int(rng.integers(0, cfg.n_nodes))
        else:
            ingress, _ = _pick_ingress(cfg, topology, rng, int(i))

        svc = float(row["svc_scale"]) if "svc_scale" in df.columns and pd.notna(row["svc_scale"]) else 1.0
        arrivals.append(RequestSpec(req_id=int(i), arrival_s=float(arr_t), key=key, func=func, ingress=ingress, svc_scale=svc))
    return arrivals


def _pick_ingress_trace_like(cfg: Config, topology: Topology, rng: np.random.Generator, req_idx: int) -> int:
    shift_idx = int(cfg.reqs * cfg.ingress_shift_frac)
    primary_zone = cfg.ingress_zone
    if cfg.ingress_mode == "zone_shift" and req_idx >= shift_idx:
        primary_zone = cfg.ingress_zone_2
    if cfg.ingress_mode not in {"zone", "zone_shift"}:
        return int(rng.integers(0, cfg.n_nodes))

    primary_frac = 0.8
    zone = primary_zone
    if rng.random() > primary_frac:
        alt = [z for z in range(cfg.n_zones) if z != primary_zone]
        if alt:
            zone = int(rng.choice(np.asarray(alt, dtype=int)))
    zone_nodes = np.where(topology.zones == zone)[0]
    if zone_nodes.size == 0:
        return int(rng.integers(0, cfg.n_nodes))
    return int(rng.choice(zone_nodes))


def _generate_workload_trace_like(cfg: Config, topology: Topology, rng: np.random.Generator) -> list[RequestSpec]:
    arrivals: list[RequestSpec] = []
    lam_base = max(1e-9, cfg.arrival_rate_rps)
    t = 0.0
    func_ids = np.arange(cfg.function_count, dtype=int)
    zipf_w = _zipf_weights(func_ids, cfg.func_zipf_alpha)
    hot_n = max(1, int(round(cfg.function_count * cfg.func_hotset_frac)))
    hot_funcs = set(func_ids[:hot_n].tolist())
    func_keys, hot_keys = _build_key_sampler(cfg, rng)

    # Session-style repeated invocations for temporal locality.
    active_func = int(rng.choice(func_ids, p=zipf_w))
    session_left = max(1, int(rng.poisson(max(1.0, cfg.locality_run_len))))
    on_state = True

    for i in range(cfg.reqs):
        if cfg.burstiness_on and rng.random() < cfg.burst_switch_prob:
            on_state = not on_state
        mult = cfg.burst_on_rate_mult if on_state else cfg.burst_off_rate_mult
        if rng.random() < (0.5 * cfg.burst_switch_prob):
            mult *= max(1.5, cfg.burst_on_rate_mult)
        lam = max(1e-9, lam_base * mult)
        t += float(rng.exponential(1.0 / lam))

        if session_left <= 0:
            active_func = int(rng.choice(func_ids, p=zipf_w))
            session_left = max(1, int(rng.poisson(max(1.0, cfg.locality_run_len))))
        func = active_func
        session_left -= 1

        ingress = _pick_ingress_trace_like(cfg, topology, rng, i)
        if func in hot_funcs and cfg.key_mode != "uniform":
            base = float(rng.choice(hot_keys))
            key = float((base + rng.normal(0.0, 1e-4)) % 1.0)
        else:
            key = _sample_key(cfg, func, func_keys, hot_keys, rng)
        arrivals.append(RequestSpec(req_id=i, arrival_s=t, key=key, func=func, ingress=ingress))
    return arrivals
