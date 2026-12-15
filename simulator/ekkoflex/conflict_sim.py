"""Placement-conflict micro-simulation (TPDS revision, Reviewer 2 C2).

Models many shadow schedulers placing functions concurrently on capacity-limited workers.
A probe returns the worker's free slots at probe time and reserves nothing; the scheduler then
sends PLACE. With worker-side admission control, the worker admits only if a slot is still
free and otherwise rejects, and the scheduler retries on the next candidate (the target's
ring successors, i.e. its neighborhood). Without admission control, the worker always
accepts, which over-commits it when two schedulers acted on the same positive probe.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ConflictConfig:
    seed: int = 0
    n_nodes: int = 1000
    capacities: tuple[int, ...] = (4, 16, 64, 256)
    n_schedulers: int = 50
    funcs_min: int = 32
    funcs_max: int = 256
    outstanding_per_scheduler: int = 8  # concurrent in-flight placements per scheduler
    lifetime_s: float = 30.0
    target_util: float = 0.8
    sim_time_s: float = 300.0
    warmup_s: float = 60.0
    one_way_ms_mean: float = 2.5
    one_way_ms_sigma: float = 1.0
    key_spread: float = 2e-4  # keychain: functions of an app get nearby keys
    admission_control: bool = True
    max_candidates: int = 64


@dataclass
class Result:
    placements: int = 0
    place_msgs: int = 0
    rejects: int = 0
    overcommits: int = 0
    probes: int = 0
    sched_time_ms: list = field(default_factory=list)
    retries: list = field(default_factory=list)
    conflict_delay_ms: list = field(default_factory=list)
    failed: int = 0
    util_samples: list = field(default_factory=list)


def run_conflict_sim(cfg: ConflictConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_nodes
    ids = np.sort(rng.random(n))
    cap = rng.choice(np.asarray(cfg.capacities), size=n)
    used = np.zeros(n, dtype=int)
    total_cap = int(cap.sum())
    mean_f = 0.5 * (cfg.funcs_min + cfg.funcs_max)
    app_rate = cfg.target_util * total_cap / (mean_f * cfg.lifetime_s)

    def delay() -> float:
        return max(0.2, rng.normal(cfg.one_way_ms_mean, cfg.one_way_ms_sigma)) / 1000.0

    ev: list = []
    seq = 0

    def push(t: float, kind: str, data: dict) -> None:
        nonlocal seq
        heapq.heappush(ev, (t, seq, kind, data))
        seq += 1

    sched_queue: list[list[dict]] = [[] for _ in range(cfg.n_schedulers)]
    inflight = np.zeros(cfg.n_schedulers, dtype=int)
    res = Result()

    def target_of(key: float) -> int:
        i = int(np.searchsorted(ids, key)) % n
        j = (i - 1) % n
        di = min(abs(ids[i] - key), 1 - abs(ids[i] - key))
        dj = min(abs(ids[j] - key), 1 - abs(ids[j] - key))
        return i if di <= dj else j

    def start_next(s: int, t: float) -> None:
        while inflight[s] < cfg.outstanding_per_scheduler and sched_queue[s]:
            job = sched_queue[s].pop(0)
            inflight[s] += 1
            job["t0"] = t
            push(t + delay(), "probe_arrive", job)
            res.probes += 1

    t = 0.0
    next_app = rng.exponential(1.0 / app_rate)
    push(next_app, "app", {})
    push(cfg.warmup_s, "util", {})
    while ev:
        t, _, kind, d = heapq.heappop(ev)
        if t > cfg.sim_time_s:
            break
        if kind == "app":
            s = int(rng.integers(cfg.n_schedulers))
            nf = int(rng.integers(cfg.funcs_min, cfg.funcs_max + 1))
            base = float(rng.random())
            for f in range(nf):
                key = (base + f * cfg.key_spread / nf) % 1.0
                tgt = target_of(key)
                sched_queue[s].append({"s": s, "node": tgt, "start": tgt, "k": 0, "retries": 0, "conf_ms": 0.0})
            start_next(s, t)
            push(t + rng.exponential(1.0 / app_rate), "app", {})
        elif kind == "probe_arrive":
            node = d["node"]
            d["free"] = int(cap[node] - used[node])
            push(t + delay(), "probe_reply", d)
        elif kind == "probe_reply":
            if d["free"] <= 0:
                d["k"] += 1
                if d["k"] >= cfg.max_candidates:
                    res.failed += 1
                    inflight[d["s"]] -= 1
                    start_next(d["s"], t)
                    continue
                d["node"] = (d["start"] + d["k"]) % n
                push(t + delay(), "probe_arrive", d)
                res.probes += 1
            else:
                d["t_place"] = t
                push(t + delay(), "place_arrive", d)
        elif kind == "place_arrive":
            node = d["node"]
            res.place_msgs += 1 if t >= cfg.warmup_s else 0
            if used[node] < cap[node] or not cfg.admission_control:
                if used[node] >= cap[node]:
                    if t >= cfg.warmup_s:
                        res.overcommits += 1
                used[node] += 1
                push(t + rng.exponential(cfg.lifetime_s), "release", {"node": node})
                push(t + delay(), "place_ok", d)
            else:
                if t >= cfg.warmup_s:
                    res.rejects += 1
                d["retries"] += 1
                d["conf_ms"] += (t + delay() - d["t_place"]) * 1000.0
                d["k"] += 1
                d["node"] = (d["start"] + d["k"]) % n
                push(t + 2 * delay(), "probe_arrive", d)  # reject reply + next probe
                res.probes += 1
        elif kind == "place_ok":
            if d["t0"] >= cfg.warmup_s:
                res.placements += 1
                res.sched_time_ms.append((t - d["t0"]) * 1000.0)
                res.retries.append(d["retries"])
                res.conflict_delay_ms.append(d["conf_ms"])
            inflight[d["s"]] -= 1
            start_next(d["s"], t)
        elif kind == "release":
            used[d["node"]] -= 1
        elif kind == "util":
            res.util_samples.append(float(np.minimum(used, cap).sum() / total_cap))
            push(t + 1.0, "util", {})

    st = np.asarray(res.sched_time_ms) if res.sched_time_ms else np.array([np.nan])
    rt = np.asarray(res.retries) if res.retries else np.array([0])
    cd = np.asarray(res.conflict_delay_ms) if res.conflict_delay_ms else np.array([0.0])
    conflicted = rt > 0
    return {
        "admission_control": cfg.admission_control,
        "target_util": cfg.target_util,
        "n_schedulers": cfg.n_schedulers,
        "seed": cfg.seed,
        "util_mean": float(np.mean(res.util_samples)) if res.util_samples else float("nan"),
        "placements": res.placements,
        "place_msgs": res.place_msgs,
        "reject_rate": res.rejects / max(1, res.place_msgs),
        "overcommit_rate": res.overcommits / max(1, res.place_msgs),
        "conflicted_frac": float(conflicted.mean()),
        "retries_mean_conflicted": float(rt[conflicted].mean()) if conflicted.any() else 0.0,
        "retries_max": int(rt.max()),
        "sched_ms_mean": float(np.nanmean(st)),
        "sched_ms_p99": float(np.nanpercentile(st, 99)),
        "conflict_delay_ms_mean_conflicted": float(cd[conflicted].mean()) if conflicted.any() else 0.0,
        "added_ms_per_placement": float(cd.mean()),
        "failed": res.failed,
        "probes_per_placement": res.probes / max(1, res.placements),
    }
