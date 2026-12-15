#!/usr/bin/env python3
"""All simulator experiments for the TPDS major revision (EkkoFlex, TPDS-2026-05-0395).

Usage: PYTHONPATH=.:scripts python scripts/run_revision_campaign.py [group ...]
Results: data/revision/results.csv (one row per run), runs under data/revision/runs/.

EkkoFlex selection parameters (tau=20 ms, kappa=0.7) were chosen from a small pilot over
tau in {10, 20, 200} ms and kappa in {0.3, 0.5, 0.7}; the full sweep is group "sens_sel".
"""
from __future__ import annotations

import sys
from typing import Any

from rev_runner import SYSTEMS, run_jobs

OUT = "data/revision"
SEL = dict(exp3_score_temp=20.0, placement_exp3_score_temp=20.0, exp3_score_mix=0.7, placement_exp3_score_mix=0.7)
SYS = {k: dict(v) for k, v in SYSTEMS.items()}
SYS["EkkoFlex"].update(SEL)
MAIN4 = ["Ekko", "Greedy", "Po2-Hop", "EkkoFlex"]
SEEDS10 = list(range(10))
SEEDS5 = list(range(5))
NOLOG = dict(log_paths=False)


def J(group: str, label: str, seeds: list[int], overrides: dict[str, Any], **tags: Any) -> list[dict[str, Any]]:
    return [dict(group=group, label=label, seed=s, overrides=dict(overrides), tags=tags) for s in seeds]


def build() -> dict[str, list[dict[str, Any]]]:
    g: dict[str, list[dict[str, Any]]] = {}

    # E1 (R3-C1): Ekko vs EkkoFlex (+ Greedy, Po2-Hop) under skewed and balanced workloads.
    jobs = []
    for s in MAIN4:
        jobs += J("main", f"{s}|skewed", SEEDS10, SYS[s], system=s, workload="skewed")
        jobs += J("main", f"{s}|balanced", SEEDS10,
                  dict(SYS[s], workload_model="synthetic", key_mode="uniform", log_paths=False),
                  system=s, workload="balanced")
    g["main"] = jobs

    # E1b: load sweep (skewed).
    jobs = []
    for s in MAIN4:
        for rate in [10000.0, 15000.0, 25000.0, 30000.0]:
            jobs += J("load", f"{s}|{int(rate)}", SEEDS5, dict(SYS[s], arrival_rate_rps=rate, **NOLOG), system=s, rate=rate)
    g["load"] = jobs

    # E2 (R3-C1): ablation of cost terms (EkkoFlex selection, terms enabled incrementally).
    terms = {
        "progress only": dict(use_congestion_term=False, use_rtt_term=False, use_cold_term=False),
        "+queue": dict(use_congestion_term=True, use_rtt_term=False, use_cold_term=False),
        "+queue+cross": dict(use_congestion_term=True, use_rtt_term=True, use_cold_term=False),
        "all terms": dict(use_congestion_term=True, use_rtt_term=True, use_cold_term=True),
    }
    jobs = []
    for lab, ov in terms.items():
        jobs += J("ablation", lab, SEEDS10, dict(SYS["EkkoFlex"], **ov, **NOLOG), variant=lab)
    g["ablation"] = jobs

    # E3 (R3-C5): weight sensitivity, one at a time around the default (1.0).
    jobs = []
    for lam in ["lam_c", "lam_s", "lam_p"]:
        for v in [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]:
            jobs += J("sens", f"{lam}={v}", SEEDS5, dict(SYS["EkkoFlex"], **{lam: v}, **NOLOG), param=lam, value=v)
    g["sens"] = jobs

    # E3b: selection-parameter sensitivity (tau, kappa).
    jobs = []
    for tau in [5.0, 10.0, 20.0, 50.0, 200.0]:
        jobs += J("sens_sel", f"tau={tau}", SEEDS5,
                  dict(SYS["EkkoFlex"], exp3_score_temp=tau, placement_exp3_score_temp=tau, **NOLOG), param="tau", value=tau)
    for kap in [0.0, 0.3, 0.5, 0.7, 1.0]:
        jobs += J("sens_sel", f"kappa={kap}", SEEDS5,
                  dict(SYS["EkkoFlex"], exp3_score_mix=kap, placement_exp3_score_mix=kap, **NOLOG), param="kappa", value=kap)
    g["sens_sel"] = jobs

    # E4 (R2-C1, R3-C5): queue-state update period (staleness).
    jobs = []
    for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
        for st in [0.0, 10.0, 20.0, 50.0, 100.0, 200.0]:
            jobs += J("stale", f"{s}|{st}", SEEDS10, dict(SYS[s], metric_staleness_ms=st, **NOLOG), system=s, stale=st)
    g["stale"] = jobs

    # E5 (R3-C4, R3-C6): i.i.d. multiplicative monitoring noise, queue-aware routing on.
    jobs = []
    for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
        for a in [0.0, 0.1, 0.2, 0.3, 0.4]:
            jobs += J("noise", f"{s}|{a}", SEEDS10, dict(SYS[s], metric_noise_frac=a, **NOLOG), system=s, noise=a)
    g["noise"] = jobs

    # E5b: noise + 50 ms staleness (realistic delayed and noisy monitoring).
    jobs = []
    for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
        for a in [0.0, 0.1, 0.2, 0.3, 0.4]:
            jobs += J("noise_stale", f"{s}|{a}", SEEDS10, dict(SYS[s], metric_noise_frac=a, metric_staleness_ms=50.0, **NOLOG),
                      system=s, noise=a)
    g["noise_stale"] = jobs

    # E5c (R3-C6): larger scale, 4000 nodes / 16 zones, load scaled per node.
    jobs = []
    for s in ["Greedy", "EkkoFlex"]:
        for st in [0.0, 100.0]:
            for a in [0.0, 0.2, 0.4]:
                jobs += J("scale_noise", f"{s}|st{st}|{a}", SEEDS5,
                          dict(SYS[s], n_nodes=4000, n_zones=16, arrival_rate_rps=80000.0, reqs=60000,
                               metric_noise_frac=a, metric_staleness_ms=st, **NOLOG),
                          system=s, noise=a, stale=st)
    g["scale_noise"] = jobs

    # E6 (R1-C2): client mobility, ingress traffic migrates from zone 0 to zone 1 halfway.
    jobs = []
    for s in MAIN4:
        jobs += J("mobility", s, SEEDS10,
                  dict(SYS[s], workload_model="trace_like", ingress_mode="zone_shift", ingress_zone=0, ingress_zone_2=1,
                       ingress_shift_frac=0.5, arrival_rate_rps=6000.0, **NOLOG),
                  system=s)
    g["mobility"] = jobs

    # E7 (R3-C3): path convergence with and without the boundary rule.
    jobs = []
    jobs += J("converge", "EkkoFlex|boundary", SEEDS5, dict(SYS["EkkoFlex"], log_paths=True), system="EkkoFlex", boundary=True)
    jobs += J("converge", "EkkoFlex|no-boundary", SEEDS5, dict(SYS["EkkoFlex"], boundary_rule=False, log_paths=True),
              system="EkkoFlex", boundary=False)
    jobs += J("converge", "Ekko|boundary", SEEDS5, dict(SYS["Ekko"], log_paths=True), system="Ekko", boundary=True)
    g["converge"] = jobs

    # E8 (R3-C2, R3-C3): overlay size sweep for hop bound and latency bound.
    jobs = []
    for n, z in [(250, 4), (1000, 8), (4000, 16)]:
        for s in ["Ekko", "EkkoFlex"]:
            jobs += J("size", f"{s}|N{n}", SEEDS5,
                      dict(SYS[s], n_nodes=n, n_zones=z, arrival_rate_rps=20.0 * n, reqs=max(30000, 15 * n), **NOLOG),
                      system=s, N=n, zones=z)
    g["size"] = jobs
    return g


def build_extra() -> dict[str, list[dict[str, Any]]]:
    """Follow-up: does pure softmax selection (kappa=1) keep the staleness robustness?"""
    jobs = []
    variants = {
        "EF kappa=0 (EXP3 only)": dict(exp3_score_mix=0.0, placement_exp3_score_mix=0.0),
        "EF kappa=1 tau=20": dict(exp3_score_mix=1.0, placement_exp3_score_mix=1.0),
        "EF kappa=1 tau=5": dict(exp3_score_mix=1.0, placement_exp3_score_mix=1.0, exp3_score_temp=5.0, placement_exp3_score_temp=5.0),
    }
    for lab, ov in variants.items():
        for st in [0.0, 50.0, 100.0, 200.0]:
            jobs += J("stale_sel", f"{lab}|{st}", SEEDS5, dict(SYS["EkkoFlex"], **ov, metric_staleness_ms=st, **NOLOG),
                      system=lab, stale=st)
    return {"stale_sel": jobs}


def build_azure() -> dict[str, list[dict[str, Any]]]:
    """Azure Functions 2019 trace replay (see scripts/build_azure_trace.py). Main load 10k req/s."""
    def AZ(rate: int = 10000) -> dict[str, Any]:
        return dict(workload_model="trace_csv", trace_csv_path=f"data/azure2019/trace_{rate}.csv", reqs=0,
                    function_count=512, log_paths=False)
    g: dict[str, list[dict[str, Any]]] = {}
    g["az_main"] = [j for s in MAIN4 for j in J("az_main", s, SEEDS10, dict(SYS[s], **AZ()), system=s, rate=10000)]
    g["az_load"] = [j for s in MAIN4 for r in [5000, 15000, 20000]
                    for j in J("az_load", f"{s}|{r}", SEEDS5, dict(SYS[s], **AZ(r)), system=s, rate=r)]
    terms = {
        "progress only": dict(use_congestion_term=False, use_rtt_term=False, use_cold_term=False),
        "+queue": dict(use_congestion_term=True, use_rtt_term=False, use_cold_term=False),
        "+queue+cross": dict(use_congestion_term=True, use_rtt_term=True, use_cold_term=False),
        "all terms": dict(use_congestion_term=True, use_rtt_term=True, use_cold_term=True),
    }
    g["az_ablation"] = [j for lab, ov in terms.items()
                        for j in J("az_ablation", lab, SEEDS5, dict(SYS["EkkoFlex"], **ov, **AZ()), variant=lab)]
    g["az_stale"] = [j for s in ["Greedy", "Po2-Hop", "EkkoFlex"] for st in [0.0, 50.0, 100.0, 200.0]
                     for j in J("az_stale", f"{s}|{st}", SEEDS5, dict(SYS[s], metric_staleness_ms=st, **AZ()), system=s, stale=st)]
    g["az_noise"] = [j for s in ["Greedy", "Po2-Hop", "EkkoFlex"] for a in [0.0, 0.2, 0.4]
                     for j in J("az_noise", f"{s}|{a}", SEEDS5, dict(SYS[s], metric_noise_frac=a, **AZ()), system=s, noise=a)]
    return g


if __name__ == "__main__":
    groups = {**build(), **build_extra(), **build_azure()}
    sel = sys.argv[1:] or list(groups)
    for name in sel:
        jobs = groups[name]
        print(f"== {name}: {len(jobs)} runs", flush=True)
        run_jobs(jobs, OUT)


