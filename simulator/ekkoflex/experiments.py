from __future__ import annotations

import multiprocessing as mp
from pathlib import Path
from typing import Any

import pandas as pd

from .config import Config
from .sim import run_simulation


def run_one(cfg: Config, out_dir: str | Path) -> pd.DataFrame:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary_df, _ = run_simulation(cfg, out)
    summary_df.insert(0, "experiment", cfg.experiment_name)
    summary_df.to_csv(out / "summary.csv", index=False)
    return summary_df


def _worker_run(payload: dict[str, Any]) -> dict[str, Any]:
    cfg = Config.from_dict(payload["cfg"])
    out_dir = Path(payload["out_dir"])
    summary_df, _ = run_simulation(cfg, out_dir)
    row = summary_df.iloc[0].to_dict()
    row["experiment"] = cfg.experiment_name
    row["out_dir"] = str(out_dir)
    for k, v in payload.items():
        if k in {"cfg", "out_dir"}:
            continue
        row[k] = v
    return row


def _base_cfg(experiment_name: str, seed: int) -> Config:
    cfg = Config(experiment_name=experiment_name, seed=seed)
    return cfg


def specs_figB(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    algos = ["exp3", "greedy_progress", "least_congested", "static_score"]
    for rtt in [20, 50, 100, 200, 500]:
        for algo in algos:
            for seed in range(seeds):
                cfg = _base_cfg("figB", seed).override(
                    n_nodes=200,
                    n_zones=2,
                    inter_zone_rtt_ms=float(rtt),
                    arrival_rate_rps=20000.0,
                    reqs=20000,
                    episode_window=200,
                    timeout_ms=2000.0,
                    algorithm=algo,
                    routing_feedback_mode="hop",
                    placement_feedback_mode="end_to_end",
                    exp3_gamma=0.02,
                    exp3_decay_on=True,
                    forwarding_cost_has_service=True,
                    routing_game_on=True,
                    placement_game_on=True,
                )
                out_dir = Path("data/figB_multiseed") / algo / f"rtt_{rtt}" / f"figB_seed{seed}"
                specs.append(
                    {
                        "cfg": cfg.to_dict(),
                        "out_dir": str(out_dir),
                        "inter_zone_rtt_ms": rtt,
                        "algorithm": algo,
                    }
                )
    return specs


def specs_load_sweep(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for algo in ["exp3", "greedy_progress", "least_congested", "static_score"]:
        for rate in [50, 100, 150, 200, 300, 450, 600]:
            for seed in range(seeds):
                cfg = _base_cfg("load_sweep", seed).override(
                    algorithm=algo,
                    arrival_rate_rps=float(rate),
                    reqs=1800,
                    n_nodes=200,
                    inter_zone_rtt_ms=100.0,
                )
                out_dir = Path("data/load_sweep") / algo / f"rate_{rate}" / f"seed{seed}"
                specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "arrival_rate_rps": rate, "algorithm": algo})
    return specs


def specs_locality(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for bias in [0, 2, 5, 10, 20, 40, 80]:
        for seed in range(seeds):
            cfg = _base_cfg("locality", seed).override(
                algorithm="exp3",
                inter_zone_rtt_ms=120.0,
                locality_bias=float(bias),
                reqs=1800,
                n_nodes=200,
            )
            out_dir = Path("data/locality") / f"bias_{bias}" / f"seed{seed}"
            specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "locality_bias": bias})
    return specs


def specs_churn(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for algo in ["exp3", "greedy_progress", "least_congested"]:
        for mode in ["random", "zone"]:
            for seed in range(seeds):
                cfg = _base_cfg("churn", seed).override(
                    algorithm=algo,
                    reqs=2200,
                    arrival_rate_rps=220.0,
                    inter_zone_rtt_ms=100.0,
                    churn_on=True,
                    churn_at_s=3.0,
                    churn_duration_s=2.0,
                    churn_fail_fraction=0.3,
                    churn_mode=mode,
                    churn_zone=0,
                )
                out_dir = Path("data/churn") / algo / mode / f"seed{seed}"
                specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "algorithm": algo, "churn_mode": mode})
    return specs


def specs_overhead(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for n in [50, 100, 200, 500, 1000]:
        for seed in range(seeds):
            reqs = int(min(3000, max(600, n * 6)))
            cfg = _base_cfg("overhead", seed).override(
                n_nodes=n,
                reqs=reqs,
                m_intra=4,
                m_inter=2,
                algorithm="exp3",
                arrival_rate_rps=250.0,
                inter_zone_rtt_ms=80.0,
            )
            out_dir = Path("data/overhead") / f"N_{n}" / f"seed{seed}"
            specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "n_nodes": n})
    return specs


def specs_ablation(seeds: int) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    toggles = [
        ("both_on", True, True),
        ("routing_off", False, True),
        ("placement_off", True, False),
        ("both_off", False, False),
    ]
    for label, route_on, place_on in toggles:
        for seed in range(seeds):
            cfg = _base_cfg("ablation", seed).override(
                algorithm="exp3",
                routing_game_on=route_on,
                placement_game_on=place_on,
                reqs=1800,
            )
            out_dir = Path("data/ablation") / "games" / label / f"seed{seed}"
            specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "ablation": label})

    terms = [
        ("full", True, True, True),
        ("no_tail", False, True, True),
        ("no_congestion", True, False, True),
        ("no_progress", True, True, False),
    ]
    for label, tail_on, cong_on, prog_on in terms:
        for seed in range(seeds):
            cfg = _base_cfg("ablation", seed).override(
                algorithm="exp3",
                use_tail_term=tail_on,
                use_congestion_term=cong_on,
                use_progress_term=prog_on,
                reqs=1800,
            )
            out_dir = Path("data/ablation") / "cost_terms" / label / f"seed{seed}"
            specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "ablation": label})

    for lmb in [0.1, 0.25, 0.4]:
        for mu in [0.1, 0.25, 0.4]:
            if lmb + mu > 1.0:
                continue
            for seed in range(seeds):
                cfg = _base_cfg("ablation", seed).override(
                    algorithm="exp3",
                    cost_lambda=float(lmb),
                    cost_mu=float(mu),
                    reqs=1800,
                )
                label = f"lam_{lmb}_mu_{mu}"
                out_dir = Path("data/ablation") / "lambda_mu" / label / f"seed{seed}"
                specs.append({"cfg": cfg.to_dict(), "out_dir": str(out_dir), "ablation": label})

    return specs


def build_specs(name: str, seeds: int) -> list[dict[str, Any]]:
    key = name.lower()
    if key == "figb":
        return specs_figB(seeds)
    if key in {"load", "load_sweep"}:
        return specs_load_sweep(seeds)
    if key == "locality":
        return specs_locality(seeds)
    if key == "churn":
        return specs_churn(seeds)
    if key == "overhead":
        return specs_overhead(seeds)
    if key in {"ablation", "ablations"}:
        return specs_ablation(seeds)
    raise ValueError(f"unknown experiment: {name}")


def run_sweep(name: str, seeds: int = 5, jobs: int = 1) -> pd.DataFrame:
    specs = build_specs(name, seeds=seeds)

    rows: list[dict[str, Any]] = []
    if jobs <= 1:
        for s in specs:
            rows.append(_worker_run(s))
    else:
        with mp.Pool(processes=jobs) as pool:
            rows = pool.map(_worker_run, specs)

    df = pd.DataFrame(rows)
    key = name.lower()
    root_name = {
        "figb": "figB_multiseed",
        "load": "load_sweep",
        "load_sweep": "load_sweep",
        "ablations": "ablation",
    }.get(key, key)
    out_root = Path("data") / root_name
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "summary_all.csv", index=False)
    return df
