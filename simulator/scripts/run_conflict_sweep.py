#!/usr/bin/env python3
"""R2-C2: placement conflicts among concurrent shadow schedulers (worker-side admission)."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from ekkoflex.conflict_sim import ConflictConfig, run_conflict_sim


def one(args):
    u, s, ac, seed = args
    return run_conflict_sim(ConflictConfig(target_util=u, n_schedulers=s, admission_control=ac, seed=seed,
                                           sim_time_s=150.0, warmup_s=40.0))


if __name__ == "__main__":
    jobs = [(u, s, ac, seed) for u in [0.5, 0.6, 0.7, 0.8, 0.9] for s in [10, 50, 200]
            for ac in [True, False] for seed in range(3)]
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, jobs))
    out = Path("data/revision"); out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "conflict_results.csv", index=False)
    print("done", len(rows))
