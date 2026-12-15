from __future__ import annotations

import unittest

import numpy as np

from ekkoflex.config import Config
from ekkoflex.policies import robust_normalize
from ekkoflex.topology import build_topology
from ekkoflex.workload import generate_workload


class RootCauseFeatureTests(unittest.TestCase):
    def test_config_defaults_disable_hard_cache_filter(self) -> None:
        cfg = Config()
        self.assertFalse(cfg.placement_cache_filter_on)

    def test_robust_normalize_clips_to_unit_interval(self) -> None:
        arr = np.array([0.0, 1.0, 2.0, 1000.0], dtype=float)
        out, lo, hi = robust_normalize(arr)
        self.assertTrue(np.all(out >= 0.0))
        self.assertTrue(np.all(out <= 1.0))
        self.assertLess(lo, hi)
        self.assertGreaterEqual(out[-1], 0.99)

    def test_zipf_locality_workload_is_skewed_and_temporally_local(self) -> None:
        cfg = Config(
            reqs=4000,
            n_nodes=100,
            n_zones=2,
            function_count=40,
            workload_model="zipf",
            key_mode="func_bound",
            temporal_locality_on=True,
            locality_run_len=15,
            burstiness_on=False,
        )
        rng = np.random.default_rng(7)
        topo = build_topology(cfg, rng)
        reqs = generate_workload(cfg, topo, rng)
        funcs = np.array([r.func for r in reqs], dtype=int)
        uniq, cnt = np.unique(funcs, return_counts=True)
        top1_share = float(np.max(cnt) / np.sum(cnt))
        self.assertGreater(top1_share, 0.08)
        repeats = np.mean(funcs[1:] == funcs[:-1])
        self.assertGreater(repeats, 0.25)
        self.assertEqual(uniq.size, cfg.function_count)

    def test_synthetic_workload_keeps_uniform_keys(self) -> None:
        cfg = Config(reqs=3000, n_nodes=60, n_zones=2, workload_model="synthetic")
        rng = np.random.default_rng(9)
        topo = build_topology(cfg, rng)
        reqs = generate_workload(cfg, topo, rng)
        keys = np.array([r.key for r in reqs], dtype=float)
        self.assertTrue(np.all(keys >= 0.0))
        self.assertTrue(np.all(keys < 1.0))
        self.assertAlmostEqual(float(np.mean(keys)), 0.5, delta=0.06)


if __name__ == "__main__":
    unittest.main()
