from __future__ import annotations

import heapq
import json
import time
import warnings
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .diagnostics import summarize_execution, summarize_learning, summarize_workload
from .metrics import OverheadStats, policy_timeseries, summarize_requests
from .policies import BasePolicy, DeterministicPolicy, Exp3Policy
from .prefix_overlay import PrefixOverlay, build_prefix_overlay, key_to_int
from .topology import Topology, build_topology, candidate_execution_nodes, sample_rtt_ms
from .workload import RequestSpec, generate_workload


@dataclass
class NodeRuntime:
    cache: OrderedDict[int, None]
    latency_samples_ms: deque[float]
    next_free_time_s: float = 0.0
    wait_sum_ms: float = 0.0
    wait_n: int = 0


@dataclass
class ReqState:
    req: RequestSpec
    start_t: float
    ingress: int
    current: int
    hops: int = 0
    cross_zone_hops: int = 0
    total_rtt_ms: float = 0.0
    success: bool = True
    route_hops: int = 0
    fwd_queue_ms: float = 0.0
    anchor: int = -1
    key_int: int = 0
    boundary_target: int | None = None
    pending_end_feedback: list[tuple[BasePolicy, int, float, str, int, float | None]] | None = None


class JsonlWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fp = self.path.open("w", encoding="utf-8")
        self.logged_bytes = 0

    def write(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, separators=(",", ":"))
        self.fp.write(line + "\n")
        self.logged_bytes += len(line) + 1

    def close(self) -> None:
        self.fp.flush()
        self.fp.close()


class Simulator:
    def __init__(self, cfg: Config, output_dir: str | Path) -> None:
        cfg.validate()
        self.cfg = cfg
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.rng = np.random.default_rng(cfg.seed)
        self.topology: Topology = build_topology(cfg, self.rng)
        self.workload = generate_workload(cfg, self.topology, self.rng)
        self.overlay: PrefixOverlay | None = None
        if cfg.routing_mode == "prefix":
            self.overlay = build_prefix_overlay(cfg, self.topology, self.rng)
            self.leaf_sets = [set(x) for x in self.overlay.leaf_set]
        self._boundary_cache: dict[tuple[int, int], int] = {}
        self.path_exits: list[tuple[int, int, int, int, int]] = []  # (req_id, zone, key_int, exit_node, deliver)
        self.fallback_hops = 0
        self.hop_lat_intra_max = 0.0
        self.hop_lat_inter_max = 0.0

        self.nodes = [
            NodeRuntime(cache=OrderedDict(), latency_samples_ms=deque(maxlen=cfg.queue_tail_window)) for _ in range(cfg.n_nodes)
        ]
        self.routing_cost_samples_ms: deque[float] = deque(maxlen=cfg.cost_scale_window)
        self.placement_cost_samples_ms: deque[float] = deque(maxlen=cfg.cost_scale_window)
        self.cost_component_hist: dict[str, deque[float]] = {
            "rtt_ms": deque(maxlen=cfg.cost_scale_window),
            "tail_ms": deque(maxlen=cfg.cost_scale_window),
            "cong_ms": deque(maxlen=cfg.cost_scale_window),
            "prog_ms": deque(maxlen=cfg.cost_scale_window),
            "locality_pen": deque(maxlen=cfg.cost_scale_window),
        }
        self.cost_component_samples: list[dict[str, float]] = []
        self.placement_cached_chosen = 0
        self.placement_noncached_chosen = 0
        self.metric_staleness_s = float(cfg.metric_staleness_ms) / 1000.0
        self.cached_tail_p95_ms = np.full(cfg.n_nodes, np.nan, dtype=float)
        self.cached_cong_ms = np.full(cfg.n_nodes, np.nan, dtype=float)
        self.cached_last_update_s = np.full(cfg.n_nodes, -np.inf, dtype=float)

        # Policy selection with backward compatibility:
        # explicit routing_policy / placement_policy override legacy algorithm-based behavior.
        if cfg.routing_policy is not None:
            self.routing_policy_name = cfg.routing_policy
        elif cfg.routing_game_on and cfg.algorithm == "exp3":
            self.routing_policy_name = "exp3"
        elif not cfg.routing_game_on:
            self.routing_policy_name = "greedy_progress"
        else:
            self.routing_policy_name = cfg.algorithm

        if cfg.placement_policy is not None:
            self.placement_policy_name = cfg.placement_policy
        elif cfg.placement_game_on and cfg.algorithm == "exp3":
            self.placement_policy_name = "exp3"
        else:
            self.placement_policy_name = "static_score"

        self.routing_policies: list[BasePolicy] = []
        for u in range(cfg.n_nodes):
            n_actions = len(self.overlay.known[u]) if self.overlay is not None else len(self.topology.neighbors[u])
            n_actions = max(1, n_actions)
            if self.routing_policy_name == "exp3":
                self.routing_policies.append(
                    Exp3Policy(
                        n_actions=n_actions,
                        gamma=cfg.exp3_gamma,
                        window=cfg.episode_window,
                        eta=cfg.exp3_eta,
                        decay_on=cfg.exp3_decay_on,
                        gamma_decay=cfg.exp3_gamma_decay,
                        gamma_min=cfg.exp3_gamma_min,
                        score_mix=cfg.exp3_score_mix,
                        score_temp=cfg.exp3_score_temp,
                        cost_clip_ms=cfg.cost_clip_ms,
                    )
                )
            else:
                mode = self.routing_policy_name
                if mode not in {"greedy_progress", "least_congested", "static_score", "po2"}:
                    mode = "greedy_progress"
                self.routing_policies.append(DeterministicPolicy(n_actions=n_actions, mode=mode, window=cfg.episode_window))

        self.placement_policies: list[BasePolicy] = []
        self.placement_policy_map: dict[int, BasePolicy] = {}
        self.placement_cands_map: dict[int, list[int]] = {}
        self.placement_active = bool(cfg.placement_game_on and self.placement_policy_name != "anchor")
        placement_gamma = cfg.placement_exp3_gamma if cfg.placement_exp3_gamma is not None else cfg.exp3_gamma
        self._placement_gamma = placement_gamma
        n_legacy_place = cfg.n_nodes if (cfg.placement_candidates_mode == "legacy" and self.placement_active) else 0
        for _ in range(n_legacy_place):
            if self.placement_policy_name == "exp3":
                self.placement_policies.append(
                    Exp3Policy(
                        n_actions=cfg.n_nodes,
                        gamma=placement_gamma,
                        window=cfg.episode_window,
                        eta=cfg.exp3_eta,
                        decay_on=cfg.placement_exp3_decay_on,
                        gamma_decay=cfg.placement_exp3_gamma_decay,
                        gamma_min=cfg.placement_exp3_gamma_min,
                        score_mix=cfg.placement_exp3_score_mix,
                        score_temp=cfg.placement_exp3_score_temp,
                        cost_clip_ms=cfg.cost_clip_ms,
                    )
                )
            else:
                mode = "po2" if self.placement_policy_name == "po2" else "static_score"
                self.placement_policies.append(
                    DeterministicPolicy(n_actions=cfg.n_nodes, mode=mode, window=cfg.episode_window)
                )

        self.log_writer = JsonlWriter(self.output_dir / "logs.jsonl")
        self.request_rows: list[dict[str, Any]] = []
        self.policy_rows: list[dict[str, Any]] = []
        self.overhead = OverheadStats()
        self.recent_latencies = deque(maxlen=400)

        self.cfg.save_json(self.output_dir / "config.json")

        self.failed_nodes: set[int] = set()
        self._warned_hard_cache_filter = False
        self._warned_cache_bonus_cap = False
        if cfg.churn_on:
            self.failed_nodes = set(self._choose_failed_nodes())

    def _choose_failed_nodes(self) -> list[int]:
        if self.cfg.churn_mode == "zone":
            zone_nodes = np.where(self.topology.zones == self.cfg.churn_zone)[0]
            if zone_nodes.size == 0:
                return []
            k = max(1, int(round(self.cfg.churn_fail_fraction * zone_nodes.size)))
            return self.rng.choice(zone_nodes, size=min(k, zone_nodes.size), replace=False).astype(int).tolist()

        all_nodes = np.arange(self.cfg.n_nodes)
        k = max(1, int(round(self.cfg.churn_fail_fraction * all_nodes.size)))
        return self.rng.choice(all_nodes, size=min(k, all_nodes.size), replace=False).astype(int).tolist()

    def _node_alive(self, node: int, t: float) -> bool:
        if not self.cfg.churn_on:
            return True
        in_window = self.cfg.churn_at_s <= t < (self.cfg.churn_at_s + self.cfg.churn_duration_s)
        return not (in_window and node in self.failed_nodes)

    def _alive_mask(self, t: float) -> np.ndarray:
        if not self.cfg.churn_on:
            return np.ones(self.cfg.n_nodes, dtype=bool)
        in_window = self.cfg.churn_at_s <= t < (self.cfg.churn_at_s + self.cfg.churn_duration_s)
        if not in_window:
            return np.ones(self.cfg.n_nodes, dtype=bool)
        mask = np.ones(self.cfg.n_nodes, dtype=bool)
        if self.failed_nodes:
            idx = np.array(sorted(self.failed_nodes), dtype=int)
            mask[idx] = False
        return mask

    def _node_tail_p95(self, node: int) -> float:
        samples = self.nodes[node].latency_samples_ms
        if not samples:
            return self.cfg.service_mean_ms
        return float(np.percentile(np.asarray(samples, dtype=float), 95))

    def _node_congestion(self, node: int, t: float) -> float:
        # Queue-length proxy as predicted waiting time at time t.
        return float(max(0.0, (self.nodes[node].next_free_time_s - t) * 1000.0))

    def _metric_noise(self, value: float) -> float:
        if self.cfg.metric_noise_frac <= 0.0:
            return float(max(0.0, value))
        factor = 1.0 + float(self.rng.normal(0.0, self.cfg.metric_noise_frac))
        factor = max(0.0, factor)
        return float(max(0.0, value * factor))

    def _refresh_cached_metrics_if_needed(self, node: int, t: float) -> None:
        if self.metric_staleness_s <= 0.0:
            return
        stale = (t - self.cached_last_update_s[node]) >= self.metric_staleness_s
        unset = (not np.isfinite(self.cached_tail_p95_ms[node])) or (not np.isfinite(self.cached_cong_ms[node]))
        if stale or unset:
            self.cached_tail_p95_ms[node] = float(max(0.0, self._node_tail_p95(node)))
            self.cached_cong_ms[node] = float(max(0.0, self._node_congestion(node, t=t)))
            self.cached_last_update_s[node] = float(t)

    def _observed_tail_p95(self, node: int, t: float) -> float:
        if self.metric_staleness_s <= 0.0:
            return self._metric_noise(self._node_tail_p95(node))
        self._refresh_cached_metrics_if_needed(node=node, t=t)
        return self._metric_noise(float(max(0.0, self.cached_tail_p95_ms[node])))

    def _observed_congestion(self, node: int, t: float) -> float:
        if self.metric_staleness_s <= 0.0:
            return self._metric_noise(self._node_congestion(node, t=t))
        self._refresh_cached_metrics_if_needed(node=node, t=t)
        return self._metric_noise(float(max(0.0, self.cached_cong_ms[node])))

    def _progress(self, u: int, v: int, key: float) -> float:
        du = self.topology.ring_distance(float(self.topology.node_ids[u]), key)
        dv = self.topology.ring_distance(float(self.topology.node_ids[v]), key)
        return float(max(0.0, du - dv))

    def _term_scale(self, name: str, fallback: float) -> float:
        hist = self.cost_component_hist.get(name)
        if hist is None or len(hist) < 20:
            return max(1.0, float(fallback))
        vals = np.asarray(hist, dtype=float)
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            return max(1.0, float(fallback))
        return max(1.0, float(np.median(vals)))

    def _shared_loss_scale(self, kind: str) -> tuple[float, float] | None:
        if not self.cfg.exp3_use_shared_scale:
            return None
        src = self.routing_cost_samples_ms if kind == "routing" else self.placement_cost_samples_ms
        if len(src) < 30:
            return None
        arr = np.asarray(src, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 30:
            return None
        lo = float(np.percentile(arr, 5))
        hi = float(np.percentile(arr, 95))
        if hi <= lo:
            return None
        return lo, hi

    def _cost_components(self, rtt_ms: float, tail: float, cong: float, progress: float, cross_zone: bool) -> dict[str, float]:
        return {
            "rtt_ms": float(max(0.0, rtt_ms)),
            "tail_ms": float(max(0.0, tail)),
            "cong_ms": float(max(0.0, cong)),
            "prog_ms": float(max(0.0, progress * self.cfg.progress_scale_ms)),
            "locality_pen": float(self.cfg.locality_bias if cross_zone else 0.0),
        }

    def _routing_cost(self, comp: dict[str, float]) -> float:
        w_rtt = self.cfg.cost_rtt_w
        lmb = self.cfg.cost_lambda if self.cfg.use_congestion_term else 0.0
        mu = self.cfg.cost_mu if self.cfg.use_progress_term else 0.0
        tail_w = max(0.0, 1.0 - lmb - mu) if self.cfg.use_tail_term else 0.0
        rtt = float(comp["rtt_ms"])
        tail = float(comp["tail_ms"])
        cong = float(comp["cong_ms"])
        prog_ms = float(comp["prog_ms"])
        locality_pen = float(comp["locality_pen"])

        if self.cfg.cost_normalize_terms:
            rtt = rtt / self._term_scale("rtt_ms", self.cfg.inter_zone_rtt_ms)
            tail = tail / self._term_scale("tail_ms", self.cfg.service_mean_ms)
            cong = cong / self._term_scale("cong_ms", self.cfg.service_mean_ms)
            prog_ms = prog_ms / self._term_scale("prog_ms", self.cfg.progress_scale_ms)
            locality_pen = locality_pen / self._term_scale("locality_pen", max(1.0, self.cfg.locality_bias))

        c = w_rtt * rtt + tail_w * tail + lmb * cong - mu * prog_ms + locality_pen
        return float(c)

    def _sample_service_ms(self) -> float:
        if self.cfg.service_dist == "exponential":
            return float(max(0.1, self.rng.exponential(self.cfg.service_mean_ms)))
        sigma = max(1e-6, self.cfg.service_sigma)
        mu = np.log(max(1e-3, self.cfg.service_mean_ms)) - 0.5 * sigma * sigma
        return float(max(0.1, self.rng.lognormal(mean=mu, sigma=sigma)))

    def _update_cache_and_cold(self, node: int, func_id: int) -> bool:
        cache = self.nodes[node].cache
        cold = func_id not in cache
        if func_id in cache:
            cache.move_to_end(func_id)
        else:
            cache[func_id] = None
            if len(cache) > self.cfg.cache_size:
                cache.popitem(last=False)
        return cold

    def _log_event(self, event: dict[str, Any]) -> None:
        self.log_writer.write(event)
        self.overhead.logged_bytes = self.log_writer.logged_bytes

    def _maybe_emit_policy_update(self, t: float, policy: BasePolicy, node: int, algo: str) -> None:
        kind = "placement" if algo.startswith("place_") else "routing"
        policy.set_loss_scale(self._shared_loss_scale(kind))
        upd = policy.maybe_update()
        if upd is None:
            return
        max_entropy = float(np.log(max(1, upd.probs.size)))
        entropy_norm = float(upd.entropy / max_entropy) if max_entropy > 0 else 0.0
        probs = upd.probs.tolist() if self.cfg.log_action_probs and upd.probs.size <= 64 else None
        event = {
            "t": float(t),
            "type": "policy_update",
            "node": int(node),
            "episode": int(upd.episode),
            "algo": algo,
            "entropy": float(upd.entropy),
            "entropy_norm": entropy_norm,
            "action_count": int(upd.probs.size),
            "kl": float(upd.kl),
            "best_fixed_action_gap": float(upd.best_fixed_action_gap),
            "nash_regret_proxy": float(upd.best_fixed_action_gap),
            "latest_req_p95_ms": float(np.percentile(np.asarray(self.recent_latencies), 95)) if self.recent_latencies else np.nan,
        }
        if probs is not None:
            event["action_probs"] = probs
        self.policy_rows.append(event)
        self._log_event(event)
        self.overhead.policy_updates += 1

    def _route_step(self, req: RequestSpec, current: int, t: float) -> tuple[int, float, float, int, int]:
        neighbors = self.topology.neighbors[current]
        available = np.array([i for i, v in enumerate(neighbors) if self._node_alive(v, t)], dtype=int)
        if available.size == 0:
            return current, 0.0, 0.0, -1, -1

        neighbor_nodes = [neighbors[i] for i in available.tolist()]
        rtts = np.array([sample_rtt_ms(self.topology, current, v, self.cfg, self.rng) for v in neighbor_nodes], dtype=float)
        tails = np.array([self._observed_tail_p95(v, t=t) for v in neighbor_nodes], dtype=float)
        congs = np.array([self._observed_congestion(v, t=t) for v in neighbor_nodes], dtype=float)
        progs = np.array([self._progress(current, v, req.key) for v in neighbor_nodes], dtype=float)
        cross = np.array([self.topology.zones[current] != self.topology.zones[v] for v in neighbor_nodes], dtype=bool)

        # Safety guard: prefer near-best-progress actions to avoid no-progress loops.
        max_prog = float(np.max(progs)) if progs.size > 0 else 0.0
        if max_prog > 0.0:
            progress_mask = progs >= (0.8 * max_prog)
            available = available[progress_mask]
            rtts = rtts[progress_mask]
            tails = tails[progress_mask]
            congs = congs[progress_mask]
            progs = progs[progress_mask]
            cross = cross[progress_mask]

        comps = [self._cost_components(rtts[i], tails[i], congs[i], progs[i], bool(cross[i])) for i in range(available.size)]
        scores = np.array([self._routing_cost(comp) for comp in comps], dtype=float)

        policy = self.routing_policies[current]
        action_idx, action_prob, _ = policy.select(
            available_indices=available,
            score_hint=scores,
            progress_hint=progs,
            congestion_hint=congs,
            rng=self.rng,
        )
        chosen_local = int(np.where(available == action_idx)[0][0])
        nxt = int(neighbors[action_idx])
        chosen_cost = float(scores[chosen_local])
        chosen_comp = comps[chosen_local]
        for k, v in chosen_comp.items():
            self.cost_component_hist[k].append(float(v))
        if self.rng.random() < self.cfg.diagnostics_sample_rate:
            self.cost_component_samples.append({k: float(v) for k, v in chosen_comp.items()})
        cross_zone_hop = int(self.topology.zones[current] != self.topology.zones[nxt])
        return nxt, action_prob, chosen_cost, action_idx, cross_zone_hop

    def _placement_pick(self, req: RequestSpec, anchor: int, current: int, t: float) -> tuple[int, float, float, int]:
        if not self.cfg.placement_game_on:
            return anchor, 1.0, 0.0, anchor

        candidates = candidate_execution_nodes(
            topology=self.topology,
            responsible=anchor,
            ingress=current,
            cfg=self.cfg,
            rng=self.rng,
            alive_mask=self._alive_mask(t),
        )
        if self.cfg.placement_cache_filter_on:
            if not self._warned_hard_cache_filter:
                warnings.warn(
                    "placement_cache_filter_on=True enables hard cache filtering and may cause hotspots; "
                    "prefer soft scoring with cache_affinity_bonus_ms.",
                    stacklevel=2,
                )
                self._warned_hard_cache_filter = True
            cached_candidates = [v for v in candidates if req.func in self.nodes[v].cache]
            if cached_candidates:
                candidates = cached_candidates
        available = np.array(candidates, dtype=int)

        tails = np.array([self._observed_tail_p95(v, t=t) for v in candidates], dtype=float)
        congs = np.array([self._observed_congestion(v, t=t) for v in candidates], dtype=float)
        rtts = np.array([sample_rtt_ms(self.topology, current, v, self.cfg, self.rng) for v in candidates], dtype=float)
        local_pen = np.array(
            [self.cfg.locality_bias if self.topology.zones[v] != self.topology.zones[current] else 0.0 for v in candidates],
            dtype=float,
        )
        cold_pen = np.array(
            [self.cfg.cold_start_ms if req.func not in self.nodes[v].cache else 0.0 for v in candidates],
            dtype=float,
        )
        cache_affinity_bonus = self.cfg.cache_affinity_bonus_ms
        if cache_affinity_bonus > self.cfg.cold_start_ms and not self._warned_cache_bonus_cap:
            warnings.warn(
                "cache_affinity_bonus_ms is larger than cold_start_ms; capping to cold_start_ms for stability.",
                stacklevel=2,
            )
            self._warned_cache_bonus_cap = True
        cache_affinity_bonus = min(cache_affinity_bonus, self.cfg.cold_start_ms)
        cache_bonus = np.array(
            [cache_affinity_bonus if req.func in self.nodes[v].cache else 0.0 for v in candidates],
            dtype=float,
        )
        lmb = self.cfg.cost_lambda
        mu = self.cfg.cost_mu
        tw = max(0.0, 1.0 - lmb - mu)
        scores = self.cfg.cost_rtt_w * rtts + tw * tails + lmb * congs + local_pen + cold_pen - cache_bonus

        policy = self.placement_policies[anchor]
        action_idx, action_prob, _ = policy.select(
            available_indices=available,
            score_hint=scores,
            progress_hint=np.zeros_like(scores),
            congestion_hint=congs,
            rng=self.rng,
        )

        chosen_local = int(np.where(available == action_idx)[0][0])
        exec_node = int(action_idx)
        chosen_cost = float(scores[chosen_local])
        if req.func in self.nodes[exec_node].cache:
            self.placement_cached_chosen += 1
        else:
            self.placement_noncached_chosen += 1
        return exec_node, float(action_prob), chosen_cost, int(action_idx)

    # ------------------------------------------------------------------
    # Revision extensions: neighborhood placement, prefix routing, paper cost form
    # ------------------------------------------------------------------
    def _neighborhood_of(self, node: int) -> list[int]:
        if self.overlay is not None:
            return self.overlay.neighborhood[node]
        return self.topology.neighbors[node]

    def _place_policy(self, anchor: int) -> BasePolicy:
        if self.cfg.placement_candidates_mode == "legacy":
            return self.placement_policies[anchor]
        pol = self.placement_policy_map.get(anchor)
        if pol is None:
            n_actions = len(self._placement_cands(anchor))
            if self.placement_policy_name == "exp3":
                pol = Exp3Policy(
                    n_actions=n_actions,
                    gamma=self._placement_gamma,
                    window=self.cfg.episode_window,
                    eta=self.cfg.exp3_eta,
                    decay_on=self.cfg.placement_exp3_decay_on,
                    gamma_decay=self.cfg.placement_exp3_gamma_decay,
                    gamma_min=self.cfg.placement_exp3_gamma_min,
                    score_mix=self.cfg.placement_exp3_score_mix,
                    score_temp=self.cfg.placement_exp3_score_temp,
                    cost_clip_ms=self.cfg.cost_clip_ms,
                )
            else:
                mode = "po2" if self.placement_policy_name == "po2" else "static_score"
                pol = DeterministicPolicy(n_actions=n_actions, mode=mode, window=self.cfg.episode_window)
            self.placement_policy_map[anchor] = pol
        return pol

    def _placement_cands(self, anchor: int) -> list[int]:
        c = self.placement_cands_map.get(anchor)
        if c is None:
            c = [anchor] + [v for v in self._neighborhood_of(anchor) if v != anchor]
            c = c[: max(1, self.cfg.placement_candidates_k)]
            self.placement_cands_map[anchor] = c
        return c

    def _paper_cost(self, cong: float, rtt: float, cold: float, l_prog: float) -> float:
        c = cong if self.cfg.use_congestion_term else 0.0
        if self.cfg.use_rtt_term:
            c += self.cfg.lam_c * rtt
        if self.cfg.use_cold_term:
            c += self.cfg.lam_s * cold
        if self.cfg.use_progress_term:
            c += self.cfg.lam_p * l_prog * self.cfg.progress_scale_ms
        return float(c)

    def _placement_pick_nb(self, req: RequestSpec, anchor: int, current: int, t: float) -> tuple[int, float, float, int]:
        cands = self._placement_cands(anchor)
        avail_local = np.array([i for i, v in enumerate(cands) if self._node_alive(v, t)], dtype=int)
        if avail_local.size == 0:
            return anchor, 1.0, 0.0, 0
        nodes = [cands[i] for i in avail_local.tolist()]
        congs = np.array([self._observed_congestion(v, t=t) for v in nodes], dtype=float)
        rtts = np.array(
            [0.0 if v == current else sample_rtt_ms(self.topology, current, v, self.cfg, self.rng) for v in nodes],
            dtype=float,
        )
        colds = np.array([self.cfg.cold_start_ms if req.func not in self.nodes[v].cache else 0.0 for v in nodes], dtype=float)
        if self.cfg.cost_form == "paper":
            scores = np.array([self._paper_cost(congs[i], rtts[i], colds[i], 0.0) for i in range(len(nodes))], dtype=float)
        else:
            tails = np.array([self._observed_tail_p95(v, t=t) for v in nodes], dtype=float)
            lmb, mu = self.cfg.cost_lambda, self.cfg.cost_mu
            tw = max(0.0, 1.0 - lmb - mu)
            scores = self.cfg.cost_rtt_w * rtts + tw * tails + lmb * congs + colds
        policy = self._place_policy(anchor)
        action_idx, action_prob, _ = policy.select(
            available_indices=avail_local,
            score_hint=scores,
            progress_hint=np.zeros_like(scores),
            congestion_hint=congs,
            rng=self.rng,
        )
        chosen_local = int(np.where(avail_local == action_idx)[0][0])
        exec_node = int(cands[action_idx])
        if req.func in self.nodes[exec_node].cache:
            self.placement_cached_chosen += 1
        else:
            self.placement_noncached_chosen += 1
        return exec_node, float(action_prob), float(scores[chosen_local]), int(action_idx)

    def _boundary_node(self, zone: int, kint: int, t: float) -> int:
        ck = (zone, kint)
        if not self.cfg.churn_on and ck in self._boundary_cache:
            return self._boundary_cache[ck]
        ov = self.overlay
        assert ov is not None
        best, best_key = -1, None
        for v in np.where(self.topology.zones == zone)[0].tolist():
            if not self._node_alive(v, t):
                continue
            key = (-ov.pfx(int(ov.ids[v]), kint), ov.num_dist(int(ov.ids[v]), kint), v)
            if best_key is None or key < best_key:
                best, best_key = v, key
        if not self.cfg.churn_on:
            self._boundary_cache[ck] = best
        return best

    def _progress_cands(self, current: int, tid: int, t: float) -> list[int]:
        ov = self.overlay
        assert ov is not None
        p = ov.pfx(int(ov.ids[current]), tid)
        if p >= ov.n_digits:
            return []
        out = [v for v in ov.routing_table[current].get((p, ov.digit(tid, p)), []) if self._node_alive(v, t)]
        out += [v for v in ov.leaf_set[current] if self._node_alive(v, t) and ov.pfx(int(ov.ids[v]), tid) > p]
        return list(dict.fromkeys(out))

    def _choose_among(self, req: RequestSpec, current: int, cands: list[int], tid: int, t: float) -> tuple[int, float, float, int]:
        """Queue-aware selection among progress-preserving candidates (Algorithm 1 + selection policy)."""
        ov = self.overlay
        assert ov is not None
        kidx = ov.known_index[current]
        idxs = np.array([kidx[v] for v in cands], dtype=int)
        p_u = ov.pfx(int(ov.ids[current]), tid)
        rem = max(1, ov.n_digits - p_u)
        span = float(1 << ov.id_bits)
        rtts = np.array([sample_rtt_ms(self.topology, current, v, self.cfg, self.rng) for v in cands], dtype=float)
        congs = np.array([self._observed_congestion(v, t=t) for v in cands], dtype=float)
        gains = np.array([ov.pfx(int(ov.ids[v]), tid) - p_u for v in cands], dtype=float)
        prog_hint = np.array(
            [ov.pfx(int(ov.ids[v]), tid) + (0.5 - ov.num_dist(int(ov.ids[v]), tid) / span) for v in cands], dtype=float
        )
        if self.cfg.cost_form == "paper":
            colds = np.array([self.cfg.cold_start_ms if req.func not in self.nodes[v].cache else 0.0 for v in cands], dtype=float)
            l_prog = 1.0 - np.clip(gains / rem, 0.0, 1.0)
            scores = np.array([self._paper_cost(congs[i], rtts[i], colds[i], l_prog[i]) for i in range(len(cands))], dtype=float)
        else:
            tails = np.array([self._observed_tail_p95(v, t=t) for v in cands], dtype=float)
            comps = [
                self._cost_components(rtts[i], tails[i], congs[i], gains[i] / ov.n_digits,
                                      bool(self.topology.zones[current] != self.topology.zones[v]))
                for i, v in enumerate(cands)
            ]
            scores = np.array([self._routing_cost(c) for c in comps], dtype=float)
            for c in comps:
                for k, val in c.items():
                    self.cost_component_hist[k].append(float(val))
        policy = self.routing_policies[current]
        action_idx, prob, _ = policy.select(
            available_indices=idxs, score_hint=scores, progress_hint=prog_hint, congestion_hint=congs, rng=self.rng
        )
        chosen_local = int(np.where(idxs == action_idx)[0][0])
        return int(ov.known[current][action_idx]), float(prob), float(scores[chosen_local]), int(action_idx)

    def _route_step_prefix(self, req: RequestSpec, rs: ReqState, current: int, target: int, t: float) -> tuple[int, float, float, int, int]:
        """Returns (next, prob, cost, action_idx, cross); action_idx = -1 for deterministic hops."""
        ov = self.overlay
        assert ov is not None
        zones = self.topology.zones
        z = int(zones[current])
        k = rs.key_int

        def det(nxt: int, deliver: int = 0) -> tuple[int, float, float, int, int]:
            cross = int(zones[current] != zones[nxt])
            if cross and self.cfg.log_paths:
                self.path_exits.append((req.req_id, z, k, current, deliver))
            return nxt, 1.0, 0.0, -1, cross

        def pick(cands: list[int], tid: int) -> tuple[int, float, float, int, int]:
            nxt, prob, cost, aidx = self._choose_among(req, current, cands, tid, t)
            cross = int(zones[current] != zones[nxt])
            if cross and self.cfg.log_paths:
                self.path_exits.append((req.req_id, z, k, current, 0))
            return nxt, prob, cost, aidx, cross

        # Final delivery: the root is in the leaf set.
        if target in self.leaf_sets[current]:
            rs.boundary_target = None
            return det(target, deliver=1)

        def toward_boundary(B: int) -> tuple[int, float, float, int, int]:
            bid = int(ov.ids[B])
            cands = [v for v in self._progress_cands(current, bid, t) if zones[v] == z]
            if B in ov.known_index[current] and B not in cands:
                cands.append(B)
            if cands:
                return pick(cands, bid)
            self.fallback_hops += 1
            return det(B)

        P = self._progress_cands(current, k, t)
        if rs.boundary_target is not None:
            B = rs.boundary_target
            if current != B and self._node_alive(B, t):
                return toward_boundary(B)
            rs.boundary_target = None
            if P:
                exit_node = min(P, key=lambda v: (-ov.pfx(int(ov.ids[v]), k), int(ov.ids[v])))
                return det(exit_node)

        p_in = [v for v in P if zones[v] == z]
        if p_in:
            return pick(p_in, k)
        if P:
            if not self.cfg.boundary_rule:
                return pick(P, k)
            B = self._boundary_node(z, k, t)
            if B == current or B < 0:
                exit_node = min(P, key=lambda v: (-ov.pfx(int(ov.ids[v]), k), int(ov.ids[v])))
                return det(exit_node)
            rs.boundary_target = B
            return toward_boundary(B)
        # Rare case: no node with a longer prefix is known; move numerically closer.
        p = ov.pfx(int(ov.ids[current]), k)
        d_u = ov.num_dist(int(ov.ids[current]), k)
        closer = [
            v for v in ov.known[current]
            if self._node_alive(v, t) and ov.pfx(int(ov.ids[v]), k) >= p and ov.num_dist(int(ov.ids[v]), k) < d_u
        ]
        if closer:
            return det(min(closer, key=lambda v: ov.num_dist(int(ov.ids[v]), k)))
        self.fallback_hops += 1
        return det(target)

    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        t0 = time.perf_counter()

        req_states: dict[int, ReqState] = {}
        events: list[tuple[float, int, str, dict[str, Any]]] = []
        seq = 0

        if self.cfg.churn_on:
            rec_t = self.cfg.churn_at_s + self.cfg.churn_duration_s
            for n in sorted(self.failed_nodes):
                heapq.heappush(events, (float(self.cfg.churn_at_s), seq, "churn_fail", {"node": int(n)}))
                seq += 1
            for n in sorted(self.failed_nodes):
                heapq.heappush(events, (float(rec_t), seq, "churn_recover", {"node": int(n)}))
                seq += 1

        for req in self.workload:
            rs = ReqState(req=req, start_t=req.arrival_s, ingress=req.ingress, current=req.ingress, pending_end_feedback=[])
            rs.key_int = key_to_int(req.key, self.cfg.id_bits)
            req_states[req.req_id] = rs
            heapq.heappush(events, (req.arrival_s, seq, "at_node", {"req_id": req.req_id, "node": req.ingress}))
            seq += 1

        while events:
            t, _, ev_type, payload = heapq.heappop(events)
            if ev_type == "churn_fail":
                self._log_event({"t": float(t), "type": "node_fail", "node": int(payload["node"])})
                continue
            if ev_type == "churn_recover":
                self._log_event({"t": float(t), "type": "node_recover", "node": int(payload["node"])})
                continue

            req_id = int(payload["req_id"])
            rs = req_states[req_id]
            req = rs.req

            if ev_type == "at_node":
                current = int(payload["node"])
                rs.current = current

                if not self._node_alive(current, t):
                    alive_now = np.where(self._alive_mask(t))[0]
                    if alive_now.size == 0:
                        rs.success = False
                        heapq.heappush(events, (t, seq, "complete", {"req_id": req_id, "exec_node": current, "queue_ms": 0.0, "service_ms": 0.0, "cold": False}))
                        seq += 1
                        continue
                    current = int(self.rng.choice(alive_now))
                    rs.current = current
                    if rs.hops == 0:
                        rs.ingress = current

                alive_mask = self._alive_mask(t)
                target = self.topology.closest_node_to_key(req.key, alive_mask)
                if target < 0:
                    rs.success = False
                    heapq.heappush(events, (t, seq, "complete", {"req_id": req_id, "exec_node": current, "queue_ms": 0.0, "service_ms": 0.0, "cold": False}))
                    seq += 1
                    continue

                if current == target or rs.hops >= self.cfg.hop_limit:
                    anchor = target if self._node_alive(target, t) else current
                    rs.anchor = anchor
                    if not self.placement_active:
                        exec_node, place_prob, place_cost, place_action_idx = anchor, 1.0, 0.0, 0
                    elif self.cfg.placement_candidates_mode == "neighborhood":
                        exec_node, place_prob, place_cost, place_action_idx = self._placement_pick_nb(req=req, anchor=anchor, current=current, t=t)
                    else:
                        exec_node, place_prob, place_cost, place_action_idx = self._placement_pick(req=req, anchor=anchor, current=current, t=t)
                    if self.placement_active:
                        self.overhead.action_samples += 1
                        place_policy = self._place_policy(anchor)
                        if self.cfg.placement_feedback_mode == "hop":
                            place_policy.observe(action_idx=place_action_idx, cost=place_cost, prob=place_prob)
                            self.placement_cost_samples_ms.append(float(place_cost))
                            self._maybe_emit_policy_update(
                                t=t,
                                policy=place_policy,
                                node=anchor,
                                algo=f"place_{self.placement_policy_name}",
                            )
                        else:
                            rs.pending_end_feedback.append(
                                (
                                    place_policy,
                                    place_action_idx,
                                    place_prob,
                                    f"place_{self.placement_policy_name}",
                                    anchor,
                                    float(place_cost),
                                )
                            )

                    dispatch_t = t
                    if current != exec_node:
                        rtt2 = sample_rtt_ms(self.topology, current, exec_node, self.cfg, self.rng)
                        dispatch_t += rtt2 / 1000.0
                        rs.total_rtt_ms += rtt2
                        rs.hops += 1
                        rs.cross_zone_hops += int(self.topology.zones[current] != self.topology.zones[exec_node])

                    heapq.heappush(events, (dispatch_t, seq, "execute_arrive", {"req_id": req_id, "exec_node": exec_node}))
                    seq += 1
                    continue

                if self.overlay is not None:
                    nxt, p, step_cost, action_idx, cross = self._route_step_prefix(req=req, rs=rs, current=current, target=target, t=t)
                    det_hop = action_idx < 0
                else:
                    nxt, p, step_cost, action_idx, cross = self._route_step(req=req, current=current, t=t)
                    det_hop = False
                if action_idx < 0 and not det_hop:
                    rs.success = False
                    heapq.heappush(events, (t, seq, "complete", {"req_id": req_id, "exec_node": current, "queue_ms": 0.0, "service_ms": 0.0, "cold": False}))
                    seq += 1
                    continue

                policy = self.routing_policies[current]
                if det_hop:
                    pass
                elif self.cfg.routing_feedback_mode == "hop":
                    policy.observe(action_idx=action_idx, cost=step_cost, prob=p)
                    self.routing_cost_samples_ms.append(float(step_cost))
                    self._maybe_emit_policy_update(t=t, policy=policy, node=current, algo=self.routing_policy_name)
                else:
                    rs.pending_end_feedback.append((policy, action_idx, p, self.routing_policy_name, current, None))

                rtt_ms = sample_rtt_ms(self.topology, current, nxt, self.cfg, self.rng)
                if cross:
                    self.hop_lat_inter_max = max(self.hop_lat_inter_max, rtt_ms)
                else:
                    self.hop_lat_intra_max = max(self.hop_lat_intra_max, rtt_ms)
                t_next = t + rtt_ms / 1000.0
                if self.cfg.forwarding_cost_has_service and self._node_alive(nxt, t_next):
                    node_rt = self.nodes[nxt]
                    fwd_start = max(t_next, node_rt.next_free_time_s)
                    fwd_queue_ms = max(0.0, (fwd_start - t_next) * 1000.0)
                    if self.cfg.forward_service_mean_ms is not None:
                        fwd_service_ms = float(max(0.01, self.rng.exponential(self.cfg.forward_service_mean_ms)))
                    else:
                        fwd_service_ms = self._sample_service_ms()
                    node_rt.wait_sum_ms += fwd_queue_ms
                    node_rt.wait_n += 1
                    rs.fwd_queue_ms += fwd_queue_ms
                    fwd_done = fwd_start + (fwd_service_ms / 1000.0)
                    node_rt.next_free_time_s = fwd_done
                    node_rt.latency_samples_ms.append(fwd_queue_ms + fwd_service_ms)
                    t_next = fwd_done
                rs.total_rtt_ms += rtt_ms
                rs.hops += 1
                rs.route_hops += 1
                rs.cross_zone_hops += cross
                self.overhead.action_samples += 1

                if self.cfg.log_hops:
                  self._log_event(
                    {
                        "t": float(t_next),
                        "type": "hop",
                        "req_id": int(req.req_id),
                        "from": int(current),
                        "to": int(nxt),
                        "rtt_ms": float(rtt_ms),
                        "cost": float(step_cost),
                    }
                )

                heapq.heappush(events, (t_next, seq, "at_node", {"req_id": req_id, "node": nxt}))
                seq += 1

            elif ev_type == "execute_arrive":
                exec_node = int(payload["exec_node"])
                if not self._node_alive(exec_node, t):
                    rs.success = False
                    heapq.heappush(events, (t, seq, "complete", {"req_id": req_id, "exec_node": exec_node, "queue_ms": 0.0, "service_ms": 0.0, "cold": False}))
                    seq += 1
                    continue

                node_rt = self.nodes[exec_node]
                start_service_t = max(t, node_rt.next_free_time_s)
                queue_ms = max(0.0, (start_service_t - t) * 1000.0)
                node_rt.wait_sum_ms += queue_ms
                node_rt.wait_n += 1
                service_ms = self._sample_service_ms() * float(getattr(rs.req, "svc_scale", 1.0))
                cold = self._update_cache_and_cold(exec_node, rs.req.func)
                if cold:
                    service_ms += self.cfg.cold_start_ms
                done_t = start_service_t + (service_ms / 1000.0)
                node_rt.next_free_time_s = done_t
                node_rt.latency_samples_ms.append(queue_ms + service_ms)

                heapq.heappush(
                    events,
                    (done_t, seq, "complete", {"req_id": req_id, "exec_node": exec_node, "queue_ms": queue_ms, "service_ms": service_ms, "cold": cold}),
                )
                seq += 1

            elif ev_type == "complete":
                exec_node = int(payload["exec_node"])
                queue_ms = float(payload.get("queue_ms", 0.0))
                service_ms = float(payload.get("service_ms", 0.0))
                cold = bool(payload.get("cold", False))

                latency_ms = (t - rs.start_t) * 1000.0
                self.recent_latencies.append(latency_ms)

                final_success = bool(rs.success and latency_ms <= self.cfg.timeout_ms and rs.hops <= self.cfg.hop_limit + 1)
                success_timeout_only = bool(rs.success and latency_ms <= self.cfg.timeout_ms)
                success_hoplimit_only = bool(rs.success and rs.hops <= self.cfg.hop_limit + 1)

                if rs.pending_end_feedback:
                    final_cost = float(latency_ms) if final_success else float(self.cfg.timeout_ms * 2.0)
                    for pol, action_idx, prob, algo_label, node, cost_override in rs.pending_end_feedback:
                        observed_cost = float(cost_override) if cost_override is not None else final_cost
                        pol.observe(action_idx=action_idx, cost=observed_cost, prob=prob)
                        if algo_label.startswith("place_"):
                            self.placement_cost_samples_ms.append(float(observed_cost))
                        else:
                            self.routing_cost_samples_ms.append(float(observed_cost))
                        self._maybe_emit_policy_update(t=t, policy=pol, node=node, algo=algo_label)

                done = {
                    "t": float(t),
                    "type": "request_done",
                    "req_id": int(rs.req.req_id),
                    "req_index": int(rs.req.req_id),
                    "key": float(rs.req.key),
                    "func": int(rs.req.func),
                    "ingress": int(rs.ingress),
                    "exec_node": int(exec_node),
                    "hops": int(min(rs.hops, self.cfg.hop_limit + 1)),
                    "latency_ms": float(latency_ms),
                    "queue_ms": float(queue_ms),
                    "service_ms": float(service_ms),
                    "rtt_ms": float(rs.total_rtt_ms),
                    "cross_zone_hops": int(rs.cross_zone_hops),
                    "cold_start": bool(cold),
                    "success_timeout_only": success_timeout_only,
                    "success_hoplimit_only": success_hoplimit_only,
                    "success": final_success,
                    "route_hops": int(rs.route_hops),
                    "anchor": int(rs.anchor),
                    "exec_dist": int(
                        0 if exec_node == rs.anchor
                        else (1 if rs.anchor >= 0 and exec_node in self._neighborhood_of(rs.anchor) else 2)
                    ),
                    "fwd_queue_ms": float(rs.fwd_queue_ms),
                    "arrival_s": float(rs.start_t),
                    "ingress_zone": int(self.topology.zones[rs.ingress]),
                }
                self.request_rows.append(done)
                if self.cfg.log_hops:
                    self._log_event(done)

        runtime_s = time.perf_counter() - t0
        self.log_writer.close()

        summary_df = summarize_requests(self.request_rows, self.cfg.to_dict(), runtime_s=runtime_s, overhead=self.overhead)
        summary_df.to_csv(self.output_dir / "summary.csv", index=False)
        pd.DataFrame(self.request_rows).to_csv(self.output_dir / "requests.csv.gz", index=False, compression="gzip")
        if self.cfg.log_paths and self.path_exits:
            pd.DataFrame(self.path_exits, columns=["req_id", "zone", "key_int", "exit_node", "deliver"]).to_csv(
                self.output_dir / "paths.csv.gz", index=False, compression="gzip"
            )
        waits = np.array([nd.wait_sum_ms / nd.wait_n for nd in self.nodes if nd.wait_n >= 20], dtype=float)
        rev = {
            "node_wait_mean_max_ms": float(np.max(waits)) if waits.size else float("nan"),
            "node_wait_mean_p99_ms": float(np.percentile(waits, 99)) if waits.size else float("nan"),
            "node_wait_mean_avg_ms": float(np.mean(waits)) if waits.size else float("nan"),
            "hop_lat_intra_max_ms": float(self.hop_lat_intra_max),
            "hop_lat_inter_max_ms": float(self.hop_lat_inter_max),
            "fallback_hops": int(self.fallback_hops),
            "n_digits": int(self.overlay.n_digits) if self.overlay is not None else None,
        }
        with (self.output_dir / "revision_diag.json").open("w", encoding="utf-8") as fp:
            json.dump(rev, fp, indent=2)

        ts_df = policy_timeseries(self.policy_rows)
        ts_df.to_csv(self.output_dir / "policy_timeseries.csv", index=False)

        diag_workload = summarize_workload(self.workload, self.topology, self.cfg)
        diag_exec = summarize_execution(self.request_rows, self.topology, self.cfg)
        total_place = self.placement_cached_chosen + self.placement_noncached_chosen
        diag_exec["placement_cached_choice_frac"] = (
            float(self.placement_cached_chosen / max(1, total_place)) if total_place > 0 else float("nan")
        )
        diag_exec["placement_cached_choice_count"] = int(self.placement_cached_chosen)
        diag_exec["placement_noncached_choice_count"] = int(self.placement_noncached_chosen)

        diag_learning = summarize_learning(self.policy_rows, cost_component_samples=self.cost_component_samples)
        for name, payload in [
            ("diagnostics_workload.json", diag_workload),
            ("diagnostics_execution.json", diag_exec),
            ("diagnostics_learning.json", diag_learning),
        ]:
            with (self.output_dir / name).open("w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2)

        print(
            f"[diag] reqs={len(self.request_rows)} "
            f"p95={diag_exec.get('latency_p95_ms', float('nan')):.2f}ms "
            f"queue={diag_exec.get('queue_mean_ms', float('nan')):.2f}ms "
            f"gap={diag_learning.get('best_fixed_action_gap_mean', float('nan')):.4f}"
        )

        return summary_df, ts_df


def run_simulation(cfg: Config, output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sim = Simulator(cfg=cfg, output_dir=output_dir)
    return sim.run()
