from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass
class Topology:
    node_ids: np.ndarray  # shape [N], values in [0,1)
    zones: np.ndarray  # shape [N], int zone id
    neighbors: list[list[int]]

    @property
    def n_nodes(self) -> int:
        return int(self.node_ids.shape[0])

    def ring_distance(self, x: float, y: float) -> float:
        d = abs(x - y)
        return min(d, 1.0 - d)

    def closest_node_to_key(self, key: float, alive_mask: np.ndarray | None = None) -> int:
        d = np.abs(self.node_ids - key)
        d = np.minimum(d, 1.0 - d)
        if alive_mask is not None:
            masked = np.where(alive_mask, d, np.inf)
            idx = int(np.argmin(masked))
            if np.isinf(masked[idx]):
                return -1
            return idx
        return int(np.argmin(d))


def _zone_assignment(n_nodes: int, n_zones: int) -> np.ndarray:
    zones = np.arange(n_nodes) % n_zones
    return zones.astype(int)


def build_topology(cfg: Config, rng: np.random.Generator) -> Topology:
    n = cfg.n_nodes
    node_ids = np.sort(rng.random(n))
    zones = _zone_assignment(cfg.n_nodes, cfg.n_zones)

    neighbors: list[list[int]] = []
    for u in range(n):
        same_zone = np.where((zones == zones[u]) & (np.arange(n) != u))[0]
        dist = np.abs(node_ids[same_zone] - node_ids[u])
        dist = np.minimum(dist, 1.0 - dist)
        order = np.argsort(dist)
        intra = same_zone[order[: min(cfg.m_intra, same_zone.size)]].tolist()

        other_zone = np.where(zones != zones[u])[0]
        inter_ct = min(cfg.m_inter, other_zone.size)
        inter = rng.choice(other_zone, size=inter_ct, replace=False).tolist() if inter_ct > 0 else []

        all_others = np.where(np.arange(n) != u)[0]
        ll_ct = min(cfg.long_links, all_others.size)
        long_links = rng.choice(all_others, size=ll_ct, replace=False).tolist() if ll_ct > 0 else []

        merged = list(dict.fromkeys(intra + inter + long_links))
        if not merged:
            fallback = int(rng.integers(0, n - 1))
            merged = [fallback if fallback < u else fallback + 1]
        neighbors.append(merged)

    return Topology(node_ids=node_ids, zones=zones, neighbors=neighbors)


def sample_rtt_ms(topology: Topology, u: int, v: int, cfg: Config, rng: np.random.Generator) -> float:
    same_zone = topology.zones[u] == topology.zones[v]
    base = cfg.base_intra_ms if same_zone else cfg.inter_zone_rtt_ms
    noise = rng.normal(0.0, cfg.rtt_noise_ms)
    return float(max(0.1, base + noise))


def candidate_execution_nodes(
    topology: Topology,
    responsible: int,
    ingress: int,
    cfg: Config,
    rng: np.random.Generator,
    alive_mask: np.ndarray,
) -> list[int]:
    candidates = {responsible}
    for v in topology.neighbors[responsible]:
        if alive_mask[v]:
            candidates.add(v)

    local_zone_nodes = np.where((topology.zones == topology.zones[ingress]) & alive_mask)[0]
    if local_zone_nodes.size > 0:
        add_n = min(max(0, cfg.placement_candidates_k - len(candidates)), local_zone_nodes.size)
        if add_n > 0:
            picks = rng.choice(local_zone_nodes, size=add_n, replace=False)
            for p in picks.tolist():
                candidates.add(int(p))

    alive_nodes = np.where(alive_mask)[0]
    while len(candidates) < cfg.placement_candidates_k and alive_nodes.size > 0:
        if len(candidates) >= alive_nodes.size:
            break
        p = int(rng.choice(alive_nodes))
        candidates.add(p)

    return sorted(candidates)
