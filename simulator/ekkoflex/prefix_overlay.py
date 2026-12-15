"""Pastry-style prefix overlay used by routing_mode="prefix" (TPDS revision).

Each node keeps
  * a routing table: row r, column d holds up to `rt_slot_size` nodes that share the
    first r digits with the node and have digit d at position r (same-zone nodes first,
    i.e. proximity neighbor selection with zones as the proximity metric);
  * a leaf set: the `leaf_set_size` numerically closest nodes on the identifier ring;
  * a neighborhood set: `neighborhood_size` nodes in the same zone (physically close),
    used for placement candidates and recovery.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config
from .topology import Topology


@dataclass
class PrefixOverlay:
    ids: np.ndarray  # int64 identifiers, aligned with topology node order
    n_digits: int
    digit_bits: int
    id_bits: int
    routing_table: list[dict[tuple[int, int], list[int]]]
    leaf_set: list[list[int]]
    neighborhood: list[list[int]]
    known: list[list[int]]  # union of all overlay state, defines the action space per node
    known_index: list[dict[int, int]]
    sorted_order: np.ndarray  # node indices sorted by id

    def digit(self, x: int, pos: int) -> int:
        shift = self.id_bits - self.digit_bits * (pos + 1)
        return int((x >> shift) & ((1 << self.digit_bits) - 1))

    def pfx(self, a: int, b: int) -> int:
        x = int(a) ^ int(b)
        if x == 0:
            return self.n_digits
        lead_zero_bits = self.id_bits - x.bit_length()
        return lead_zero_bits // self.digit_bits

    def num_dist(self, a: int, b: int) -> int:
        span = 1 << self.id_bits
        d = abs(int(a) - int(b))
        return min(d, span - d)


def key_to_int(key: float, id_bits: int) -> int:
    span = 1 << id_bits
    return int(min(span - 1, max(0, int(float(key) * span))))


def build_prefix_overlay(cfg: Config, topology: Topology, rng: np.random.Generator) -> PrefixOverlay:
    n = topology.n_nodes
    id_bits = cfg.id_bits
    b = cfg.id_digit_bits
    n_digits = id_bits // b
    span = 1 << id_bits
    ids = np.minimum(span - 1, np.floor(topology.node_ids * span)).astype(np.int64)
    # Guarantee unique identifiers (collisions are astronomically unlikely, but be safe).
    seen: set[int] = set()
    for i in range(n):
        while int(ids[i]) in seen:
            ids[i] = (int(ids[i]) + 1) % span
        seen.add(int(ids[i]))

    zones = topology.zones
    # Group nodes by prefix value for every prefix length 1..n_digits.
    groups: list[dict[int, list[int]]] = [dict() for _ in range(n_digits + 1)]
    for length in range(1, n_digits + 1):
        shift = id_bits - b * length
        g = groups[length]
        for i in range(n):
            g.setdefault(int(ids[i]) >> shift, []).append(i)

    routing_table: list[dict[tuple[int, int], list[int]]] = []
    for u in range(n):
        rt: dict[tuple[int, int], list[int]] = {}
        uid = int(ids[u])
        for r in range(n_digits):
            own_prefix = uid >> (id_bits - b * r) if r > 0 else 0
            own_digit = (uid >> (id_bits - b * (r + 1))) & ((1 << b) - 1)
            any_entry = False
            for d in range(1 << b):
                if d == own_digit:
                    continue
                key = (own_prefix << b) | d
                members = groups[r + 1].get(key)
                if not members:
                    continue
                arr = np.asarray(members, dtype=int)
                same = arr[zones[arr] == zones[u]]
                other = arr[zones[arr] != zones[u]]
                same = rng.permutation(same)
                other = rng.permutation(other)
                picked = np.concatenate([same, other])[: cfg.rt_slot_size].tolist()
                rt[(r, d)] = [int(x) for x in picked]
                any_entry = True
            # Rows deeper than the populated part of the ID space are empty; stop early.
            if not any_entry and len(groups[r + 1].get(uid >> (id_bits - b * (r + 1)), [])) <= 1:
                break
        routing_table.append(rt)

    order = np.argsort(ids)
    pos = np.empty(n, dtype=int)
    pos[order] = np.arange(n)
    half = max(1, cfg.leaf_set_size // 2)
    leaf_set: list[list[int]] = []
    for u in range(n):
        p = pos[u]
        members = []
        for k in range(1, half + 1):
            members.append(int(order[(p - k) % n]))
            members.append(int(order[(p + k) % n]))
        leaf_set.append(list(dict.fromkeys(m for m in members if m != u)))

    neighborhood: list[list[int]] = []
    for u in range(n):
        same = np.where((zones == zones[u]) & (np.arange(n) != u))[0]
        k = min(cfg.neighborhood_size, same.size)
        neighborhood.append([int(x) for x in rng.choice(same, size=k, replace=False)] if k > 0 else [])

    known: list[list[int]] = []
    known_index: list[dict[int, int]] = []
    for u in range(n):
        allk: list[int] = []
        for entries in routing_table[u].values():
            allk.extend(entries)
        allk.extend(leaf_set[u])
        allk.extend(neighborhood[u])
        allk = list(dict.fromkeys(allk))
        known.append(allk)
        known_index.append({v: i for i, v in enumerate(allk)})

    return PrefixOverlay(
        ids=ids,
        n_digits=n_digits,
        digit_bits=b,
        id_bits=id_bits,
        routing_table=routing_table,
        leaf_set=leaf_set,
        neighborhood=neighborhood,
        known=known,
        known_index=known_index,
        sorted_order=order,
    )
