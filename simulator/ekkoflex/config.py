from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Config:
    experiment_name: str = "custom"
    algorithm: str = "exp3"  # exp3|greedy_progress|least_congested|static_score
    routing_policy: str | None = None  # exp3|greedy_progress
    placement_policy: str | None = None  # exp3|static_score

    seed: int = 42
    reqs: int = 2000
    arrival_rate_rps: float = 200.0
    timeout_ms: float = 2000.0

    n_nodes: int = 200
    n_zones: int = 2
    m_intra: int = 4
    m_inter: int = 2
    long_links: int = 0

    base_intra_ms: float = 5.0
    inter_zone_rtt_ms: float = 50.0
    rtt_noise_ms: float = 2.0

    service_dist: str = "lognormal"  # lognormal|exponential
    service_mean_ms: float = 8.0
    service_sigma: float = 0.6

    function_count: int = 32
    cache_size: int = 8
    cold_start_ms: float = 40.0

    workload_model: str = "synthetic"  # synthetic|zipf|trace_like|trace_csv
    func_zipf_alpha: float = 1.2
    func_hotset_frac: float = 0.2
    hotset_traffic_frac: float = 0.8
    temporal_locality_on: bool = True
    locality_run_len: int = 20
    burstiness_on: bool = True
    burst_on_rate_mult: float = 3.0
    burst_off_rate_mult: float = 0.5
    burst_switch_prob: float = 0.02
    key_mode: str = "func_bound"  # uniform|func_bound|hot_keys
    keys_per_func: int = 8
    trace_csv_path: str | None = None

    hop_limit: int = 12
    forwarding_cost_has_service: bool = False

    routing_game_on: bool = True
    placement_game_on: bool = True
    placement_candidates_k: int = 8
    placement_cache_filter_on: bool = False
    cache_affinity_bonus_ms: float = 0.0

    cost_lambda: float = 0.15
    cost_mu: float = 0.6
    cost_rtt_w: float = 1.0
    progress_scale_ms: float = 500.0
    cost_clip_ms: float = 5000.0
    cost_normalize_terms: bool = True
    cost_scale_window: int = 2000
    diagnostics_sample_rate: float = 0.01
    use_tail_term: bool = True
    use_congestion_term: bool = True
    use_progress_term: bool = True

    locality_bias: float = 0.0  # ms-equivalent penalty for cross-zone placement/hops

    exp3_gamma: float = 0.08
    exp3_eta: float = 0.1
    exp3_decay_on: bool = False
    exp3_gamma_decay: float = 0.97
    exp3_gamma_min: float = 0.01
    exp3_score_mix: float = 0.0
    exp3_score_temp: float = 200.0
    placement_exp3_gamma: float | None = None
    placement_exp3_decay_on: bool = True
    placement_exp3_gamma_decay: float = 0.95
    placement_exp3_gamma_min: float = 0.005
    placement_exp3_score_mix: float = 0.3
    placement_exp3_score_temp: float = 200.0
    exp3_use_shared_scale: bool = True
    episode_window: int = 25
    feedback_mode: str = "hop"  # hop|end_to_end
    routing_feedback_mode: str = "hop"  # hop|end_to_end
    placement_feedback_mode: str = "end_to_end"  # hop|end_to_end

    ingress_mode: str = "random"  # random|zone|zone_shift
    ingress_zone: int = 0
    ingress_zone_2: int = 1
    ingress_shift_frac: float = 0.5

    churn_on: bool = False
    churn_at_s: float = 3.0
    churn_duration_s: float = 2.0
    churn_fail_fraction: float = 0.2
    churn_mode: str = "random"  # random|zone
    churn_zone: int = 0

    queue_tail_window: int = 200
    metric_staleness_ms: float = 0.0
    metric_noise_frac: float = 0.0
    slo_ms: float = 200.0
    log_action_probs: bool = False

    output_dir: str = "data/run"

    # ---- Revision (TPDS major revision) extensions; defaults keep legacy behavior ----
    # Overlay routing: "ring" = legacy ring-distance neighbors; "prefix" = Pastry-style
    # prefix routing table + leaf set + neighborhood set, with boundary-aware exits.
    routing_mode: str = "ring"  # ring|prefix
    id_bits: int = 32
    id_digit_bits: int = 4  # b in the paper (base 2^b digits)
    rt_slot_size: int = 3  # alternative entries kept per routing-table slot
    leaf_set_size: int = 8
    neighborhood_size: int = 7
    boundary_rule: bool = True  # deterministic zone exits via boundary node (path convergence)
    # Placement candidates: "legacy" (anchor + neighbors + random local nodes) or
    # "neighborhood" (anchor + its neighborhood set; keeps execution near the image root).
    placement_candidates_mode: str = "legacy"  # legacy|neighborhood
    # Cost form: "legacy" (normalized convex mix) or "paper" (Eq. 2:
    # l(v) = L_queue + lam_c*L_cross + lam_s*L_startup + lam_p*L_progress, all in ms).
    cost_form: str = "legacy"  # legacy|paper
    lam_c: float = 1.0
    lam_s: float = 1.0
    lam_p: float = 1.0
    use_rtt_term: bool = True
    use_cold_term: bool = True
    # Forwarding cost: if set, intermediate hops use exponential(mean) service instead of
    # the function service distribution (requires forwarding_cost_has_service=True).
    forward_service_mean_ms: float | None = None
    log_hops: bool = True
    log_paths: bool = False

    extra: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.n_nodes <= 1:
            raise ValueError("n_nodes must be > 1")
        if self.n_zones < 1 or self.n_zones > self.n_nodes:
            raise ValueError("n_zones must be in [1, n_nodes]")
        if isinstance(self.inter_zone_rtt_ms, list):
            raise ValueError("inter_zone_rtt_ms must be a single float for one run; use run_sweep for RTT sweeps")
        if not (0.0 <= self.cost_lambda <= 1.0 and 0.0 <= self.cost_mu <= 1.0):
            raise ValueError("cost_lambda and cost_mu must be in [0,1]")
        if self.cost_rtt_w < 0.0:
            raise ValueError("cost_rtt_w must be >= 0")
        if self.progress_scale_ms < 0.0:
            raise ValueError("progress_scale_ms must be >= 0")
        if self.cost_clip_ms <= 0.0:
            raise ValueError("cost_clip_ms must be > 0")
        if self.cost_scale_window < 10:
            raise ValueError("cost_scale_window must be >= 10")
        if not (0.0 <= self.diagnostics_sample_rate <= 1.0):
            raise ValueError("diagnostics_sample_rate must be in [0,1]")
        if self.cache_affinity_bonus_ms < 0.0:
            raise ValueError("cache_affinity_bonus_ms must be >= 0")
        if self.cost_lambda + self.cost_mu > 1.0 + 1e-9:
            raise ValueError("cost_lambda + cost_mu must be <= 1")
        if self.algorithm not in {"exp3", "greedy_progress", "least_congested", "static_score"}:
            raise ValueError(f"unsupported algorithm: {self.algorithm}")
        if self.routing_policy is not None and self.routing_policy not in {
            "exp3", "greedy_progress", "static_score", "least_congested", "po2"
        }:
            raise ValueError("routing_policy must be one of: exp3, greedy_progress, static_score, least_congested, po2")
        if self.placement_policy is not None and self.placement_policy not in {"exp3", "static_score", "po2", "anchor"}:
            raise ValueError("placement_policy must be one of: exp3, static_score, po2, anchor")
        if self.routing_mode not in {"ring", "prefix"}:
            raise ValueError("routing_mode must be ring or prefix")
        if self.placement_candidates_mode not in {"legacy", "neighborhood"}:
            raise ValueError("placement_candidates_mode must be legacy or neighborhood")
        if self.cost_form not in {"legacy", "paper"}:
            raise ValueError("cost_form must be legacy or paper")
        if self.id_bits % self.id_digit_bits != 0 or self.id_bits > 62:
            raise ValueError("id_bits must be a multiple of id_digit_bits and <= 62")
        if min(self.lam_c, self.lam_s, self.lam_p) < 0.0:
            raise ValueError("lam_c, lam_s, lam_p must be >= 0")
        if self.feedback_mode not in {"hop", "end_to_end"}:
            raise ValueError(f"unsupported feedback_mode: {self.feedback_mode}")
        if self.routing_feedback_mode not in {"hop", "end_to_end"}:
            raise ValueError(f"unsupported routing_feedback_mode: {self.routing_feedback_mode}")
        if self.placement_feedback_mode not in {"hop", "end_to_end"}:
            raise ValueError(f"unsupported placement_feedback_mode: {self.placement_feedback_mode}")
        if self.service_dist not in {"lognormal", "exponential"}:
            raise ValueError(f"unsupported service_dist: {self.service_dist}")
        if self.episode_window < 1:
            raise ValueError("episode_window must be >= 1")
        if self.hop_limit < 1:
            raise ValueError("hop_limit must be >= 1")
        if self.metric_staleness_ms < 0.0:
            raise ValueError("metric_staleness_ms must be >= 0")
        if self.metric_noise_frac < 0.0:
            raise ValueError("metric_noise_frac must be >= 0")
        if self.exp3_eta <= 0:
            raise ValueError("exp3_eta must be > 0")
        if not (0.0 <= self.exp3_gamma_min <= 1.0):
            raise ValueError("exp3_gamma_min must be in [0,1]")
        if not (0.0 < self.exp3_gamma_decay <= 1.0):
            raise ValueError("exp3_gamma_decay must be in (0,1]")
        if self.placement_exp3_gamma is not None and not (0.0 <= self.placement_exp3_gamma <= 1.0):
            raise ValueError("placement_exp3_gamma must be in [0,1] or None")
        if not (0.0 <= self.placement_exp3_gamma_min <= 1.0):
            raise ValueError("placement_exp3_gamma_min must be in [0,1]")
        if not (0.0 < self.placement_exp3_gamma_decay <= 1.0):
            raise ValueError("placement_exp3_gamma_decay must be in (0,1]")
        if not (0.0 <= self.exp3_score_mix <= 1.0):
            raise ValueError("exp3_score_mix must be in [0,1]")
        if self.exp3_score_temp <= 0.0:
            raise ValueError("exp3_score_temp must be > 0")
        if not (0.0 <= self.placement_exp3_score_mix <= 1.0):
            raise ValueError("placement_exp3_score_mix must be in [0,1]")
        if self.placement_exp3_score_temp <= 0.0:
            raise ValueError("placement_exp3_score_temp must be > 0")
        if self.ingress_mode not in {"random", "zone", "zone_shift"}:
            raise ValueError("ingress_mode must be one of: random, zone, zone_shift")
        if not (0.0 <= self.ingress_shift_frac <= 1.0):
            raise ValueError("ingress_shift_frac must be in [0,1]")
        if self.workload_model not in {"synthetic", "zipf", "trace_like", "trace_csv"}:
            raise ValueError("workload_model must be one of: synthetic, zipf, trace_like, trace_csv")
        if self.func_zipf_alpha <= 0.0:
            raise ValueError("func_zipf_alpha must be > 0")
        if not (0.0 < self.func_hotset_frac <= 1.0):
            raise ValueError("func_hotset_frac must be in (0,1]")
        if not (0.0 < self.hotset_traffic_frac <= 1.0):
            raise ValueError("hotset_traffic_frac must be in (0,1]")
        if self.locality_run_len < 1:
            raise ValueError("locality_run_len must be >= 1")
        if self.burst_on_rate_mult <= 0.0 or self.burst_off_rate_mult <= 0.0:
            raise ValueError("burst_on_rate_mult and burst_off_rate_mult must be > 0")
        if not (0.0 <= self.burst_switch_prob <= 1.0):
            raise ValueError("burst_switch_prob must be in [0,1]")
        if self.key_mode not in {"uniform", "func_bound", "hot_keys"}:
            raise ValueError("key_mode must be one of: uniform, func_bound, hot_keys")
        if self.keys_per_func < 1:
            raise ValueError("keys_per_func must be >= 1")
        if self.workload_model == "trace_csv" and (self.trace_csv_path is None or str(self.trace_csv_path).strip() == ""):
            raise ValueError("trace_csv_path is required when workload_model=trace_csv")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Config":
        # Backward compatibility: legacy configs used one shared feedback_mode.
        if "routing_feedback_mode" not in d and "placement_feedback_mode" not in d and "feedback_mode" in d:
            d = dict(d)
            d["routing_feedback_mode"] = d["feedback_mode"]
            d["placement_feedback_mode"] = d["feedback_mode"]
        cfg = cls(**d)
        cfg.validate()
        return cfg

    @classmethod
    def from_json(cls, path: str | Path) -> "Config":
        with Path(path).open("r", encoding="utf-8") as f:
            d = json.load(f)
        return cls.from_dict(d)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def override(self, **kwargs: Any) -> "Config":
        d = self.to_dict()
        d.update({k: v for k, v in kwargs.items() if v is not None})
        return Config.from_dict(d)
