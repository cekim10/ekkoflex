from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OverheadStats:
    policy_updates: int = 0
    action_samples: int = 0
    logged_bytes: int = 0


def safe_percentile(values: list[float] | np.ndarray, q: float, default: float = 0.0) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return default
    return float(np.percentile(arr, q))


def success_rate(success_flags: list[bool]) -> float:
    if not success_flags:
        return 0.0
    return float(np.mean(np.asarray(success_flags, dtype=float)))


def summarize_requests(
    request_rows: list[dict[str, Any]],
    cfg_dict: dict[str, Any],
    runtime_s: float,
    overhead: OverheadStats,
) -> pd.DataFrame:
    def build_row(df_slice: pd.DataFrame, phase: str) -> dict[str, Any]:
        lat = df_slice["latency_ms"].to_numpy(dtype=float) if not df_slice.empty else np.array([], dtype=float)
        warm_lat = (
            df_slice.loc[~df_slice["cold_start"].astype(bool), "latency_ms"].to_numpy(dtype=float)
            if not df_slice.empty
            else np.array([], dtype=float)
        )
        cold_lat = (
            df_slice.loc[df_slice["cold_start"].astype(bool), "latency_ms"].to_numpy(dtype=float)
            if not df_slice.empty
            else np.array([], dtype=float)
        )

        if "success_timeout_only" in df_slice.columns and not df_slice.empty:
            success_timeout_only = float(np.mean(df_slice["success_timeout_only"].astype(float)))
        else:
            success_timeout_only = float(np.mean(df_slice["success"].astype(float))) if not df_slice.empty else np.nan

        if "success_hoplimit_only" in df_slice.columns and not df_slice.empty:
            success_hoplimit_only = float(np.mean(df_slice["success_hoplimit_only"].astype(float)))
        else:
            success_hoplimit_only = float(np.mean(df_slice["success"].astype(float))) if not df_slice.empty else np.nan

        cold_rate = float(df_slice["cold_start"].astype(float).mean()) if not df_slice.empty else np.nan
        return {
            "phase": phase,
            "seed": cfg_dict.get("seed", -1),
            "algorithm": cfg_dict.get("algorithm", "unknown"),
            "routing_policy": cfg_dict.get("routing_policy"),
            "placement_policy": cfg_dict.get("placement_policy"),
            "n_nodes": cfg_dict.get("n_nodes", 0),
            "inter_zone_rtt_ms": cfg_dict.get("inter_zone_rtt_ms", np.nan),
            "arrival_rate_rps": cfg_dict.get("arrival_rate_rps", np.nan),
            "locality_bias": cfg_dict.get("locality_bias", np.nan),
            "churn_on": cfg_dict.get("churn_on", False),
            "reqs": int(df_slice.shape[0]),
            "success_rate": float(np.mean(df_slice["success"].astype(float))) if not df_slice.empty else 0.0,
            "p50_ms": safe_percentile(lat, 50, default=np.nan),
            "mean_ms": float(np.mean(lat)) if lat.size else np.nan,
            "p95_ms": safe_percentile(lat, 95, default=np.nan),
            "p99_ms": safe_percentile(lat, 99, default=np.nan),
            "warm_p95_ms": safe_percentile(warm_lat, 95, default=np.nan),
            "cold_p95_ms": safe_percentile(cold_lat, 95, default=np.nan),
            "slo_violation_rate": (
                float(np.mean((lat > float(cfg_dict.get("slo_ms", 200.0))).astype(float))) if lat.size else np.nan
            ),
            "cross_zone_ratio": (
                float(df_slice["cross_zone_hops"].sum() / max(1, df_slice["hops"].sum())) if not df_slice.empty else np.nan
            ),
            "mean_hops": float(df_slice["hops"].mean()) if not df_slice.empty else np.nan,
            "mean_queue_ms": float(df_slice["queue_ms"].astype(float).mean()) if not df_slice.empty else np.nan,
            "mean_service_ms": float(df_slice["service_ms"].astype(float).mean()) if not df_slice.empty else np.nan,
            "mean_rtt_ms": float(df_slice["rtt_ms"].astype(float).mean()) if not df_slice.empty else np.nan,
            "cold_start_rate": cold_rate,
            "exec_cold_start_rate": cold_rate,
            "cold_start_rate_by_policy": (
                f"{cfg_dict.get('placement_policy', cfg_dict.get('algorithm', 'unknown'))}:{cold_rate:.6f}"
                if not np.isnan(cold_rate)
                else np.nan
            ),
            "success_rate_timeout_only": success_timeout_only,
            "success_rate_hoplimit_only": success_hoplimit_only,
            "runtime_s": runtime_s,
            "policy_updates": overhead.policy_updates,
            "action_samples": overhead.action_samples,
            "logged_bytes": overhead.logged_bytes,
        }

    if not request_rows:
        empty = pd.DataFrame(
            columns=[
                "req_id",
                "success",
                "latency_ms",
                "cold_start",
                "cross_zone_hops",
                "hops",
                "queue_ms",
                "service_ms",
                "rtt_ms",
                "success_timeout_only",
                "success_hoplimit_only",
            ]
        )
        return pd.DataFrame([build_row(empty, "overall")])

    df = pd.DataFrame(request_rows)
    rows: list[dict[str, Any]] = [build_row(df, "overall")]
    if cfg_dict.get("ingress_mode") == "zone_shift":
        shift_idx = int(float(cfg_dict.get("reqs", len(request_rows))) * float(cfg_dict.get("ingress_shift_frac", 0.5)))
        phase1 = df[df["req_id"].astype(int) < shift_idx]
        phase2 = df[df["req_id"].astype(int) >= shift_idx]
        rows.append(build_row(phase1, "phase1"))
        rows.append(build_row(phase2, "phase2"))
    return pd.DataFrame(rows)


def policy_timeseries(policy_rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not policy_rows:
        return pd.DataFrame(columns=["algo", "episode", "best_fixed_action_gap", "entropy", "entropy_norm", "kl", "p95_ms"])
    df = pd.DataFrame(policy_rows)
    gap_col = "best_fixed_action_gap" if "best_fixed_action_gap" in df.columns else "nash_regret_proxy"
    out = (
        df.groupby(["algo", "episode"], as_index=False)
        .agg(
            best_fixed_action_gap=(gap_col, "mean"),
            entropy=("entropy", "mean"),
            entropy_norm=("entropy_norm", "mean"),
            kl=("kl", "mean"),
            p95_ms=("latest_req_p95_ms", "mean"),
        )
        .sort_values(["algo", "episode"])
    )
    # Backward-compatible alias.
    out["nash_regret_proxy"] = out["best_fixed_action_gap"]
    return out
