from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.figsize": (7.2, 4.2),
            "font.family": "DejaVu Serif",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "pdf.fonttype": 42,
        }
    )


def _algo_order() -> list[str]:
    return ["exp3", "greedy_progress", "least_congested", "static_score"]


def _algo_colors() -> dict[str, str]:
    return {
        "exp3": "#1f77b4",
        "greedy_progress": "#d62728",
        "least_congested": "#2ca02c",
        "static_score": "#9467bd",
    }


def _ci_agg(df: pd.DataFrame, group_cols: list[str], y: str) -> pd.DataFrame:
    g = df.groupby(group_cols, as_index=False).agg(mean=(y, "mean"), std=(y, "std"), n=(y, "count"))
    g["std"] = g["std"].fillna(0.0)
    g["ci"] = 1.96 * g["std"] / np.sqrt(np.maximum(g["n"], 1))
    g["lo"] = g["mean"] - g["ci"]
    g["hi"] = g["mean"] + g["ci"]
    return g


def _parse_figb_meta(path: Path) -> tuple[str, float, int]:
    algo = "unknown"
    rtt = np.nan
    seed = -1
    parts = path.parts

    for i, part in enumerate(parts):
        if part in _algo_order():
            algo = part
        if part.startswith("rtt_"):
            try:
                rtt = float(part.replace("rtt_", ""))
            except ValueError:
                rtt = np.nan
            if i > 0 and parts[i - 1] in _algo_order():
                algo = parts[i - 1]
        if part.startswith("figB_seed"):
            try:
                seed = int(part.replace("figB_seed", ""))
            except ValueError:
                seed = -1

    return algo, rtt, seed


def _collect_figb_policy_series(root: Path) -> pd.DataFrame:
    rows = []
    for p in root.rglob("policy_timeseries.csv"):
        if p.stat().st_size == 0:
            continue
        df = pd.read_csv(p)
        if df.empty:
            continue

        run_algo, rtt, seed = _parse_figb_meta(p)
        cfg_path = p.parent / "config.json"
        if cfg_path.exists() and run_algo == "unknown":
            with cfg_path.open("r", encoding="utf-8") as cf:
                cfg = json.load(cf)
            run_algo = str(cfg.get("algorithm", "unknown"))

        if "algo" in df.columns:
            df = df[df["algo"] == run_algo]
            if df.empty:
                df = pd.read_csv(p)
                if "algo" in df.columns:
                    df = df[~df["algo"].astype(str).str.startswith("place_")]

        if df.empty:
            continue

        df["run_algo"] = run_algo
        df["inter_zone_rtt_ms"] = rtt
        df["seed"] = seed
        rows.append(df)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def _collect_figb_request_episode_series(root: Path) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []

    for p in root.rglob("logs.jsonl"):
        run_algo, rtt, seed = _parse_figb_meta(p)
        cfg_path = p.parent / "config.json"
        episode_window = 200
        if cfg_path.exists():
            with cfg_path.open("r", encoding="utf-8") as cf:
                cfg = json.load(cf)
            episode_window = int(max(1, cfg.get("episode_window", 200)))
            if run_algo == "unknown":
                run_algo = str(cfg.get("algorithm", "unknown"))

        req_rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e.get("type") != "request_done":
                    continue
                req_rows.append(
                    {
                        "req_id": int(e.get("req_id", -1)),
                        "latency_ms": float(e.get("latency_ms", np.nan)),
                        "cross_zone_hops": float(e.get("cross_zone_hops", 0.0)),
                        "hops": float(e.get("hops", 0.0)),
                    }
                )

        if not req_rows:
            continue

        rdf = pd.DataFrame(req_rows).sort_values("req_id")
        rdf["episode"] = (rdf["req_id"] // episode_window) + 1
        agg = rdf.groupby("episode", as_index=False).agg(
            p95_ms=("latency_ms", lambda x: float(np.percentile(x.to_numpy(dtype=float), 95))),
            cross_zone_hops=("cross_zone_hops", "sum"),
            hops=("hops", "sum"),
        )
        agg["cross_zone_ratio"] = agg["cross_zone_hops"] / np.maximum(agg["hops"], 1.0)

        for _, r in agg.iterrows():
            rows.append(
                {
                    "run_algo": run_algo,
                    "inter_zone_rtt_ms": float(rtt),
                    "seed": int(seed),
                    "episode": int(r["episode"]),
                    "p95_ms": float(r["p95_ms"]),
                    "cross_zone_ratio": float(r["cross_zone_ratio"]),
                }
            )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _tail_run_metrics(req_ep: pd.DataFrame, tail_frac: float = 0.3) -> pd.DataFrame:
    if req_ep.empty:
        return pd.DataFrame()

    out = []
    for (algo, rtt, seed), g in req_ep.groupby(["run_algo", "inter_zone_rtt_ms", "seed"]):
        g = g.sort_values("episode")
        emax = int(g["episode"].max())
        start_ep = max(1, int(np.floor(emax * (1.0 - tail_frac))))
        tail = g[g["episode"] >= start_ep]
        out.append(
            {
                "run_algo": algo,
                "inter_zone_rtt_ms": float(rtt),
                "seed": int(seed),
                "tail_start_episode": start_ep,
                "tail_end_episode": emax,
                "tail_p95_ms": float(tail["p95_ms"].mean()),
                "tail_cross_zone_ratio": float(tail["cross_zone_ratio"].mean()),
            }
        )
    return pd.DataFrame(out)


def plot_figB(data_root: str | Path = "data/figB_multiseed", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    root = Path(data_root)
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)

    produced: list[Path] = []

    policy = _collect_figb_policy_series(root)
    req_ep = _collect_figb_request_episode_series(root)
    tail = _tail_run_metrics(req_ep)

    algo_colors = _algo_colors()

    if not policy.empty:
        exp3 = policy[policy["run_algo"] == "exp3"].copy()
        if not exp3.empty:
            if "entropy_norm" not in exp3.columns and "entropy" in exp3.columns:
                exp3["entropy_norm"] = exp3["entropy"]
            gap_metric = "best_fixed_action_gap" if "best_fixed_action_gap" in exp3.columns else "nash_regret_proxy"
            metrics = [
                (gap_metric, "Best Fixed-Action Gap", False),
                ("entropy_norm", "Normalized Entropy", False),
                ("kl", "KL(π_t || π_{t-1})", True),
            ]
            fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), sharex=True)
            rtts = sorted(exp3["inter_zone_rtt_ms"].dropna().unique().tolist())
            colors = plt.cm.viridis(np.linspace(0.1, 0.9, max(1, len(rtts))))

            for ax, (metric, title, logy) in zip(axes, metrics):
                stat = _ci_agg(exp3, ["inter_zone_rtt_ms", "episode"], metric)
                for i, rtt in enumerate(rtts):
                    s = stat[stat["inter_zone_rtt_ms"] == rtt].sort_values("episode")
                    if s.empty:
                        continue
                    if logy:
                        y = np.clip(s["mean"].to_numpy(dtype=float), 1e-6, None)
                        lo = np.clip(s["lo"].to_numpy(dtype=float), 1e-6, None)
                        hi = np.clip(s["hi"].to_numpy(dtype=float), 1e-6, None)
                        ax.plot(s["episode"], y, label=f"RTT={int(rtt)}ms", color=colors[i], lw=2.0)
                        ax.fill_between(s["episode"], lo, hi, color=colors[i], alpha=0.22)
                        ax.set_yscale("log")
                    else:
                        ax.plot(s["episode"], s["mean"], label=f"RTT={int(rtt)}ms", color=colors[i], lw=2.0)
                        ax.fill_between(s["episode"], s["lo"], s["hi"], color=colors[i], alpha=0.22)
                ax.set_title(title)
                ax.set_xlabel("Episode")
                ax.grid(alpha=0.25)

            axes[0].set_ylabel("Value")
            axes[-1].legend(loc="best", frameon=False)
            fig.tight_layout()
            p = out / "figB_convergence.pdf"
            fig.savefig(p)
            plt.close(fig)
            produced.append(p)

        # Regret vs episode baseline comparison at RTT=100ms.
        rtt_target = 100.0 if (policy["inter_zone_rtt_ms"] == 100.0).any() else float(policy["inter_zone_rtt_ms"].dropna().min())
        psub = policy[np.isclose(policy["inter_zone_rtt_ms"], rtt_target)]
        if not psub.empty:
            fig, ax = plt.subplots(figsize=(7.0, 4.2))
            gap_metric = "best_fixed_action_gap" if "best_fixed_action_gap" in psub.columns else "nash_regret_proxy"
            stat = _ci_agg(psub, ["run_algo", "episode"], gap_metric)
            for algo in _algo_order():
                s = stat[stat["run_algo"] == algo].sort_values("episode")
                if s.empty:
                    continue
                color = algo_colors.get(algo, None)
                ax.plot(s["episode"], s["mean"], lw=2.0, label=algo, color=color)
                ax.fill_between(s["episode"], s["lo"], s["hi"], alpha=0.2, color=color)
            ax.set_xlabel("Episode")
            ax.set_ylabel("Best fixed-action gap")
            ax.set_title(f"Regret by Algorithm (RTT={int(rtt_target)}ms)")
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, ncol=2)
            fig.tight_layout()
            p = out / "figB_regret_baselines.pdf"
            fig.savefig(p)
            plt.close(fig)
            produced.append(p)

    if not req_ep.empty:
        rtts = sorted(req_ep["inter_zone_rtt_ms"].dropna().unique().tolist())

        # Latency-vs-episode with baselines, faceted by RTT.
        n_panels = len(rtts)
        n_cols = 3
        n_rows = int(np.ceil(n_panels / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.6, 3.8 * n_rows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).ravel()
        lat_stat = _ci_agg(req_ep, ["inter_zone_rtt_ms", "run_algo", "episode"], "p95_ms")

        for idx, rtt in enumerate(rtts):
            ax = axes[idx]
            s_rtt = lat_stat[np.isclose(lat_stat["inter_zone_rtt_ms"], rtt)]
            for algo in _algo_order():
                s = s_rtt[s_rtt["run_algo"] == algo].sort_values("episode")
                if s.empty:
                    continue
                color = algo_colors.get(algo, None)
                ax.plot(s["episode"], s["mean"], lw=1.9, label=algo, color=color)
                ax.fill_between(s["episode"], s["lo"], s["hi"], alpha=0.2, color=color)
            ax.set_title(f"RTT={int(rtt)}ms")
            ax.grid(alpha=0.25)

        for j in range(n_panels, len(axes)):
            axes[j].axis("off")

        axes[0].set_ylabel("p95 latency (ms)")
        for ax in axes[-n_cols:]:
            ax.set_xlabel("Episode")
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout()
        p = out / "figB_latency_baselines.pdf"
        fig.savefig(p)
        plt.close(fig)
        produced.append(p)

    if not tail.empty:
        # Steady-state p95-vs-RTT comparison.
        fig, ax = plt.subplots(figsize=(7.0, 4.2))
        st = _ci_agg(tail, ["run_algo", "inter_zone_rtt_ms"], "tail_p95_ms")
        for algo in _algo_order():
            s = st[st["run_algo"] == algo].sort_values("inter_zone_rtt_ms")
            if s.empty:
                continue
            color = algo_colors.get(algo, None)
            ax.plot(s["inter_zone_rtt_ms"], s["mean"], marker="o", lw=2.0, label=algo, color=color)
            ax.fill_between(s["inter_zone_rtt_ms"], s["lo"], s["hi"], alpha=0.2, color=color)
        ax.set_xlabel("Inter-zone RTT (ms)")
        ax.set_ylabel("Steady-state p95 latency (ms)")
        ax.set_title("Steady-State Latency vs RTT")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, ncol=2)
        fig.tight_layout()
        p = out / "figB_steady_state_rtt.pdf"
        fig.savefig(p)
        plt.close(fig)
        produced.append(p)

        # Per-RTT Pareto panels: cross-zone ratio vs steady-state p95.
        pareto = tail.groupby(["inter_zone_rtt_ms", "run_algo"], as_index=False).agg(
            x_mean=("tail_cross_zone_ratio", "mean"),
            x_std=("tail_cross_zone_ratio", "std"),
            x_n=("tail_cross_zone_ratio", "count"),
            y_mean=("tail_p95_ms", "mean"),
            y_std=("tail_p95_ms", "std"),
            y_n=("tail_p95_ms", "count"),
        )
        pareto["x_std"] = pareto["x_std"].fillna(0.0)
        pareto["y_std"] = pareto["y_std"].fillna(0.0)
        pareto["x_ci"] = 1.96 * pareto["x_std"] / np.sqrt(np.maximum(pareto["x_n"], 1))
        pareto["y_ci"] = 1.96 * pareto["y_std"] / np.sqrt(np.maximum(pareto["y_n"], 1))

        rtts = sorted(pareto["inter_zone_rtt_ms"].dropna().unique().tolist())
        n_panels = len(rtts)
        n_cols = 3
        n_rows = int(np.ceil(n_panels / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.6, 3.8 * n_rows), sharex=False, sharey=True)
        axes = np.atleast_1d(axes).ravel()

        for i, rtt in enumerate(rtts):
            ax = axes[i]
            s_rtt = pareto[np.isclose(pareto["inter_zone_rtt_ms"], rtt)]
            for algo in _algo_order():
                s = s_rtt[s_rtt["run_algo"] == algo]
                if s.empty:
                    continue
                color = algo_colors.get(algo, None)
                row = s.iloc[0]
                ax.errorbar(
                    [row["x_mean"]],
                    [row["y_mean"]],
                    xerr=[row["x_ci"]],
                    yerr=[row["y_ci"]],
                    fmt="o",
                    color=color,
                    ecolor=color,
                    capsize=3,
                    label=algo,
                )
                ax.annotate(algo, (row["x_mean"], row["y_mean"]), fontsize=8, xytext=(4, 2), textcoords="offset points")
            ax.set_title(f"RTT={int(rtt)}ms")
            ax.set_xlabel("Cross-zone hop ratio")
            ax.grid(alpha=0.25)

        for j in range(n_panels, len(axes)):
            axes[j].axis("off")

        axes[0].set_ylabel("Steady-state p95 latency (ms)")
        fig.tight_layout()
        p = out / "figB_pareto_rtt.pdf"
        fig.savefig(p)
        plt.close(fig)
        produced.append(p)

    return produced


def plot_load(data_root: str | Path = "data/load_sweep", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = Path(data_root) / "summary_all.csv"
    if not summary_path.exists():
        return []

    df = pd.read_csv(summary_path)
    if df.empty:
        return []

    metrics = [("p95_ms", "p95 latency (ms)"), ("p99_ms", "p99 latency (ms)")]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.8), sharex=True)

    for ax, (metric, ylabel) in zip(axes, metrics):
        stat = _ci_agg(df, ["algorithm", "arrival_rate_rps"], metric)
        for algo in sorted(df["algorithm"].unique().tolist()):
            s = stat[stat["algorithm"] == algo]
            ax.plot(s["arrival_rate_rps"], s["mean"], marker="o", lw=1.8, label=algo)
            ax.fill_between(s["arrival_rate_rps"], s["lo"], s["hi"], alpha=0.15)
        ax.set_xlabel("Arrival rate (req/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=False)
    fig.tight_layout()
    p1 = out / "load_latency.pdf"
    fig.savefig(p1)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6.0, 4.0))
    stat2 = _ci_agg(df, ["algorithm", "arrival_rate_rps"], "slo_violation_rate")
    for algo in sorted(df["algorithm"].unique().tolist()):
        s = stat2[stat2["algorithm"] == algo]
        ax2.plot(s["arrival_rate_rps"], s["mean"], marker="o", lw=1.8, label=algo)
        ax2.fill_between(s["arrival_rate_rps"], s["lo"], s["hi"], alpha=0.15)
    ax2.set_xlabel("Arrival rate (req/s)")
    ax2.set_ylabel("SLO violation rate")
    ax2.set_title("SLO under load")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False)
    fig2.tight_layout()
    p2 = out / "load_slo.pdf"
    fig2.savefig(p2)
    plt.close(fig2)
    return [p1, p2]


def plot_locality(data_root: str | Path = "data/locality", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = Path(data_root) / "summary_all.csv"
    if not summary_path.exists():
        return []

    df = pd.read_csv(summary_path)
    if df.empty:
        return []

    stat = df.groupby("locality_bias", as_index=False).agg(
        p95_ms=("p95_ms", "mean"),
        p95_std=("p95_ms", "std"),
        cross_zone_ratio=("cross_zone_ratio", "mean"),
    )

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(stat["cross_zone_ratio"], stat["p95_ms"], marker="o", lw=1.8)
    for _, r in stat.iterrows():
        ax.annotate(f"b={int(r['locality_bias'])}", (r["cross_zone_ratio"], r["p95_ms"]), fontsize=8)
    ax.set_xlabel("Cross-zone hop ratio")
    ax.set_ylabel("p95 latency (ms)")
    ax.set_title("Locality Tradeoff Pareto")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    p = out / "locality_pareto.pdf"
    fig.savefig(p)
    plt.close(fig)
    return [p]


def _load_churn_timeseries(churn_root: Path, bin_s: float = 0.5) -> pd.DataFrame:
    rows = []
    for log_path in churn_root.rglob("logs.jsonl"):
        algo = "unknown"
        mode = "unknown"
        seed = -1
        parts = log_path.parts
        if len(parts) >= 5:
            try:
                algo = parts[-4]
                mode = parts[-3]
                seed = int(parts[-2].replace("seed", ""))
            except Exception:
                pass

        with log_path.open("r", encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                if e.get("type") == "request_done":
                    t = float(e.get("t", 0.0))
                    b = float(np.floor(t / bin_s) * bin_s)
                    rows.append(
                        {
                            "algo": algo,
                            "mode": mode,
                            "seed": seed,
                            "bin": b,
                            "latency_ms": float(e.get("latency_ms", np.nan)),
                            "success": float(bool(e.get("success", False))),
                            "nash": np.nan,
                        }
                    )
                elif e.get("type") == "policy_update":
                    t = float(e.get("t", 0.0))
                    b = float(np.floor(t / bin_s) * bin_s)
                    rows.append(
                        {
                            "algo": algo,
                            "mode": mode,
                            "seed": seed,
                            "bin": b,
                            "latency_ms": np.nan,
                            "success": np.nan,
                            "nash": float(e.get("best_fixed_action_gap", e.get("nash_regret_proxy", np.nan))),
                        }
                    )

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    ag = (
        df.groupby(["algo", "mode", "seed", "bin"], as_index=False)
        .agg(
            latency_p95=("latency_ms", lambda x: np.nanpercentile(x.dropna(), 95) if x.dropna().size else np.nan),
            success_rate=("success", "mean"),
            nash=("nash", "mean"),
        )
    )
    return ag


def plot_churn(data_root: str | Path = "data/churn", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)

    ts = _load_churn_timeseries(Path(data_root))
    if ts.empty:
        return []

    keep = ts[ts["mode"] == "random"] if (ts["mode"] == "random").any() else ts

    fig, axes = plt.subplots(3, 1, figsize=(7.6, 8.6), sharex=True)
    metrics = [("latency_p95", "p95 latency (ms)"), ("success_rate", "Success rate"), ("nash", "Best fixed-action gap")]
    for ax, (metric, ylabel) in zip(axes, metrics):
        st = _ci_agg(keep, ["algo", "bin"], metric).sort_values(["algo", "bin"])
        for algo in sorted(st["algo"].unique().tolist()):
            s = st[st["algo"] == algo]
            ax.plot(s["bin"], s["mean"], lw=1.8, label=algo)
            ax.fill_between(s["bin"], s["mean"] - s["ci"], s["mean"] + s["ci"], alpha=0.15)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)

    axes[-1].set_xlabel("Simulation time (s)")
    axes[0].legend(frameon=False, ncol=3)
    fig.tight_layout()
    p = out / "churn_recovery.pdf"
    fig.savefig(p)
    plt.close(fig)
    return [p]


def plot_overhead(data_root: str | Path = "data/overhead", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = Path(data_root) / "summary_all.csv"
    if not summary_path.exists():
        return []

    df = pd.read_csv(summary_path)
    if df.empty:
        return []

    metrics = ["policy_updates", "action_samples", "logged_bytes", "runtime_s"]
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.2), sharex=True)
    axes = axes.ravel()
    for i, metric in enumerate(metrics):
        st = _ci_agg(df, ["n_nodes"], metric).sort_values("n_nodes")
        ax = axes[i]
        ax.plot(st["n_nodes"], st["mean"], marker="o", lw=1.8)
        ax.fill_between(st["n_nodes"], st["mean"] - st["ci"], st["mean"] + st["ci"], alpha=0.18)
        ax.set_title(metric)
        ax.set_xlabel("N nodes")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    p = out / "overhead_scaling.pdf"
    fig.savefig(p)
    plt.close(fig)
    return [p]


def plot_ablation(data_root: str | Path = "data/ablation", fig_root: str | Path = "figs") -> list[Path]:
    _style()
    out = Path(fig_root)
    out.mkdir(parents=True, exist_ok=True)
    summary_path = Path(data_root) / "summary_all.csv"
    if not summary_path.exists():
        return []

    df = pd.read_csv(summary_path)
    if df.empty or "ablation" not in df.columns:
        return []

    st = df.groupby("ablation", as_index=False).agg(mean=("p95_ms", "mean")).sort_values("mean")
    fig, ax = plt.subplots(figsize=(10.0, 4.2))
    ax.bar(st["ablation"], st["mean"])
    ax.set_ylabel("p95 latency (ms)")
    ax.set_title("Ablation Summary")
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    p = out / "ablation_p95.pdf"
    fig.savefig(p)
    plt.close(fig)
    return [p]


def make_plots(name: str) -> list[Path]:
    key = name.lower()
    if key == "figb":
        return plot_figB()
    if key in {"load", "load_sweep"}:
        return plot_load()
    if key == "locality":
        return plot_locality()
    if key == "churn":
        return plot_churn()
    if key == "overhead":
        return plot_overhead()
    if key in {"ablation", "ablations"}:
        return plot_ablation()
    if key == "all":
        out: list[Path] = []
        out.extend(plot_figB())
        out.extend(plot_load())
        out.extend(plot_locality())
        out.extend(plot_churn())
        out.extend(plot_overhead())
        out.extend(plot_ablation())
        return out
    raise ValueError(f"unknown plot set: {name}")
