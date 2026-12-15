#!/usr/bin/env python3
"""Figures and tables for the TPDS revision experiments.

Reads data/revision/results.csv (+ per-run requests/paths) and writes
data/revision/figs/*.pdf and data/revision/summary.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("data/revision")
FIG = ROOT / "figs"
FIG.mkdir(parents=True, exist_ok=True)
R = pd.read_csv(ROOT / "results.csv")
if "error" in R.columns:
    R = R[R["error"].isna()]
OUT: list[str] = []

mpl.rcParams.update({"font.size": 11, "font.family": "serif", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
STY = {
    "Ekko": dict(color="#7f7f7f", ls=":", marker="o"),
    "Greedy": dict(color="#E69F00", ls="--", marker="s"),
    "Po2-Hop": dict(color="#009E73", ls="-.", marker="D"),
    "EkkoFlex": dict(color="#6A3D9A", ls="-", marker="^"),
}


def ci95(x: np.ndarray) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return 0.0
    return float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def md_table(df: pd.DataFrame, floatfmt: str = ".2f") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(format(v, floatfmt) if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run_dir(group: str, label: str, seed: int) -> Path:
    return ROOT / "runs" / group / label.replace(" ", "_").replace("/", "_") / f"seed{seed}"


def sec(title: str) -> None:
    OUT.append(f"\n## {title}\n")


def agg(df: pd.DataFrame, by: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        row["n"] = len(g)
        for m in metrics:
            row[m] = g[m].mean()
            row[m + "_ci"] = ci95(g[m].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- E1 main
def main_comparison() -> None:
    d = R[R.group == "main"]
    if d.empty:
        return
    sec("E1. Ekko vs. EkkoFlex (main setting, N=1000, 8 zones, 20k req/s, 10 seeds)")
    ms = ["queue_p90", "queue_p99", "queue_mean", "lat_mean", "lat_p95", "lat_p99", "cross_zone_frac", "cold_frac", "hops_mean", "exec_at_root"]
    a = agg(d, ["workload", "system"], ms)
    show = a[["workload", "system", "n"] + ms].copy()
    OUT.append(md_table(show))
    for wl in ["skewed", "balanced"]:
        x = a[a.workload == wl].set_index("system")
        if {"Ekko", "EkkoFlex"} <= set(x.index):
            for m in ["queue_p90", "queue_p99", "lat_mean", "lat_p95"]:
                red = 100 * (1 - x.loc["EkkoFlex", m] / x.loc["Ekko", m])
                OUT.append(f"- {wl}: EkkoFlex vs Ekko {m}: {red:.1f}% reduction")
            for s in ["Greedy", "Po2-Hop"]:
                if s in x.index:
                    red = 100 * (1 - x.loc["EkkoFlex", "lat_p95"] / x.loc[s, "lat_p95"])
                    OUT.append(f"- {wl}: EkkoFlex vs {s} lat_p95: {red:+.1f}% reduction (negative = EkkoFlex worse)")

    # Queue wait CDF (skewed), pooled over seeds.
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for k, wl in enumerate(["skewed", "balanced"]):
        for s in STY:
            vals = []
            for seed in sorted(d[(d.system == s) & (d.workload == wl)].seed.unique()):
                p = run_dir("main", f"{s}|{wl}", int(seed)) / "requests.csv.gz"
                if p.exists():
                    q = pd.read_csv(p, usecols=["queue_ms", "fwd_queue_ms"])
                    vals.append((q.queue_ms + q.fwd_queue_ms).to_numpy())
            if not vals:
                continue
            v = np.sort(np.concatenate(vals))
            ax[k].plot(np.maximum(v, 0.1), np.linspace(0, 1, v.size), color=STY[s]["color"], ls=STY[s]["ls"], label=s)
        ax[k].set_xscale("log")
        ax[k].set_xlabel("Queue wait time (ms)")
        ax[k].set_title(f"({'ab'[k]}) {wl} workload", fontsize=11)
    ax[0].set_ylabel("CDF")
    ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e1_queue_cdf.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    sk = a[a.workload == "skewed"].set_index("system").reindex(list(STY))
    for i, (m, lab) in enumerate([("cross_zone_frac", "Cross-zone fraction"), ("cold_frac", "Cold-start fraction"), ("lat_p95", "P95 latency (ms)")]):
        ax[i].bar(range(len(sk)), sk[m], yerr=sk[m + "_ci"], color=[STY[s]["color"] for s in sk.index], capsize=3)
        ax[i].set_xticks(range(len(sk)))
        ax[i].set_xticklabels(sk.index, rotation=20, fontsize=9)
        ax[i].set_ylabel(lab)
    fig.tight_layout()
    fig.savefig(FIG / "e1_locality_bars.pdf")
    plt.close(fig)


def load_sweep() -> None:
    d = R[R.group == "load"]
    m = R[(R.group == "main") & (R.workload == "skewed")].copy()
    if d.empty:
        return
    m["rate"] = 20000.0
    d = pd.concat([d, m[m.seed < 5]], ignore_index=True)
    sec("E1b. Load sweep (skewed, 5 seeds)")
    a = agg(d, ["rate", "system"], ["lat_p95", "queue_p90", "lat_mean"])
    OUT.append(md_table(a.pivot(index="rate", columns="system", values="lat_p95").reset_index(), ".1f"))
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    for s in STY:
        x = a[a.system == s].sort_values("rate")
        if x.empty:
            continue
        ax.errorbar(x.rate / 1000, x.lat_p95, yerr=x.lat_p95_ci, color=STY[s]["color"], ls=STY[s]["ls"], marker=STY[s]["marker"], label=s, capsize=3)
    ax.set_yscale("log")
    ax.set_xlabel("Arrival rate (k req/s)")
    ax.set_ylabel("P95 latency (ms)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e1b_load_sweep.pdf")
    plt.close(fig)


def ablation() -> None:
    d = R[R.group == "ablation"]
    if d.empty:
        return
    sec("E2. Ablation of cost terms (EkkoFlex selection, skewed, 10 seeds)")
    order = ["progress only", "+queue", "+queue+cross", "all terms"]
    ekko = R[(R.group == "main") & (R.label == "Ekko|skewed")].assign(variant="Ekko (baseline)")
    d = pd.concat([ekko, d], ignore_index=True)
    a = agg(d, ["variant"], ["queue_p90", "lat_p95", "cross_zone_frac", "cold_frac"])
    a["o"] = a.variant.map({v: i for i, v in enumerate(["Ekko (baseline)"] + order)})
    OUT.append(md_table(a.sort_values("o")[["variant", "n", "queue_p90", "queue_p90_ci", "lat_p95", "cross_zone_frac", "cold_frac"]]))


def sensitivity() -> None:
    d = R[R.group == "sens"]
    if not d.empty:
        sec("E3. Weight sensitivity (EkkoFlex, skewed, 5 seeds; default = 1.0)")
        a = agg(d, ["param", "value"], ["lat_p95", "queue_p90", "cross_zone_frac", "cold_frac", "hops_mean"])
        OUT.append(md_table(a[["param", "value", "lat_p95", "queue_p90", "cross_zone_frac", "cold_frac", "hops_mean"]]))
        fig, ax = plt.subplots(1, 4, figsize=(13, 3.0))
        names = {"lam_c": r"$\lambda_c$", "lam_s": r"$\lambda_s$", "lam_p": r"$\lambda_p$"}
        cols = {"lam_c": "#1f77b4", "lam_s": "#d62728", "lam_p": "#2ca02c"}
        for i, (m, lab) in enumerate([("lat_p95", "P95 latency (ms)"), ("cross_zone_frac", "Cross-zone fraction"),
                                      ("cold_frac", "Cold-start fraction"), ("hops_mean", "Mean hops")]):
            for p in ["lam_c", "lam_s", "lam_p"]:
                x = a[a.param == p].sort_values("value")
                xv = np.where(x.value == 0, 0.125, x.value)
                ax[i].errorbar(xv, x[m], yerr=x[m + "_ci"], marker="o", color=cols[p], label=names[p], capsize=2)
            ax[i].set_xscale("log", base=2)
            ax[i].set_xticks([0.125, 0.25, 0.5, 1, 2, 4])
            ax[i].set_xticklabels(["0", ".25", ".5", "1", "2", "4"])
            ax[i].set_xlabel("Weight value")
            ax[i].set_ylabel(lab)
        ax[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIG / "e3_weight_sensitivity.pdf")
        plt.close(fig)
    d = R[R.group == "sens_sel"]
    if not d.empty:
        sec("E3b. Selection-parameter sensitivity (tau in ms, kappa)")
        a = agg(d, ["param", "value"], ["lat_p95", "queue_p90", "lat_mean"])
        OUT.append(md_table(a[["param", "value", "lat_p95", "lat_p95_ci", "queue_p90", "lat_mean"]]))


def staleness() -> None:
    d = R[R.group == "stale"]
    if d.empty:
        return
    sec("E4. Queue-state staleness (update period), 10 seeds")
    a = agg(d, ["stale", "system"], ["lat_p95", "queue_mean", "queue_p90", "lat_mean"])
    OUT.append(md_table(a.pivot(index="stale", columns="system", values="lat_p95").reset_index(), ".1f"))
    OUT.append("\nMean queue wait (ms):\n")
    OUT.append(md_table(a.pivot(index="stale", columns="system", values="queue_mean").reset_index(), ".1f"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
        x = a[a.system == s].sort_values("stale")
        for i, m in enumerate(["queue_mean", "lat_p95"]):
            ax[i].errorbar(x.stale, x[m], yerr=x[m + "_ci"], color=STY[s]["color"], ls=STY[s]["ls"], marker=STY[s]["marker"], label=s, capsize=3)
    ax[0].set_ylabel("Mean queue wait (ms)")
    ax[1].set_ylabel("P95 latency (ms)")
    for i in range(2):
        ax[i].set_xlabel("Queue-state update period (ms)")
    ax[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e4_staleness.pdf")
    plt.close(fig)


def paired_deltas(d: pd.DataFrame, metric: str, xcol: str = "noise") -> pd.DataFrame:
    rows = []
    for s, g in d.groupby("system"):
        base = g[g[xcol] == 0].set_index("seed")[metric]
        for x, h in g.groupby(xcol):
            v = h.set_index("seed")[metric]
            common = base.index.intersection(v.index)
            diff = (v.loc[common] - base.loc[common]).to_numpy()
            if x == 0:
                p = float("nan")
            else:
                p = float(stats.ttest_1samp(diff, 0.0).pvalue) if diff.size > 1 and np.std(diff) > 0 else float("nan")
            rows.append(dict(system=s, x=x, delta=diff.mean(), ci=ci95(diff), p=p, n=diff.size))
    return pd.DataFrame(rows)


def noise() -> None:
    for grp, title, fname in [("noise", "E5. i.i.d. monitoring noise (fresh state), paired deltas vs alpha=0, 10 seeds", "e5_noise"),
                              ("noise_stale", "E5b. Monitoring noise with 50 ms update period, paired deltas, 10 seeds", "e5b_noise_stale")]:
        d = R[R.group == grp]
        if d.empty:
            continue
        sec(title)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.0))
        for i, (m, lab) in enumerate([("queue_mean", r"$\Delta$ mean queue (ms)"), ("lat_mean", r"$\Delta$ mean latency (ms)"), ("lat_p95", r"$\Delta$ P95 latency (ms)")]):
            pdl = paired_deltas(d, m)
            OUT.append(f"\n{m}:\n")
            OUT.append(md_table(pdl.pivot(index="x", columns="system", values="delta").reset_index(), ".2f"))
            OUT.append("\n95% CI half-width / p-value (paired t-test vs alpha=0):\n")
            tmp = pdl.assign(cell=pdl.apply(lambda r: f"±{r.ci:.2f} / p={r.p:.3f}", axis=1))
            OUT.append(md_table(tmp.pivot(index="x", columns="system", values="cell").reset_index()))
            for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
                x = pdl[pdl.system == s].sort_values("x")
                ax[i].plot(x.x, x.delta, color=STY[s]["color"], ls=STY[s]["ls"], marker=STY[s]["marker"], label=s)
                ax[i].fill_between(x.x, x.delta - x.ci, x.delta + x.ci, color=STY[s]["color"], alpha=0.15)
            ax[i].axhline(0, color="k", lw=0.6, ls=":")
            ax[i].set_xlabel(r"Metric noise fraction $\alpha$")
            ax[i].set_ylabel(lab)
        ax[0].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"{fname}.pdf")
        plt.close(fig)
        a = agg(d, ["noise", "system"], ["lat_p95"])
        OUT.append("\nAbsolute P95 latency (ms):\n")
        OUT.append(md_table(a.pivot(index="noise", columns="system", values="lat_p95").reset_index(), ".1f"))


def scale_noise() -> None:
    d = R[R.group == "scale_noise"]
    if d.empty:
        return
    sec("E5c. Larger scale (N=4000, 16 zones, 80k req/s), 5 seeds")
    a = agg(d, ["stale", "noise", "system"], ["lat_p95", "queue_mean", "lat_mean"])
    OUT.append(md_table(a[["stale", "noise", "system", "n", "lat_p95", "lat_p95_ci", "queue_mean", "lat_mean"]]))


def mobility() -> None:
    d = R[R.group == "mobility"]
    if d.empty:
        return
    sec("E6. Client mobility (ingress migrates zone 0 -> zone 1 at the midpoint), 10 seeds")
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    rec_rows = []
    for s in STY:
        series = []
        for seed in sorted(d[d.system == s].seed.unique()):
            p = run_dir("mobility", s, int(seed)) / "requests.csv.gz"
            if not p.exists():
                continue
            q = pd.read_csv(p, usecols=["req_index", "arrival_s", "latency_ms"]).sort_values("req_index")
            t_shift = q.loc[q.req_index >= len(q) // 2, "arrival_s"].min()
            q["tb"] = np.floor((q.arrival_s - t_shift) / 0.1).astype(int)
            ser = q.groupby("tb").latency_ms.quantile(0.95)
            series.append(ser)
            pre = ser[(ser.index < 0) & (ser.index >= -10)].mean()
            post = ser[ser.index >= 0]
            ok = post[post <= 1.10 * pre]
            rec = float(ok.index.min() * 0.1) if not ok.empty else float("nan")
            rec_rows.append(dict(system=s, seed=seed, pre_p95=pre, peak_post=post.iloc[:10].max(), recovery_s=rec,
                                 post_p95=post[post.index >= 5].mean()))
        if series:
            m = pd.concat(series, axis=1).mean(axis=1)
            m = m[(m.index >= -15) & (m.index <= 20)]
            ax.plot(m.index * 0.1, m.values, color=STY[s]["color"], ls=STY[s]["ls"], label=s)
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("Time relative to migration (s)")
    ax.set_ylabel("P95 latency (ms), 100 ms bins")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "e6_mobility.pdf")
    plt.close(fig)
    rr = pd.DataFrame(rec_rows)
    a = agg(rr, ["system"], ["pre_p95", "peak_post", "post_p95", "recovery_s"])
    OUT.append(md_table(a[["system", "n", "pre_p95", "peak_post", "post_p95", "recovery_s", "recovery_s_ci"]]))
    agg_main = agg(d, ["system"], ["lat_p95", "cross_zone_frac", "cold_frac"])
    OUT.append(md_table(agg_main[["system", "lat_p95", "cross_zone_frac", "cold_frac"]]))


def hops_and_convergence() -> None:
    d = R[R.group == "converge"]
    if d.empty:
        return
    sec("E7. Path convergence and hop bound (N=1000, 8 zones)")
    rows = []
    for _, r in d.iterrows():
        rd = run_dir("converge", r.label, int(r.seed))
        p = rd / "paths.csv.gz"
        q = pd.read_csv(rd / "requests.csv.gz", usecols=["route_hops", "cross_zone_hops", "exec_dist"])
        hb = math.ceil(math.log(1000, 16))
        viol = float((q.route_hops > hb + q.cross_zone_hops).mean())
        conv = float("nan")
        nex = 0
        if p.exists():
            # Convergence per (zone, destination root): do all requests for the same root leave
            # the zone through one node? Keys carry a small per-request jitter, so group by root.
            x = pd.read_csv(p).merge(pd.read_csv(rd / "requests.csv.gz", usecols=["req_id", "anchor"]), on="req_id")
            x = x.drop_duplicates(["req_id", "zone"])
            x = x[x.deliver == 0]
            cnt = x.groupby(["zone", "anchor"]).size()
            g = x.groupby(["zone", "anchor"]).exit_node.nunique()[cnt >= 2]
            conv = float((g == 1).mean()) if len(g) else float("nan")
            nex = int(len(g))
        rows.append(dict(config=r.label, seed=r.seed, convergence=conv, groups=nex, hops_mean=q.route_hops.mean(),
                         hops_max=q.route_hops.max(), hop_bound_viol=viol, exec_at_root=(q.exec_dist == 0).mean(),
                         exec_within1=(q.exec_dist <= 1).mean()))
    t = pd.DataFrame(rows)
    a = t.groupby("config").agg(["mean"]).droplevel(1, axis=1).reset_index()
    OUT.append(md_table(a.drop(columns=["seed"])))
    OUT.append(f"\nHop bound used: ceil(log_16 N) + L_r with N=1000 -> {math.ceil(math.log(1000,16))} + per-request zone crossings.")


def size_and_bound() -> None:
    d = R[R.group == "size"]
    if d.empty:
        return
    sec("E8. Overlay size: hops and the revised latency bound (EkkoFlex), 5 seeds")
    rows = []
    for _, r in d.iterrows():
        rd = run_dir("size", r.label, int(r.seed))
        cfg = json.loads((rd / "config.json").read_text())
        q = pd.read_csv(rd / "requests.csv.gz", usecols=["route_hops", "cross_zone_hops", "latency_ms", "cold_start"])
        n = int(r.N)
        hb = math.ceil(math.log(n, 16))
        L = int(q.cross_zone_hops.max())
        H = hb + L
        W = float(r.node_wait_mean_max_ms)
        Dintra = float(r.hop_lat_intra_max_ms)
        Cmax = float(r.hop_lat_inter_max_ms) if r.hop_lat_inter_max_ms > 0 else cfg["inter_zone_rtt_ms"]
        pcold = float(q.cold_start.mean())
        Smax = cfg["cold_start_ms"]
        svc = cfg["service_mean_ms"]
        fwd = cfg.get("forward_service_mean_ms") or 0.0
        # Revised bound + dispatch hop to the execution node + service terms (see response letter).
        bound = (H + 1) * W + (H - L + 1) * Dintra + L * Cmax + pcold * Smax + svc + H * fwd
        rows.append(dict(system=r.system, N=n, hops_mean=q.route_hops.mean(), hops_max=int(q.route_hops.max()),
                         hop_bound=H, viol=float((q.route_hops > hb + q.cross_zone_hops).mean()),
                         lat_mean=q.latency_ms.mean(), lat_p95=q.latency_ms.quantile(0.95), bound=bound, Wmax=W,
                         W_avg=float(r.node_wait_mean_avg_ms)))
    t = pd.DataFrame(rows)
    a = t.groupby(["system", "N"]).mean(numeric_only=True).reset_index()
    a["bound_over_mean"] = a.bound / a.lat_mean
    OUT.append(md_table(a))
    ef = a[a.system == "EkkoFlex"].sort_values("N")
    if not ef.empty:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        ax[0].plot(ef.N, ef.lat_mean, marker="o", label="Measured mean", color="#6A3D9A")
        ax[0].plot(ef.N, ef.lat_p95, marker="^", label="Measured P95", color="#6A3D9A", ls="--")
        ax[0].plot(ef.N, ef.bound, marker="s", label="Revised bound (Thm. 1)", color="#d62728")
        ax[0].set_xscale("log")
        ax[0].set_yscale("log")
        ax[0].set_xlabel("Number of nodes N")
        ax[0].set_ylabel("Latency (ms)")
        ax[0].legend(frameon=False, fontsize=9)
        for s in ["Ekko", "EkkoFlex"]:
            x = a[a.system == s].sort_values("N")
            ax[1].plot(x.N, x.hops_mean, marker=STY[s]["marker"], color=STY[s]["color"], ls=STY[s]["ls"], label=f"{s} mean hops")
        x = a[a.system == "EkkoFlex"].sort_values("N")
        ax[1].plot(x.N, [math.ceil(math.log(n, 16)) for n in x.N], color="k", ls=":", label=r"$\lceil\log_{16}N\rceil$")
        ax[1].set_xscale("log")
        ax[1].set_xlabel("Number of nodes N")
        ax[1].set_ylabel("Routing hops")
        ax[1].legend(frameon=False, fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "e8_bound_and_hops.pdf")
        plt.close(fig)


def conflicts() -> None:
    p = ROOT / "conflict_results.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    sec("E9. Placement conflicts among concurrent shadow schedulers (3 seeds)")
    a = d.groupby(["admission_control", "n_schedulers", "target_util"]).mean(numeric_only=True).reset_index()
    OUT.append(md_table(a[["admission_control", "n_schedulers", "target_util", "util_mean", "reject_rate", "overcommit_rate",
                           "conflicted_frac", "retries_mean_conflicted", "added_ms_per_placement", "sched_ms_mean"]], ".3f"))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for s, c in zip([10, 50, 200], ["#1f77b4", "#ff7f0e", "#2ca02c"]):
        x = a[(a.admission_control) & (a.n_schedulers == s)].sort_values("target_util")
        y = a[(~a.admission_control) & (a.n_schedulers == s)].sort_values("target_util")
        ax[0].plot(x.util_mean, 100 * x.reject_rate, marker="o", color=c, label=f"{s} schedulers (admission)")
        ax[0].plot(y.util_mean, 100 * y.overcommit_rate, marker="x", color=c, ls="--", label=f"{s} schedulers (no admission)")
        ax[1].plot(x.util_mean, x.added_ms_per_placement, marker="o", color=c, label=f"{s} schedulers")
    ax[0].set_xlabel("Cluster utilization")
    ax[0].set_ylabel("Rejected / over-committed PLACE (%)")
    ax[1].set_xlabel("Cluster utilization")
    ax[1].set_ylabel("Added scheduling time (ms/func)")
    ax[0].legend(frameon=False, fontsize=7)
    ax[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "e9_conflicts.pdf")
    plt.close(fig)


def azure() -> None:
    d = R[R.group == "az_main"]
    if d.empty:
        return
    meta = json.loads(Path("data/azure2019/trace_meta.json").read_text())
    sec("A1. Azure Functions 2019 trace replay (10k req/s, 10 seeds)")
    OUT.append(f"Trace: {meta['source']}, minutes {meta['window_start_minute']}-{meta['window_start_minute']+meta['window_minutes']-1}, "
               f"top {meta['top_funcs']} functions ({100*meta['top_funcs_share']:.1f}% of invocations), 1 min -> {meta['slot_s']*1000:.0f} ms.\n")
    ms = ["queue_p90", "queue_p99", "queue_mean", "lat_mean", "lat_p95", "lat_p99", "cold_frac", "slo_viol"]
    a = agg(d, ["system"], ms)
    OUT.append(md_table(a[["system", "n"] + ms]))
    x = a.set_index("system")
    for s in ["Ekko", "Greedy", "Po2-Hop"]:
        if s in x.index:
            for m in ["queue_p90", "lat_p95"]:
                OUT.append(f"- EkkoFlex vs {s} {m}: {100*(1-x.loc['EkkoFlex', m]/x.loc[s, m]):+.1f}% (positive = EkkoFlex better)")
    for grp, xcol, title in [("az_load", "rate", "A2. Azure load sweep (P95 latency, ms; 5 seeds)"),
                             ("az_stale", "stale", "A3. Azure + queue-state update period (P95 latency, ms; 5 seeds)"),
                             ("az_noise", "noise", "A4. Azure + i.i.d. noise (P95 latency, ms; 5 seeds)")]:
        e = R[R.group == grp]
        if grp == "az_load":
            e = pd.concat([e, d[d.seed < 5]], ignore_index=True)
        if e.empty:
            continue
        sec(title)
        b = agg(e, [xcol, "system"], ["lat_p95", "queue_mean"])
        OUT.append(md_table(b.pivot(index=xcol, columns="system", values="lat_p95").reset_index(), ".1f"))
        OUT.append("\nMean queue wait (ms):\n")
        OUT.append(md_table(b.pivot(index=xcol, columns="system", values="queue_mean").reset_index(), ".1f"))
    e = R[R.group == "az_ablation"]
    if not e.empty:
        sec("A5. Azure ablation (EkkoFlex, 5 seeds)")
        b = agg(e, ["variant"], ["queue_p90", "lat_p95", "cold_frac"])
        OUT.append(md_table(b))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for s in STY:
        vals = []
        for seed in sorted(d[d.system == s].seed.unique()):
            p = run_dir("az_main", s, int(seed)) / "requests.csv.gz"
            if p.exists():
                q = pd.read_csv(p, usecols=["queue_ms", "fwd_queue_ms"])
                vals.append((q.queue_ms + q.fwd_queue_ms).to_numpy())
        if vals:
            v = np.sort(np.concatenate(vals))
            ax[0].plot(np.maximum(v, 0.1), np.linspace(0, 1, v.size), color=STY[s]["color"], ls=STY[s]["ls"], label=s)
    ax[0].set_xscale("log"); ax[0].set_xlabel("Queue wait time (ms)"); ax[0].set_ylabel("CDF")
    ax[0].set_title("(a) Azure trace, 10k req/s", fontsize=11); ax[0].legend(frameon=False, fontsize=9)
    e = R[R.group == "az_stale"]
    if not e.empty:
        b = agg(e, ["stale", "system"], ["lat_p95"])
        for s in ["Greedy", "Po2-Hop", "EkkoFlex"]:
            y = b[b.system == s].sort_values("stale")
            ax[1].errorbar(y.stale, y.lat_p95, yerr=y.lat_p95_ci, color=STY[s]["color"], ls=STY[s]["ls"], marker=STY[s]["marker"], label=s, capsize=3)
        ax[1].set_xlabel("Queue-state update period (ms)"); ax[1].set_ylabel("P95 latency (ms)")
        ax[1].set_title("(b) Azure trace + staleness", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "a1_azure.pdf"); plt.close(fig)


if __name__ == "__main__":
    for f in [main_comparison, load_sweep, ablation, sensitivity, staleness, noise, scale_noise, mobility,
              hops_and_convergence, size_and_bound, conflicts, azure]:
        try:
            f()
        except Exception as e:  # keep going; report the failure in the summary
            import traceback
            OUT.append(f"\n**{f.__name__} failed:** `{e}`\n")
            traceback.print_exc()
    (ROOT / "summary.md").write_text("# TPDS revision: simulator results\n" + "\n".join(OUT) + "\n")
    print("\n".join(OUT))
