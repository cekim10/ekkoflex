#!/usr/bin/env python3
"""Revision figures redrawn in the style of the original Ekko/EkkoFlex figures.

Style source: ~/Desktop/projects/ekko-eval/evalA.py (Figs. 12, 13, 23, 24 of the manuscript):
one panel per file, 5.83 x 3.22 in, Times New Roman, tick and axis labels 23 pt, legend 18 pt
without frame, spines and ticks 1 pt, ticks pointing inward, lines 1.5 pt with hollow markers,
EkkoFlex in #7D31DA (solid), baselines in black (dashed), orange #FF7F00 (dash-dot), and red
#E31A1B; confidence bands with alpha 0.2; heatmaps use the white-orange-purple map of Fig. 11.

Reads data/revision/results.csv and the per-run request logs; writes data/revision/figs_ekko/*.pdf.
Run from ekkoflex_sim/:  ../venv/bin/python scripts/plot_revision_ekkostyle.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from scipy import stats

ROOT = Path("data/revision")
OUT = ROOT / "figs_ekko"
OUT.mkdir(parents=True, exist_ok=True)
R = pd.read_csv(ROOT / "results.csv")
if "error" in R.columns:
    R = R[R["error"].isna()]

# ------------------------------------------------------------------ style
FIGSIZE = (5.83, 3.22)
FS_LABEL, FS_TICK, FS_LEG = 23, 23, 18
LW, MS = 1.5, 6
mpl.rcParams.update({
    "font.size": 27, "font.family": "Times New Roman", "mathtext.fontset": "cm",
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
STY = {
    "EkkoFlex": dict(color="#7D31DA", ls="solid", marker="x"),
    "Ekko": dict(color="black", ls="dashed", marker="s"),
    "Greedy": dict(color="#FF7F00", ls="dashdot", marker="o"),
    "Po2-Hop": dict(color="#E31A1B", ls="dotted", marker="^"),
}
ORDER = ["EkkoFlex", "Ekko", "Greedy", "Po2-Hop"]
HEAT_CMAP = LinearSegmentedColormap.from_list("ekko", ["#FFFFFF", "#FF7F00", "#7D31DA"])


def new_ax():
    fig, ax = plt.subplots()
    fig.set_size_inches(*FIGSIZE)
    for s in ("left", "bottom", "top", "right"):
        ax.spines[s].set_linewidth(1)
    ax.tick_params(axis="y", direction="in", width=1, pad=5, length=5, labelsize=FS_TICK)
    ax.tick_params(axis="x", direction="in", width=1, pad=7, length=5, labelsize=FS_TICK)
    ax.tick_params(which="minor", direction="in", width=0.8, length=3)
    return fig, ax


def labels(ax, x, y):
    ax.set_xlabel(x, labelpad=5, fontsize=FS_LABEL)
    ax.set_ylabel(y, labelpad=10, fontsize=FS_LABEL)


def legend(ax, loc="best", ncol=1, **kw):
    leg = ax.legend(loc=loc, ncol=ncol, prop={"size": FS_LEG, "family": "Times New Roman"}, frameon=False,
                    labelspacing=0.3, handlelength=1.6, columnspacing=0.7, handletextpad=0.3, **kw)
    return leg


def line(ax, x, y, s, label=None, ci=None):
    st = STY[s]
    ax.plot(x, y, lw=LW, color=st["color"], ls=st["ls"], marker=st["marker"], markersize=MS,
            markerfacecolor="none", label=label or s)
    if ci is not None:
        ax.fill_between(x, np.asarray(y) - ci, np.asarray(y) + ci, color=st["color"], alpha=0.2, lw=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("saved", name)


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return 0.0 if x.size < 2 else float(stats.t.ppf(0.975, x.size - 1) * x.std(ddof=1) / math.sqrt(x.size))


def agg(df, by, metrics):
    rows = []
    for key, g in df.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for m in metrics:
            row[m] = g[m].mean()
            row[m + "_ci"] = ci95(g[m].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def run_dir(group, label, seed):
    return ROOT / "runs" / group / label.replace(" ", "_").replace("/", "_") / f"seed{seed}"


def pooled_queue(group, label_fn, systems, d):
    out = {}
    for s in systems:
        vals = []
        for seed in sorted(d[d.system == s].seed.unique()):
            p = run_dir(group, label_fn(s), int(seed)) / "requests.csv.gz"
            if p.exists():
                q = pd.read_csv(p, usecols=["queue_ms", "fwd_queue_ms"])
                vals.append((q.queue_ms + q.fwd_queue_ms).to_numpy())
        if vals:
            out[s] = np.sort(np.concatenate(vals))
    return out


def cdf_plot(vals, name):
    fig, ax = new_ax()
    for s in ORDER:
        if s in vals:
            v = vals[s]
            idx = np.linspace(0, v.size - 1, 2000).astype(int)  # thin for vector output
            ax.plot(np.maximum(v[idx], 0.1), np.linspace(0, 1, idx.size), lw=LW, color=STY[s]["color"],
                    ls=STY[s]["ls"], label=s)
    ax.set_xscale("log")
    ax.set_xlim(0.1, 2e4)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks([0.1, 1, 10, 100, 1000, 10000])
    ax.set_xticklabels(["0.1", "1", "10", "100", "1k", "10k"])
    labels(ax, "Queue Wait Time (ms)", "Cumulative Frequency")
    legend(ax, loc="lower right")
    save(fig, name)


# ------------------------------------------------------------------ figures
def main_cdfs():
    d = R[R.group == "main"]
    for wl in ["skewed", "balanced"]:
        dd = d[d.workload == wl]
        cdf_plot(pooled_queue("main", lambda s: f"{s}|{wl}", ORDER, dd), f"queue_cdf_{wl}")
    d = R[R.group == "az_main"]
    cdf_plot(pooled_queue("az_main", lambda s: s, ORDER, d), "queue_cdf_azure")


def load_sweep():
    d = R[R.group == "load"]
    m = R[(R.group == "main") & (R.workload == "skewed")].copy()
    m["rate"] = 20000.0
    d = pd.concat([d, m[m.seed < 5]], ignore_index=True)
    a = agg(d, ["rate", "system"], ["lat_p95"])
    fig, ax = new_ax()
    for s in ORDER:
        x = a[a.system == s].sort_values("rate")
        line(ax, x.rate / 1000, x.lat_p95, s, ci=x.lat_p95_ci)
    ax.set_yscale("log")
    ax.set_xticks([10, 15, 20, 25, 30])
    labels(ax, "Arrival Rate (k req/s)", "P95 Latency (ms)")
    legend(ax, loc="center right", bbox_to_anchor=(1.0, 0.55))
    save(fig, "load_sweep")


def staleness():
    for grp, tag in [("stale", "synthetic"), ("az_stale", "azure")]:
        d = R[R.group == grp]
        a = agg(d, ["stale", "system"], ["lat_p95", "queue_mean"])
        mets = [("lat_p95", "P95 Latency (ms)")] + ([("queue_mean", "Mean Queue (ms)")] if tag == "synthetic" else [])
        for m, lab in mets:
            fig, ax = new_ax()
            for s in ["EkkoFlex", "Greedy", "Po2-Hop"]:
                x = a[a.system == s].sort_values("stale")
                line(ax, x.stale, x[m], s, ci=x[m + "_ci"])
            ax.set_xticks([0, 50, 100, 150, 200])
            labels(ax, "Update Period T (ms)", lab)
            legend(ax, loc="upper left")
            save(fig, f"stale_{tag}_{m}")


def paired(d, metric):
    rows = []
    for s, g in d.groupby("system"):
        base = g[g.noise == 0].set_index("seed")[metric]
        for x, h in g.groupby("noise"):
            v = h.set_index("seed")[metric]
            c = base.index.intersection(v.index)
            diff = (v.loc[c] - base.loc[c]).to_numpy()
            rows.append(dict(system=s, x=x, delta=diff.mean(), ci=ci95(diff)))
    return pd.DataFrame(rows)


def noise():
    d = R[R.group == "noise"]
    for m, lab in [("queue_mean", r"$\Delta$ Mean Queue (ms)"), ("lat_mean", r"$\Delta$ Mean Latency (ms)"),
                   ("lat_p95", r"$\Delta$ P95 Latency (ms)")]:
        p = paired(d, m)
        fig, ax = new_ax()
        for s in ["EkkoFlex", "Greedy", "Po2-Hop"]:
            x = p[p.system == s].sort_values("x")
            line(ax, x.x, x.delta, s, ci=x.ci)
        ax.axhline(0, color="black", lw=1, ls=(0, (1, 1)))
        ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
        labels(ax, r"Noise Level $\alpha$", lab)
        legend(ax, loc="upper left")
        save(fig, f"noise_{m}")


def weights():
    d = R[R.group == "sens"]
    a = agg(d, ["param", "value"], ["lat_p95", "cross_zone_frac", "cold_frac", "hops_mean"])
    sty = {"lam_c": ("Greedy", r"$\lambda_c$"), "lam_s": ("EkkoFlex", r"$\lambda_s$"), "lam_p": ("Ekko", r"$\lambda_p$")}
    for m, lab in [("lat_p95", "P95 Latency (ms)"), ("cold_frac", "Cold-start Fraction"), ("hops_mean", "Mean Hops")]:
        fig, ax = new_ax()
        for p, (s, nm) in sty.items():
            x = a[a.param == p].sort_values("value")
            xv = np.where(x.value == 0, 0.125, x.value)
            line(ax, xv, x[m], s, label=nm, ci=x[m + "_ci"])
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.125, 0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["0", ".25", ".5", "1", "2", "4"])
        ax.minorticks_off()
        labels(ax, "Weight Value", lab)
        legend(ax, loc="best")
        save(fig, f"weights_{m}")


def bound_and_hops():
    d = R[R.group == "size"]
    rows = []
    for _, r in d.iterrows():
        rd = run_dir("size", r.label, int(r.seed))
        cfg = json.loads((rd / "config.json").read_text())
        q = pd.read_csv(rd / "requests.csv.gz", usecols=["route_hops", "cross_zone_hops", "latency_ms", "cold_start"])
        n = int(r.N)
        hb = math.ceil(math.log(n, 16))
        L = int(q.cross_zone_hops.max())
        H = hb + L
        Cmax = float(r.hop_lat_inter_max_ms) if r.hop_lat_inter_max_ms > 0 else cfg["inter_zone_rtt_ms"]
        bound = ((H + 1) * float(r.node_wait_mean_max_ms) + (H - L + 1) * float(r.hop_lat_intra_max_ms) + L * Cmax
                 + float(q.cold_start.mean()) * cfg["cold_start_ms"] + cfg["service_mean_ms"]
                 + H * (cfg.get("forward_service_mean_ms") or 0.0))
        rows.append(dict(system=r.system, N=n, hops=q.route_hops.mean(), mean=q.latency_ms.mean(),
                         p95=q.latency_ms.quantile(0.95), bound=bound))
    a = pd.DataFrame(rows).groupby(["system", "N"]).mean(numeric_only=True).reset_index()
    ef = a[a.system == "EkkoFlex"].sort_values("N")
    fig, ax = new_ax()
    ax.plot(ef.N, ef.bound, lw=LW, color="#E31A1B", ls="dashdot", marker="^", ms=MS, mfc="none", label="Bound (Thm. 1)")
    ax.plot(ef.N, ef.p95, lw=LW, color="black", ls="dashed", marker="s", ms=MS, mfc="none", label="Measured P95")
    ax.plot(ef.N, ef["mean"], lw=LW, color="#7D31DA", ls="solid", marker="x", ms=MS, mfc="none", label="Measured mean")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([250, 1000, 4000])
    ax.set_xticklabels(["250", "1000", "4000"])
    ax.minorticks_off()
    labels(ax, "Number of Nodes N", "Latency (ms)")
    legend(ax, loc="upper left")
    save(fig, "latency_bound")
    fig, ax = new_ax()
    for s in ["EkkoFlex", "Ekko"]:
        x = a[a.system == s].sort_values("N")
        line(ax, x.N, x.hops, s)
    ax.plot(ef.N, [math.ceil(math.log(n, 16)) for n in ef.N], lw=LW, color="#FF7F00", ls="dashdot",
            label=r"$\lceil\log_{16}N\rceil$")
    ax.set_xscale("log")
    ax.set_xticks([250, 1000, 4000])
    ax.set_xticklabels(["250", "1000", "4000"])
    ax.minorticks_off()
    labels(ax, "Number of Nodes N", "Mean Routing Hops")
    legend(ax, loc="upper left")
    save(fig, "hops")


def conflicts():
    d = pd.read_csv(ROOT / "conflict_results.csv")
    a = d.groupby(["admission_control", "n_schedulers", "target_util"]).mean(numeric_only=True).reset_index()
    s = 50
    x = a[(a.admission_control) & (a.n_schedulers == s)].sort_values("target_util")
    y = a[(~a.admission_control) & (a.n_schedulers == s)].sort_values("target_util")
    fig, ax = new_ax()
    line(ax, 100 * x.util_mean, 100 * x.reject_rate, "EkkoFlex", label="Rejected (admission)")
    line(ax, 100 * y.util_mean, 100 * y.overcommit_rate, "Ekko", label="Over-committed (none)")
    labels(ax, "Cluster Utilization (%)", "PLACE (%)")
    legend(ax, loc="upper left")
    save(fig, "conflict_rate")
    fig, ax = new_ax()
    for n, st in zip([10, 50, 200], ["Greedy", "EkkoFlex", "Ekko"]):
        z = a[(a.admission_control) & (a.n_schedulers == n)].sort_values("target_util")
        line(ax, 100 * z.util_mean, z.added_ms_per_placement, st, label=f"{n} schedulers")
    labels(ax, "Cluster Utilization (%)", "Added (ms/func)")
    legend(ax, loc="upper left")
    save(fig, "conflict_time")


def mobility():
    d = R[R.group == "mobility"]
    fig, ax = new_ax()
    for s in ["EkkoFlex", "Greedy", "Po2-Hop"]:
        series = []
        for seed in sorted(d[d.system == s].seed.unique()):
            p = run_dir("mobility", s, int(seed)) / "requests.csv.gz"
            if not p.exists():
                continue
            q = pd.read_csv(p, usecols=["req_index", "arrival_s", "latency_ms"]).sort_values("req_index")
            t0 = q.loc[q.req_index >= len(q) // 2, "arrival_s"].min()
            q["tb"] = np.floor((q.arrival_s - t0) / 0.1).astype(int)
            series.append(q.groupby("tb").latency_ms.quantile(0.95))
        m = pd.concat(series, axis=1).mean(axis=1)
        m = m[(m.index >= -15) & (m.index <= 20)]
        ax.plot(m.index * 0.1, m.values, lw=LW, color=STY[s]["color"], ls=STY[s]["ls"], label=s)
    ax.axvline(0, color="black", lw=1, ls=(0, (1, 1)))
    labels(ax, "Time from Migration (s)", "P95 Latency (ms)")
    ax.set_ylim(0, 500)
    legend(ax, loc="upper right", ncol=3)
    save(fig, "mobility")


def heatmaps(seed=0, blocks=50):
    mats = {}
    for s in ["Ekko", "Greedy", "Po2-Hop", "EkkoFlex"]:
        rd = run_dir("main", f"{s}|skewed", seed)
        cfg = json.loads((rd / "config.json").read_text())
        q = pd.read_csv(rd / "requests.csv.gz", usecols=["req_index", "exec_node"]).dropna().sort_values("req_index")
        seq = q.exec_node.to_numpy(int)
        n, z = int(cfg["n_nodes"]), int(cfg["n_zones"])
        w = int(np.ceil(seq.size / blocks))
        mat = np.zeros((n, blocks))
        np.add.at(mat, (seq, np.arange(seq.size) // w), 1.0)
        order = np.lexsort((np.arange(n), np.arange(n) % z))
        mats[s] = (mat[order], n, z)
    vmax = max(m.max() for m, _, _ in mats.values())
    norm = PowerNorm(gamma=0.5, vmin=0, vmax=vmax)
    for s, (mat, n, z) in mats.items():
        fig, ax = new_ax()
        img = ax.imshow(mat, origin="lower", aspect="auto", interpolation="nearest", cmap=HEAT_CMAP, norm=norm)
        per = n // z
        for k in range(1, z):
            ax.axhline(k * per - 0.5, color="black", lw=0.6, ls=(0, (2, 2)))
        ax.set_yticks([(k + 0.5) * per for k in range(z)])
        ax.set_yticklabels([str(k) for k in range(z)])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0, 10, 20, 30, 40])
        labels(ax, "Time Block", "Zone")
        cb = fig.colorbar(img, ax=ax, pad=0.02)
        cb.set_label("Executions", fontsize=FS_LABEL)
        cb.ax.tick_params(labelsize=FS_TICK - 4, direction="in")
        cb.outline.set_linewidth(1)
        save(fig, f"heatmap_{s.replace('-', '').lower()}")


if __name__ == "__main__":
    for f in [main_cdfs, load_sweep, staleness, noise, weights, bound_and_hops, conflicts, mobility, heatmaps]:
        f()
