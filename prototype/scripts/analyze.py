"""Summarize EkkoFlex prototype runs. usage: analyze.py <outDir> [<outDir> ...] [--warm 5]"""
import sys, glob, os
import pandas as pd

warm = 5.0
argv = sys.argv[1:]
if "--warm" in argv:
    k = argv.index("--warm"); warm = float(argv[k + 1]); del argv[k:k + 2]
args = [a for a in argv if not a.startswith("--")]
rows = []
for d in args:
    ov = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(d, "overhead*.csv"))])
    pol = ov.groupby("phase").first()[["policy", "tref_ms"]]
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(d, "zone*.csv"))])
    for ph, g in df.groupby("phase"):
        if pol.loc[ph, "policy"] == "WARMUP" or ("--skipFirst" in sys.argv and ph == 0): continue
        t0 = g.t_issue_ms.min()
        g = g[g.t_issue_ms >= t0 + warm * 1000]
        ok = g[g.ok == 1]
        o = ov[ov.phase == ph]
        secs = o.seconds.iloc[0]
        nodes = o.nodes.sum()
        rows.append(dict(run=os.path.basename(d.rstrip("/")), policy=pol.loc[ph, "policy"], tref=pol.loc[ph, "tref_ms"],
                         n=len(g), success=len(ok) / max(1, len(g)),
                         mean=ok.latency_ms.mean(), p50=ok.latency_ms.quantile(.5), p95=ok.latency_ms.quantile(.95),
                         p99=ok.latency_ms.quantile(.99),
                         q_p90=(ok.fwd_queue_ms + ok.exec_queue_ms).quantile(.9),
                         exq_p90=ok.exec_queue_ms.quantile(.9),
                         q_p99=(ok.fwd_queue_ms + ok.exec_queue_ms).quantile(.99),
                         transit_p95=(ok.latency_ms - ok.svc_ms - ok.fwd_queue_ms - ok.exec_queue_ms).quantile(.95),
                         hops=ok.hops.mean(), cross=ok.cross.mean(), cold=ok.cold.mean(), at_root=ok.at_root.mean(),
                         state_msgs_per_node_s=o.standalone_msgs.sum() / nodes / secs,
                         msgs_per_node_s=o.msgs_sent.sum() / nodes / secs))
r = pd.DataFrame(rows)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print(r.round(3).to_string(index=False))
if len(args) > 1 or r.duplicated(["policy", "tref"]).any():
    print("\nmean over runs")
    print(r.groupby(["tref", "policy"]).mean(numeric_only=True).round(3).to_string())
