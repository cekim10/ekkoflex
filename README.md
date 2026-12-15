# EkkoFlex: artifact

Code and data for the evaluation of **EkkoFlex**, a fully decentralized routing and scheduling system for serverless edge computing (IEEE TPDS, revised version).

| Directory | Contents |
|---|---|
| [`simulator/`](simulator) | Discrete-event simulator (Python). Implements the overlay, the cost function (Algorithm 1), the adaptive candidate selection (Algorithm 2), the Ekko, Greedy, and Po2-Hop baselines, queue-state staleness and monitoring noise, and the placement-conflict model. Contains every script needed to rerun the simulation experiments and redraw the figures. |
| [`prototype/`](prototype) | Queue-aware routing and placement on FreePastry 2.1 with real sockets (Java). Used for the 64-node prototype validation. |
| [`results/`](results) | The raw results behind the reported numbers: one row per simulation run (`simulation/results.csv`), the generated summary (`simulation/summary.md`), the conflict sweep, and the prototype runs. |

## Quick start

```bash
# Simulator (Python 3.10+)
cd simulator
python -m venv .venv && source .venv/bin/activate
pip install -e .
PYTHONPATH=.:scripts python scripts/run_revision_campaign.py main      # one experiment group
python scripts/plot_revision_ekkostyle.py                              # figures -> data/revision/figs_ekko/

# Prototype (JDK 17+)
cd ../prototype
./build.sh
scripts/run_local.sh 4 16 400 60 PO2:100,GREEDY:100,PO2:100,EKKOFLEX:100,EKKO:100 out 1 4
python3 scripts/analyze.py out --skipFirst --warm 15
```

See [`simulator/README.md`](simulator/README.md) and [`prototype/README.md`](prototype/README.md) for details.

## Reproducibility

Every simulation run is determined by its configuration and seed. Rerunning a job reproduces the stored row of `results/simulation/results.csv` exactly (e.g., `main`, `EkkoFlex|skewed`, seed 0: 95th percentile latency 169.733 ms). Prototype runs use real sockets and threads, so their numbers vary slightly between runs.

The Azure Functions trace is not redistributed here; `simulator/scripts/build_azure_trace.py` rebuilds the replayed trace from the public dataset.
