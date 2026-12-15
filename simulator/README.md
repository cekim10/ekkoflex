# EkkoFlex simulator

A self-contained discrete-event simulator (Python 3.10+, NumPy/pandas/SciPy/matplotlib).

## Model

* **Overlay** (`ekkoflex/prefix_overlay.py`, `topology.py`): Pastry-style prefix routing (base 16, three entries per routing-table slot, leaf set, neighborhood set) over nodes partitioned into zones; 5 ms one-way latency within a zone and 50 ms across zones.
* **Nodes** (`sim.py`): FIFO server per node with lognormal service times (mean 8 ms), a per-hop forwarding cost, and an LRU image cache (a miss adds a cold start).
* **Policies** (`policies.py`), differing only in the selection step over the same progress-preserving, boundary-respecting candidates:
  * `Ekko`: identifier-progress routing, execution at the key's root node;
  * `Greedy`: argmin of the cost function at every decision;
  * `Po2-Hop`: the shorter observed queue of two sampled candidates;
  * `EkkoFlex`: Algorithm 2 (exponential weights mixed with a softmax over the current costs).
* **Imperfect monitoring**: `metric_staleness_ms` (queue states refreshed once per update period) and `metric_noise_frac` (multiplicative Gaussian noise).
* **Placement conflicts** (`conflict_sim.py`): concurrent shadow schedulers placing applications with keychain scheduling on workers with admission control.

## Running the experiments

All experiments are defined in `scripts/run_revision_campaign.py` as named groups:

| Group | Experiment |
|---|---|
| `main` | Ekko, Greedy, Po2-Hop, EkkoFlex under skewed and balanced workloads (1,000 nodes, 8 zones, 20,000 req/s, 10 seeds) |
| `load` | arrival-rate sweep |
| `ablation` | contribution of each term of the cost function |
| `sens`, `sens_sel` | cost weights; selection parameters (tau, kappa) |
| `stale`, `stale_sel` | update period of the queue states |
| `noise`, `noise_stale`, `scale_noise` | monitoring noise (also combined with staleness, and at 4,000 nodes) |
| `mobility` | ingress-zone migration |
| `converge` | convergence of the selection distribution |
| `size` | system size (latency bound vs. measurement, hop counts) |
| `az_main`, `az_load`, `az_ablation`, `az_stale`, `az_noise` | Azure Functions trace replay |

```bash
pip install -e .
PYTHONPATH=.:scripts python scripts/run_revision_campaign.py main stale   # selected groups
PYTHONPATH=.:scripts python scripts/run_revision_campaign.py              # everything (~1,250 runs)
PYTHONPATH=.:scripts python scripts/run_conflict_sweep.py                 # placement conflicts
```

Runs are executed in parallel (one process per core) and written to `data/revision/runs/<group>/<label>/seed<k>/`; one row per run is appended to `data/revision/results.csv`. A finished run is skipped when the campaign is restarted. A single run takes about 10-60 s.

**Azure trace.** Download the Azure Functions 2019 dataset (`azurefunctions-dataset2019.tar.xz`, from [Azure/AzurePublicDataset](https://github.com/Azure/AzurePublicDataset)), extract the day-1 files `invocations_per_function_md.anon.d01.csv` and `function_durations_percentiles.anon.d01.csv` into `data/azure2019/`, and run

```bash
python scripts/build_azure_trace.py     # writes data/azure2019/trace_<rate>.csv
```

## Figures and summary

```bash
python scripts/analyze_revision.py          # data/revision/summary.md (all reported numbers)
python scripts/plot_revision_ekkostyle.py   # data/revision/figs_ekko/*.pdf
```

To redraw the figures from the stored results without rerunning, copy `../results/simulation/*.csv` into `data/revision/`. Figures that need per-request logs (CDFs, heatmaps, hop counts) require the corresponding runs.
