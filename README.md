# NF-MTAR Re-implementation: Neuro-Fuzzy Multi-Topology Adaptive Routing for Healthcare IoT

## Status (14 December 2026)

Evaluations after 18 November use new seeds (11+); seeds 1–10 are the development set (`E1_dev` in `runs.csv`).

| Milestone | State |
|---|---|
| M0–M4: config, physical network and V-SDN partition, IEEE 802.15.4 radio/MAC (AIFS calibrated), traffic trace, router (§5.9 edge cost, B1/B2 costs, two-stage paths) | done |
| M5: event-driven simulation core (`simulation.py`) and metrics (`metrics.py`, incl. QoS satisfaction and Φ) | done |
| M6: operating point calibration (PRR curve, 20 J initial energy, E1 load grid {0.25, 0.5, 1}); B1-plain / B1 / B2 at 3 loads × 5 seeds | done |
| M7: zero-order Sugeno fuzzy engine (750 rules), PyTorch equivalent, feature extraction, B3 strategy, paper-rule calibration report | done |
| M9: rank (§5.17), dynamic-root controller with periodic, traffic (§5.18-2: per-class sliding window + Poisson significance guard, z = 3) and root-health triggers, ε hysteresis (default ε = 0.2 since 18 Nov) and min_dwell; root-change log records the trigger type; B3 runs in the simulator | done |
| M12: paired statistics, figures, paper comparison (`experiments/analysis/make_all.py`) | done |
| Report and presentation PDFs | submitted 16 Nov (`report/report.pdf`, `presentation/presentation.pdf`, repo `aefc282`) |
| Development runs (seeds 1–10): E1_dev (B1, B2, B3, NF-MTAR × loads {0.25, 0.5}; `E1_dev_stats.csv`), E5-lite (`e5_lite.csv`), E9-lite and small λ sweep (`e9_lite.csv`, `e9_lambda.csv`), K9 ε sweep (`k9_eps.csv`) | done |
| Rich training data (§5.21–5.22): `data/e9_rich.npz`, 20 seeds × 3 loads × B1/B3, 2 J, 1800 s, x2 = radio busy ratio (`e9_data_summary.csv`); top-1 diagnosis (`top1_*.csv`) | done |
| Full E9 (§5.22–5.23, contribution K1): {none, zero_l2, anchored, anchored+cov} × λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} × 3 repeats, λ chosen per mode by validation regret (`e9_full_grid.csv`, `e9_full_selected.csv`, `e9_full_k1_cov_vs_anchored.csv`, `e9_pareto.png`, `e9_terms_x*.png`); NF-MTAR main model `results/models/nfmtar_main.json` (anchored+cov, λ = 1e-3), default in config | done |
| Lost-term measure (§5.23, 6th interpretability measure) and per input × term breakdown with the training-data share of each lost term (`e9_lost_terms.csv`, `e9_term_dominance.csv`) | done |
| K1 ablation anchored+cov+bounds (§5.24): end-term centers fixed at 0 and 1, interior centers ordered inside [0, 1]; same λ grid, 3 repeats, same data and selection rule (rows in the `e9_full_*` tables, `e9_full_k1_bounds_vs_cov.csv`); NF-MTAR main model unchanged | done |
| E1 official: 5 methods × loads {0.25, 0.5, 1} × seeds 11–40 (450 runs; `E1_stats.csv`, `e1_summary.csv`, `e1_nfmtar_comparison.csv`, E1 figures incl. CDF and percentiles, `paper_comparison.csv`) | done |
| E3: latency vs hop count from the E1 packet logs, seeds 11–15 (`e3_latency_by_hops.csv`, `e3_hop_slopes.csv`, `e3_latency_vs_hops.png`) | done |
| E5 full: root killed at t = 300 s, B1 / NF-MTAR / NF-MTAR-paper, load 0.5, seeds 11–40 (`e5_runs.csv`, `e5_summary.csv`, `e5_stats.csv`, `e5_timeline.csv`, `e5_root_failure.png`) | done |
| K3 input ablation: offline on the E9 test seeds and in the network, load 0.5 × seeds 11–20 (`k3_ablation.csv`, `k3_ablation_stats.csv`) | done |
| E9 network part (§5.20: best λ per mode in the network, 30 seeds) | **missing** |
| E8 lifetime, E2 scalability, E4 packet size | **missing** |
| P4 live demo script (fuzzy score + dominant rule, one-command root kill) | **missing** (fuzzy part: `experiments/demo/fuzzy_demo.py`) |


## Project Title

**Re-implementation and extension of NF-MTAR: a neuro-fuzzy multi-topology adaptive routing framework for QoS-aware healthcare IoT communications.**

Fuzzy Logic course term project. The original work is re-implemented in a purpose-built Python discrete-event simulator, compared against baseline routing strategies, and extended with an original contribution.

## Student Information

| | |
|---|---|
| Name | TODO |
| Student ID | TODO |
| Department | Computer Engineering, İstanbul University-Cerrahpaşa |
| Course | Fuzzy Logic (Bulanık Mantık) |
| Term | TODO |
| Instructor | TODO |

## Original Paper

M. Shabana Parveen and P. T. V. Bhuvaneswari, "A neuro-fuzzy multi-topology adaptive routing framework for QoS-aware healthcare IoT communications," *Scientific Reports*, vol. 16, art. 3330, 2026. doi: [10.1038/s41598-025-33235-9](https://doi.org/10.1038/s41598-025-33235-9)

The paper proposes NF-MTAR, which combines:

1. **V-SDN (virtual software-defined networking):** a central controller partitions one physical sensor network into three virtual topologies, Elliptical (critical traffic), Linear (regular traffic) and Random (non-critical traffic), each governed by its own QoS policy (paper Table 1).
2. **Neuro-fuzzy search engine:** nodes in each topology are scored with a 5-input fuzzy inference system, ranked, and the best node is selected as the topology root; the lowest-cost path is then used. Fuzzy parameters are tuned by backpropagation.

The authors used COOJA, MATLAB and OpenDaylight and did not release code or data. Exact numerical agreement is therefore not expected; trends and relative differences are compared.

## Problem Description

TODO: summarize the routing problem (heterogeneous healthcare traffic with different latency, reliability and energy requirements on a shared low-power IEEE 802.15.4 network), why a single-topology, single-metric protocol such as RPL is insufficient, and what NF-MTAR aims to improve (per-class throughput, latency, PDR, network lifetime).

## Method

The simulator is written from scratch in Python (no external network simulator). High-level closed loop, per topology, at each re-evaluation trigger:

1. **Measure:** feature vectors of all alive candidate nodes.
2. **Decide:** scoring engine, then rank, then root proposal.
3. **Apply:** the controller updates the root and the paths (with hysteresis).
4. **Forward:** traffic generation and multi-hop forwarding continue; energy, queues and losses are updated.
5. **Feed back:** metrics are collected.

All methods share the same network, traffic, radio and metric code; only the scoring/routing engine differs.

| Method | Scoring | Root | Path cost | Learning | V-SDN policy |
|---|---|---|---|---|---|
| B1-plain | none | static | hop count | no | no (single FIFO queue) |
| B1 (hop) | none | static | hop count | no | yes |
| B2 (energy) | none | static | ETX + depletion | no | yes |
| B3 (fuzzy, untrained) | fuzzy, expert parameters | dynamic | weighted | no | yes |
| NF-MTAR | fuzzy, trained | dynamic | weighted | yes | yes |

TODO: expand with the partitioning rule, the edge-cost formula, the rank formula and the root-switching rule once implemented.

## Fuzzy System Architecture

- **Type:** zero-order Takagi–Sugeno (weighted-average defuzzification).
- **Inputs (all normalized to [0, 1]):**

| Input | Meaning | Terms |
|---|---|---|
| x1 demand | traffic rate in the 2-hop neighborhood / topology total | 5 |
| x2 utilization | radio busy ratio: transmit + receive time in the last 10 s / 10 s | 5 |
| x3 depletion | 1 − remaining / initial energy | 5 |
| x4 link quality | mean PRR to in-topology neighbors | 2 |
| x5 connectivity | in-topology neighbor count / 15, clipped at 1 | 3 |

- **Membership functions:** Gaussian, μ(x) = exp(−((x − c)/σ)²), equally spaced centers, neighboring terms crossing at 0.5.
- **Rule base:** full grid, 5 × 5 × 5 × 2 × 3 = 750 rules; consequents initialized from an expert goodness function.
- **Inference:** product t-norm, weighted average of consequents, output normalized to [0, 1]; confidence = max rule firing / total firing.
- **Learning:** centers, widths and consequents are trained offline (SGD with momentum, anchored L2 regularization toward the expert initialization) against oracle labels; there is no separate neural network.

TODO: add an architecture figure and the trained-vs-untrained parameter comparison.

## Dataset

There is no public dataset. All data is synthetic and generated by the simulator:

- **Simulation scenarios** are fully defined by `configs/default.yaml` and a seed; every run is reproducible.
- **Training data** for the fuzzy engine is produced by `experiments/build_training_data.py`: network snapshots from baseline runs, labeled with an oracle score for every candidate root. The train/validation split is by seed.
- Generated files live in `data/` and are not committed (see `.gitignore`); the regeneration command is given under How to Run.

## Installation

```bash
git clone <repo-url>
cd nf-mtar
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Requirements

- Python 3.11 or newer
- Pinned dependencies in `requirements.txt`: numpy, networkx, scipy, pandas, matplotlib, pyyaml, torch (CPU build is sufficient), pyarrow (optional packet logs), pytest

## How to Run

All commands are run from the repository root. Every script prints its options with `--help`; every parameter not given on the command line comes from `configs/default.yaml` (single source of truth) and can be overridden with `--set key=value`.

### Tests

```bash
pytest                         # all unit tests (tests/)
pytest tests/test_stats.py -q  # statistics and analysis only
```

### Single run

One method × one seed; appends one row to `results/tables/runs.csv` and prints a per-class table.

```bash
python experiments/baseline/run.py --method B1 --seed 1 --duration 600 --load 1.0 --relay-mode strict \
    --experiment smoke [--packet-log] [--no-append] [--set key=value ...]
```

`--packet-log` also writes one row per packet to `results/packet_logs/<run_id>.parquet` (`.csv.gz` without pyarrow).

### Batch runs

Method × load × seed [× parameter grid], one process per core, resumable (runs whose `run_id` is already in the output CSV are skipped).

```bash
# E1 (official seeds 11-40; seeds 1-10 are the development set, labelled E1_dev in runs.csv); packet logs
# (csv.gz, ~250 MB, not in git) for seeds 11-15 only, used by the latency CDF and E3. ~75 min on 7 workers,
# ~0.3 GB peak working set (~0.6 GB commit) per run.
python experiments/run_batch.py --experiment E1 --methods B1-plain B1 B2 B3 NF-MTAR --loads 0.25 0.5 1 \
    --seeds $(seq 11 40) --duration 600 --relay-mode strict --workers 7 --packet-log-seeds 11 12 13 14 15
python experiments/run_batch.py --experiment m6_energy --methods B1 --loads 2.0 --n-seeds 5 \
    --grid energy.initial_J=5,10,20,50          # --dry-run lists the tasks without running them
```

Only one batch may write to a given runs CSV at a time (each append rewrites the file).

### Analysis

```bash
python experiments/analysis/make_all.py [--trained-model results/models/<run_id>.json]
```

reads `results/tables/runs.csv` (plus packet logs and auxiliary tables when present) and produces, skipping with a warning whatever is missing:

| Output | Script | Content |
|---|---|---|
| `results/tables/<experiment>_stats.csv` | `stats.py` | per experiment × load × class × metric: mean ± 95% CI; paired t-test, Wilcoxon signed-rank, d_z and 95% CI of the paired difference for every method pair; Friedman; Holm–Bonferroni; internal consistency checks (the run fails if t ≠ diff/SE, d_z ≠ t/√n, W or χ² out of range, ...) |
| `results/figures/*.png` (300 dpi) | `plots.py` | e1_throughput_by_class, e1_latency_by_class, e1_latency_percentiles, e1_latency_cdf, e3_latency_vs_hops, e2_scalability, e4_packet_size, e8_lifetime, e8_root_energy, e5_root_failure, training_curves, e9_pareto, e9_term_shapes |
| `results/tables/e1_summary.csv`, `e1_nfmtar_comparison.csv` | `e1_tables.py` | E1 per load × method × class mean ± 95% CI (PDR, latency, Φ); NF-MTAR − B3/B2/B1/B1-plain paired differences with Holm p and d_z |
| `results/tables/e3_hop_slopes.csv`, `e3_latency_by_hops.csv` | `e3_hops.py` | E3 from the E1 packet logs: latency per hop count and the ms/hop slope per load × method × class (pooled and per-seed mean ± 95% CI) |
| `results/tables/paper_comparison.csv` | `paper_comparison.py` | paper vs. our values, relative improvement (positive = NF-MTAR better), trend agreement |

The scripts can also be run on their own, e.g. `python experiments/analysis/stats.py --experiments E1 --holm-family cell`.
Holm family: by default all pairwise comparisons inside one (experiment, load, class, metric) cell; `--holm-family experiment` pools a whole experiment (more conservative).

`e5_timeline.csv` is produced by `experiments/e5_full.py` (below). TODO: producers for `e8_root_energy.csv` and `training_curves.csv` do not exist yet; the expected columns are documented in the docstrings of `experiments/analysis/plots.py`.

### Other scripts

```bash
# physical network and V-SDN partition for one seed
python experiments/analysis/plot_topology.py --seed 1            # -> results/figures/topology.png

# E0: connectivity analysis of the disjoint partition (uniform vs region placement, 30 seeds)
python experiments/analysis/e0_connectivity.py                   # -> results/tables/e0_connectivity*.csv, results/figures/e0_topology_uniform_vs_region.png

# MAC AIFS calibration: saturated three-sender sweep; writes the best AIFS pair to configs/default.yaml
python experiments/calibration/mac_aifs.py                       # -> results/tables/mac_aifs_calibration.csv (--no-write: table only)

# M6 operating point calibration: reads runs.csv rows made by run_batch.py and applies the §5.18a rules
python experiments/calibration/m6_operating_point.py energy|load [--write]   # -> results/tables/m6_calibration.csv
python experiments/calibration/m6_operating_point.py baselines               # -> results/tables/m6_baselines.csv
```

TODO: full-scale training (`experiments/train.py`, M8) and the proposed-method scripts (`experiments/proposed/`) are not implemented yet; `experiments/build_training_data.py` and `experiments/e9_lite.py` cover the small-scale E9-lite only.

### Fuzzy engine, B3 and the lite experiments

```bash
# fuzzy engine demo: scores, confidence and the dominant rule for example nodes and for a real network
python experiments/demo/fuzzy_demo.py [--seed 1] [--pruned]
python experiments/analysis/fuzzy_paper_rules.py                 # paper rules 1/47/98 vs our expert consequents

# B3 (expert fuzzy engine, dynamic root with rank + hysteresis) runs like any other method
python experiments/baseline/run.py --method B3 --seed 1 --load 0.25 --no-append
python experiments/analysis/m6_plots.py                          # -> b3_check.csv, m6_pdr_by_class.png, m6_latency_by_class.png

# E5-lite: kill every topology root at t = 300 s (B1 vs B3, load 0.25, 3 seeds)
python experiments/e5_lite.py                                    # -> results/tables/e5_lite.csv

# E9-lite (contribution K1, small scale): oracle-labelled snapshots, then training with anchored / zero_l2 / none
python experiments/build_training_data.py                        # -> data/e9_lite.npz (B1, load 0.5, seeds 1-6, K = 10 s)
python experiments/e9_lite.py                                    # -> results/tables/e9_lite.csv, results/figures/e9_lite_terms.png

# Rich training data (CLAUDE.md §5.21): 2 J, until end of life or 1800 s, loads {0.25, 0.5, 1}, B1 and B3,
# seeds 101-120 split 14/3/3 by seed; ~1.9M rows, ~30 min on 8 workers (data/ is not in git)
python experiments/build_training_data.py --seeds $(seq 101 120) --val-seeds 115 116 117 --test-seeds 118 119 120 \
    --loads 0.25 0.5 1 --methods B1 B3 --initial-energy 2 --duration 1800 --until-dead --workers 8 --out data/e9_rich.npz
python experiments/analysis/e9_data_summary.py                   # -> results/tables/e9_data_summary.csv (x1-x5, oracle)
python experiments/analysis/top1_diagnosis.py                    # -> results/tables/top1_*.csv (§5.21 top-1 diagnosis)
python experiments/e9_lambda.py --data data/e9_rich.npz --lams 1e-2 --tag rich   # E9-lite rerun on rich data

# Full E9 (CLAUDE.md §5.22): 49 trainings on a fixed 200k-row subsample, ~2.5 h on 5 workers (~0.7 GB RAM each)
python experiments/e9_full.py --workers 5                        # -> e9_full_*.csv, e9_pareto.png, e9_terms_x*.png,
                                                                 #    results/models/e9_full/*.json, nfmtar_main.json
python experiments/e9_full.py --from-csv                         # rebuild tables/figures from e9_full_reps.csv
                                                                 # (adds the lost-term count, §5.23, from the saved models)
```

### Official network experiments after E9 (seeds 11+, ε = 0.2, x2 = radio busy ratio, NF-MTAR = nfmtar_main.json)

```bash
# E1 (see Batch runs), then all statistics, figures, E1 tables, E3 and the paper comparison
python experiments/analysis/make_all.py --trained-model results/models/nfmtar_main.json

# E5: kill every topology root at t = 300 s; B1, NF-MTAR (root-health trigger on), NF-MTAR-paper (off);
# load 0.5, seeds 11-40 -> e5_runs/summary/stats/timeline.csv, e5_root_failure.png. Each finished run is
# checkpointed (results/tables/e5_*.partial.csv, not in git), so an interrupted run resumes where it stopped.
python experiments/e5_full.py --workers 4

# K3 input ablation: nfmtar_main with one input "don't care" at a time; offline on the E9 test seeds, then
# load 0.5 x seeds 11-20 in the network (runs.csv, experiment K3) -> k3_ablation.csv, k3_ablation_stats.csv
python experiments/k3_ablation.py --workers 5

# K1 ablation (§5.24): train only anchored+cov+bounds and add its rows to e9_full_reps.csv (other modes kept),
# then rebuild all e9_full tables/figures; nfmtar_main.json is not touched (it comes from anchored+cov)
python experiments/e9_full.py --modes anchored+cov+bounds --append --workers 4
# lost terms per input x term and the training-data share of each term -> e9_lost_terms.csv, e9_term_dominance.csv
python experiments/analysis/e9_lost_terms.py
```

Memory: a 600 s simulation run needs ~0.3 GB working set (~0.6 GB commit), an E9 training worker ~1 GB commit;
choose `--workers` from the free commit memory, not only the core count.

## Repository Structure

```
├── CLAUDE.md                   design decisions (§ numbers are cited in the code)
├── configs/
│   ├── default.yaml            all simulation, policy, engine and experiment parameters
│   └── paper_reference.yaml    values reported in the paper (for paper_comparison.py)
├── src/nfmtar/
│   ├── config.py               YAML -> dataclasses, --set overrides
│   ├── network/                graph.py (unit disk graph, node state), radio.py (802.15.4, PRR, energy), partition.py (V_E, V_L, V_R)
│   ├── traffic.py              method-independent traffic trace (common random numbers)
│   ├── router.py               edge cost, reverse Dijkstra, two-stage paths, bypass
│   ├── controller.py           V-SDN controller (triggers, hysteresis)
│   ├── engine/                 base, baselines (B1-plain, B1, B2, B3), fuzzy (+ fuzzy_torch), oracle, trainer, rank, interpretability
│   ├── metrics.py              per-class and network metrics, runs.csv row, packet log
│   └── simulation.py           event-driven closed-loop simulation
├── experiments/
│   ├── baseline/run.py         single run
│   ├── run_batch.py            parallel batch runner
│   ├── calibration/            MAC AIFS and M6 operating-point calibration
│   ├── diagnostics/            route statistics
│   ├── demo/                   fuzzy engine demo
│   ├── analysis/               stats, plots, paper comparison, make_all, topology and E0 scripts
│   ├── proposed/               TODO
│   ├── build_training_data.py  oracle-labelled training snapshots (E9-lite scale)
│   └── train.py                TODO (skeleton)
├── results/
│   ├── tables/                 runs.csv, *_stats.csv, paper_comparison.csv, calibration tables
│   ├── figures/                PNG figures
│   └── models/                 trained fuzzy parameters (JSON)
├── tests/                      pytest unit tests
├── data/                       generated training data (not committed)
├── presentation/               TODO
├── report/                     TODO
└── references/
```

## Reproduction Experiments

| ID | Paper reference | What is varied | Methods | Seeds |
|---|---|---|---|---|
| E1 | Fig. 4a, 5a, Table 4 | load multiplier in {0.25, 0.5, 1.0} (M6 calibration); per-class throughput, PDR, latency | B1-plain, B1, B2, B3, NF-MTAR | 30 |
| E2 | Fig. 6b | network size N in {20, 50, 100, 150, 200} at constant density | B1-plain, B1, B3, NF-MTAR | 20 |
| E3 | Fig. 6d | latency vs. hop count (derived from E1 packet logs) | same as E1 | — |
| E4 | Fig. 6c | critical packet size in {64, 128, 256, 512, 1024} B | TODO | 20 |
| E5 | motivation scenario (not tested in the paper) | forced root failure at t = 300 s; recovery time, losses in the failure window | B1, NF-MTAR, NF-MTAR-paper | 30 |
| E8 | Table 4 | network lifetime (FND, HND) with 0.5 J initial energy | B1, B2, B3, NF-MTAR | 15 |

Statistics: runs are paired by seed; paired t-test and Wilcoxon signed-rank test with effect size d_z and 95% CI, Friedman test across methods, Holm–Bonferroni correction. Paper values used for comparison are in `configs/paper_reference.yaml`.

## Proposed Extension

K1, experiment E9: *interpretability-preserving training* of the fuzzy engine. Training modes: none, plain L2 (zero_l2), anchored regularization toward the expert parameters (anchored), anchored plus a coverage hinge penalty (anchored+cov), and anchored+cov with the end-term centers fixed at 0 and 1 (anchored+cov+bounds, §5.24); λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1}, 3 repeats, λ chosen per mode by validation regret. Interpretability measures: term-order violations, coverage, distinguishability, consequent monotonicity, deviation from the expert and lost terms (terms that never have the highest membership on [0, 1]). Performance: regret, Spearman, top-1 and near-best rate against the §5.16 oracle on test seeds 118–120. Supporting ablations: input ablation (K3) and the hysteresis margin / confidence-gate sweep (K9). See `CLAUDE.md` §5.20–5.24.

## Experimental Results

All official results use seeds 11+ (E9 data: seeds 101–120); tables are in `results/tables/`, figures in `results/figures/`.

- **E1** (`e1_summary.csv`, `e1_nfmtar_comparison.csv`, `E1_stats.csv`): B2 and B3 have the highest PDR (load 0.5: 0.937 and 0.920; B1-plain 0.788, B1 0.822, NF-MTAR 0.888). NF-MTAR (trained model) is behind B3 at every load in network Φ (+0.14 / +0.22 / +0.32, d_z ≈ 1) and overall PDR (−0.017 / −0.031 / −0.044); it beats B1 in overall PDR at loads 0.25 and 0.5. The critical-class deadline π3 = 25 ms is not met by any method (lowest mean 42.6 ms, B2 at load 0.25).
- **E3** (`e3_hop_slopes.csv`): critical-class latency grows by ~10–14 ms per hop for B2/B3/NF-MTAR at loads 0.25–0.5 (per-seed mean), against ~4 ms/hop in the paper.
- **E5** (`e5_summary.csv`, `e5_stats.csv`): with the root-health trigger the dead root is replaced at once (mean recovery E 0.05 s, L 0.17 s); without it (NF-MTAR-paper) the root is replaced at the next periodic round (E 1 s, L 5 s, R ~30 s), and in the 300–330 s window R's PDR falls to 0.02 (0.38 with the trigger).
- **K3** (`k3_ablation.csv`): offline, x1 (demand) and x4 (link quality) carry the model (regret 0.19 → 0.50 and 0.25 when removed), x2 and x5 can be dropped. In the network every ablated model has a lower Φ than the full model: offline regret does not predict network Φ.
- **K1** (`e9_full_selected.csv`, `e9_term_dominance.csv`): anchored+cov keeps the term order and coverage at no regret cost (test regret 0.194 vs anchored 0.199), but every trained mode loses three terms on average, mostly boundary terms where the training data is densest (x2 VeryLow holds 97% of it). Fixing the end centers (bounds) removes the lost terms (3 → 0) at +0.002 regret. The drift is not removed: the x3 VeryLow and Low terms shrink to spikes, each dominating 0.2% of [0, 1].

Preliminary development results (seeds 1–10): `m6_baselines.csv`, `b3_check.csv`, `e5_lite.csv`, `E1_dev_stats.csv`, `k9_eps.csv`.

## Limitations

- Control-message overhead of the V-SDN controller is assumed to be zero.
- The security level (π7) and redundancy (π8) policies of the paper are out of scope.
- Each node generates a single traffic class; partitions are disjoint and deterministic.
- Traffic is a pre-generated, method-independent trace (common random numbers): critical 64 B Poisson at 1 packet/s plus Poisson-started 30 s "critical-care episodes" at 10 packets/s (mean one per 5 min per node); regular 128–256 B periodic at 1 packet/s with ±10 % jitter and random phase; non-critical 512–1024 B Poisson at 0.2 packets/s. `load_multiplier` scales only the base rates. Each node draws from its own `SeedSequence.spawn` stream, so changing one class's parameters leaves the other classes' traces unchanged.
- The radio is a simplified IEEE 802.15.4 model (logistic distance-based PRR with d50 = 45 m, s = 3.5 m, first-order radio energy model, a shared channel without an explicit interference model).
- Several paper parameters are undefined or inconsistent; the choices made are documented in `CLAUDE.md` and in the report.
- TODO: extend after the experiments.

## References

1. M. Shabana Parveen and P. T. V. Bhuvaneswari, "A neuro-fuzzy multi-topology adaptive routing framework for QoS-aware healthcare IoT communications," *Scientific Reports*, vol. 16, art. 3330, 2026. doi:10.1038/s41598-025-33235-9
2. TODO: RPL / MRHOF, IEEE 802.15.4, first-order radio energy model (Heinzelman et al.), ANFIS (Jang), and any other sources used in the implementation. External code, if any, is credited here and in the source comments.
