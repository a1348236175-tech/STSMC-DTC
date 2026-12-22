# STSMC-DTC

**STSMC-DTC: Spatiotemporal Semantic Multitask Contrastive Deep Trajectory Clustering for Urban Taxi Trips**

Haiqi Wang, Jun He, Tong Liu, Yawen Ou, Baozhong Wang, Yuanhao Cao, Xueying Li

*Pattern Analysis and Applications* | Online Resource 2

This repository provides the STSMC-DTC implementation, simulation generators,
evaluation scripts and selected run-level results.

## Contact

**Jun He**<br>
China University of Petroleum (East China)<br>
Email: [Z24160039@s.upc.edu.cn](mailto:Z24160039@s.upc.edu.cn)

## Getting started

Run the commands below from the repository root with Python assertions enabled.
You can reproduce the archived summaries and run the offline example without
road data. To generate the simulation cohorts, supply the matching road network
as described in [Road input](redata/README.md). The network is not distributed
in this repository.

## 1. Recalculate selected comparisons without training

`python -B summary.py` uses only the Python 3.11+ standard library.
It reads 70 records in `configs/reported.json`: 30 simulation records
(2 scenarios × 3 methods × 5 runs) and 40 Wuhan records (4 days × 2 methods × 5 runs).
It calculates means and sample standard deviations across seeds, giving each
Wuhan day equal weight within a run. These are archived scores and pair counts,
not predictions from a new training run.

| Five-run mean | STSMC-DTC | Extended TrajCL | Multimodal k-means |
|---|---:|---:|---:|
| C8 adjusted Rand index | 0.7632 | 0.7552 | 0.6874 |
| J32 adjusted Rand index | 0.9217 | 0.7764 | 0.4516 |
| J32 destination-context separation | 92.890% | 67.815% | 91.205% |
| J32 false splits | 6.84% | 18.02% | 52.18% |
| Wuhan silhouette | 0.15036 | not in this archive | 0.12838 |

The key `TrajCL_extended` denotes Extended TrajCL. Separation is the fraction
of matched pairs assigned to different clusters. The same calculation on
same-state pairs gives the false-split rate (`same_%`). Each J32 run uses
4,000 pairs per varying factor and 2,000 same-state pairs.

## 2. Offline example

Use a clean Python 3.13 environment with a compatible PyTorch build.
Install the dependencies with `python -m pip install -r requirements.txt`.
Run `python -B smoke.py` on CPU. It uses synthetic inputs for the training
schedules, prototype exchange, support estimation, head optimization and
checkpoint reload, and compares blockwise silhouette with scikit-learn.
It requires no road data. Example outputs are not experimental estimates.

## 3. Generate the simulation cohorts

Use a fresh copy with at least 10 GiB free for generation. The commands below
check the input, list the steps and then run the generators, respectively.
The last command can take substantial time. It does not train a model.

    python -B generate.py --check-road
    python -B generate.py
    python -B generate.py --build

The generators share a directed road network (© OpenStreetMap contributors,
[ODbL 1.0](https://www.openstreetmap.org/copyright)) and simulate their own POI fields.
The input check accepts the study subgraph or the original study GraphML.
The build includes preliminary environments and verification steps.
The following paths are relative to `revision_baselines/datasets`:

* C8: `roadmix_v12/env_2026112001` (15,497 training, 3,870 validation,
  7,751 test trips after applying the supplied synthetic eligibility lists).
* J32: `roadmix_v2_1/formal/env_2026112502/J8` (16,000 training, 4,000 validation,
  8,000 test trips). J8 denotes eight combinations within each corridor.
  The J32 evaluation uses all four corridors and all test trips:
  `8 * corridor + 4 * route + 2 * period + context`. P8 is an auxiliary
  generator output, not a third paper cohort.

## 4. Fit and score STSMC-DTC

Run these three commands per scenario and seed. Replace C8 with J32 for
the second cohort. Use seeds 42, 3407, 2024, 2025 and 31415. Each fit
requires a new output directory. Use the same device for fit and prediction.

    python -B pipeline.py fit C8 --seed 42
    python -B pipeline.py predict C8 --seed 42
    python -B pipeline.py score C8 --seed 42

After all five runs for that scenario, run `python -B summary.py --computed C8`
or `python -B summary.py --computed J32`. This reads the local metrics instead
of the archived scores. Training uses 60 pretraining epochs, 10 joint epochs
and 12 head epochs. Prediction reloads the fitted parameters. Only the
scoring step of the model pipeline uses test labels. See kernels.py for
objectives and prototype operations, observations.py for features and
metrics.py for the scoring rules. Numeric results may vary with hardware
and software versions.

## 5. Wuhan evaluation

Run `python -B wuhan.py private.npz` only with authorized local inputs.
Use unscaled train and test matrices with 72 columns in route, time and POI
order (24 per block). The day vector contains YYYY-MM-DD strings.
The labels array has shape (5, 104939) with integers from 0 to 7. The seeds
array follows the order above. Anonymous id and label_id vectors must match
in order.

The archive provides evaluation functions and run-level summaries, not
individual Wuhan trips, third-party POI records, trained weights, external
baseline implementations or the private Wuhan preprocessing and training workflow.
