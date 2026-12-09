# Figure 2 simulation benchmark data

Run from the MOFI repository root with the dependencies in the main README.

~~~bash
python scripts/simulation/replay_figure2_benchmark.py
~~~

This command recomputes exact Euclidean Wasserstein-1 distances from the
published simulation snapshots, archived particle coordinates and normalized
particle masses. It writes the per-seed scores, both Supplementary Table 1
summaries and a new plot of the Figure 2F holdouts to
results/figure2_benchmark/. Set --output-dir to use a different directory.

| Data | Purpose |
| --- | --- |
| holdout_cases.csv, holdout_predictions.npz | Predictions and reference scores for the five masks, ten readouts and four methods in Supplementary Table 1. The same archive contains the Figure 2F time-1 plotting variants. |
| target_snapshots_*.npz, mofi_external_predictions.npz, stvcr_external_predictions.npz, external_scores.csv | Targets, frozen-model predictions and 450 reference scores for the three independently generated populations. |
| independent_protocol.json | Population seeds, scoring masks and aggregation rules for the ten readouts. |
| holdout_training_plans.json | Per-fold and per-seed MOFI settings, observed times and map-training times. |

The development targets are the simulation4_merged.h5ad snapshots one
directory above. The Figure 2F replay uses its historical analytic-map
time-1 plotting settings. Supplementary Table 1 uses unadjusted time-1 MOFI
predictions and a direct three-coordinate time-1 Moscot interpolation. The
independent-population summary averages readouts within each optimizer seed
before computing the sample standard deviation.

## Refit MOFI from the observed snapshots

~~~bash
python scripts/simulation/train_figure2_holdout.py --arm learned --fold both_t1 --seed 22
~~~

The trainer reloads the published observations, applies the stored mask, fits
the map on eligible paired observations for the learned-map arm, and trains
the velocity and growth networks with the stored stage settings. It writes
the stage checkpoints and a comparison to the archived W1 values. Each fit
requires a fresh output directory. Repeat --fold, --seed or --arm to
choose multiple settings. The default selection covers both MOFI arms and all
five masks and optimizer seeds. The exact benchmark command scores the
archived direct-concatenation and Moscot predictions as well.

The Windows CUDA refit of the learned-map model for both_t1, seed 22 used
PyTorch 2.6.0+cu124 and GeomLoss 0.2.6. The two W1 values agreed with the
archived scores at three-decimal precision.
