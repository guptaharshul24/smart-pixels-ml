# ADC Effect Training

Studies the accuracy cost of moving from an idealized, fully-trainable pixel readout down to
something that could actually run on-chip: a fixed 2-bit ADC, a compact convolutional
architecture, and quantized weights. Each stage below removes exactly one idealization at a time,
so the accuracy drop at each step can be attributed to a single, specific cause rather than several
tangled together.

Two timing cases are studied throughout: **1ns/6ns** (early/late split) and **2ns/5ns** (tighter,
more centered). Most of the mature results below are for 2ns/5ns; 1ns/6ns has threshold-search
results but hasn't been carried through the later stages yet (see [Status](#status--known-gaps)).

Two timing cases are hand-picked throughout: **1ns/6ns** and **2ns/5ns**. A separate arm,
[`mdmm/softrouter/`](#mdmmsoftrouter--learning-which-two-slices-the-chip-reads), drops that
choice and learns *which* two slices to read alongside the thresholds, from the whole 14.2 ns or
20.2 ns time axis. It is not one of the four stages: it asks what the readout times should have
been, rather than what a fixed readout costs.

## The four stages

| Stage | Script | Architecture | Threshold | What's isolated |
|---|---|---|---|---|
| **1** | `train_vit_part1_rnd_thr_*.py` (+ `mdmm/*/train_loop_rnd_thr_*_mdmm.py`) | ViT | soft, trainable (`SoftQuantizeLayer`, annealed) | learns the thresholds — nothing frozen yet |
| **1.5** | `train_vit_part1p5_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | ViT (same as Stage 1) | frozen, hard-digitized | cost of no longer optimizing thresholds during training |
| **2** | `train_conv2d_part2_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | plain Conv2D (1,869 params) | frozen, hard-digitized | cost of shrinking to a chip-sized architecture |
| **2.5** | `train_qconv2d_part2p5_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | QKeras QConv2D (4-bit conv / 8-bit dense) | frozen, hard-digitized | cost of quantization-aware training — the actual chip-deployable model |

> **Stage 2.5 requires `TF_USE_LEGACY_KERAS=1`** before any TF/Keras import — QKeras needs Keras 2.
> Without it, training silently fails to converge. See [QKeras and the Keras 2/3 split](#qkeras-and-the-keras-23-split).

Stage 1 produces the frozen thresholds (`median_thresholds_*.json`, median over 5 independent runs)
that every later stage trains against. Stages 1.5/2/2.5 are otherwise identical in dataset, MDMM
config, and retry/floor-gate logic — only the model itself changes.

## Results (2ns/5ns)

Two dataset conditions: **corr_noise** (the standard pipeline — correlated readout noise injected)
and **no_noise** (identical in every other respect — same frozen thresholds, same contained-cluster
filter, same time slices — with noise switched off, to isolate the cost of the noise model itself).

| Stage | Condition | Run | best_val_loss | x corr | y corr | cotA corr | cotB corr |
|---|---|---|---|---|---|---|---|
| 1.5 (ViT) | corr_noise | `00bbfea6` | -35,906 | 0.991 | 0.987 | 0.994 | 0.975 |
| 1.5 (ViT) | no_noise | `fc8976dc` | -39,321 | 0.993 | 0.990 | 0.998 | 0.992 |
| 2 (plain Conv2D) | corr_noise | `986827aa` | -25,749 | 0.973 | 0.973 | 0.987 | 0.960 |
| 2 (plain Conv2D) | no_noise | `64d9b19b` | -28,657 | 0.975 | 0.974 | 0.991 | 0.978 |
| 2.5 (QConv2D) | no_noise | `e61b24cc` | -20,864 | 0.967 | 0.969 | 0.982 | 0.968 |
| 2.5 (QConv2D) | corr_noise | — | not yet rerun since the fix | — | — | — | — |

Accuracy degrades monotonically down the stages exactly as intended (ViT → plain Conv2D → quantized
Conv2D), and each no_noise run beats its corr_noise twin, as expected.

### Stage 2.5 (QConv2D): root-caused and fixed

Stage 2.5 failed **0-for-20+** across every configuration tried — with and without MDMM, cold-start
and warm-start, noisy and no-noise, across several loss functions, learning rates and MDMM scales.
Every run collapsed to a near-constant prediction and never cleared the acceptance floor.

**Root cause: QKeras 0.9.0 requires legacy Keras 2, but this environment defaults to Keras 3.**
Under Keras 3, QKeras silently loses the gradient for one of each layer's
`kernel_quantizer`/`bias_quantizer` — never both. Confirmed by direct gradient inspection through
the real `MDMM.train_step` path: 5 of 11 model variables came back with `grad=None` (not small —
*no differentiable connection at all*), and every one of those 5 was a **bias**. Rebuilding the same
architecture with `bias_quantizer=None` flipped the pattern completely — the kernels went `None`
instead. So it is not "bias quantization is broken"; only one of the two quantizers in a layer can
carry a gradient at a time under Keras 3. (This also explains the long-standing
`UserWarning: Gradients do not exist for variables [...bias terms...]` every run logged.)

**Fix:** `os.environ["TF_USE_LEGACY_KERAS"] = "1"` as the very first statement of the training
script, before any TF/Keras/QKeras import — see [QKeras and the Keras 2/3 split](#qkeras-and-the-keras-23-split).
With that one line and *no other change*, a cold start trained cleanly on the first attempt:
`e61b24cc`, best_val_loss **-20,864**, 1293 epochs, no retries, pull sigmas 0.81–0.99 on all four
targets and predicted cotA/cotB spread matching truth (std 0.513 vs 0.532, 0.432 vs 0.448) — i.e.
genuine, non-degenerate predictions rather than the collapsed constant every previous attempt gave.

Several things were tried and ruled out *before* the real cause was found — MDMM scale (`val_loss`
is structurally blind to it, since MDMM only overrides `train_step`), learning rate (10× produced
values matching to 5 significant figures), warm-starting from the Stage 2 checkpoint, and a
softplus/leaky-clip "dead-zone" patch to `losses/loss.py`. None fixed it, and once the Keras fix was
in place an isolation run confirmed none of them were needed either. Those artifacts are archived
outside the tracked tree in `ADC_effect_training/wrong_qconv_fixes/`.

## QKeras and the Keras 2/3 split

Since TF 2.16, `keras` is a separate package defaulting to **Keras 3**, and TensorFlow only aliases
`tf.keras` to whichever is configured. QKeras predates that rewrite and is written against the
Keras 2 API, so it breaks *silently* (dropped gradients, no error) under Keras 3.

This repo does **not** pin an old TensorFlow to work around it. Both packages coexist in the pixi
env (`keras` 3.15 and `tf_keras` 2.19), and the QConv2D scripts opt into the legacy runtime:

```python
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"   # MUST precede every TF/Keras/QKeras import
```

TensorFlow reads that variable **once**, when `tensorflow` is first imported, and points `tf.keras`
at `tf_keras`; setting it later has no effect. It is a routing switch, not a version change —
nothing is installed or downgraded.

Because the variable only redirects `tf.keras`, a bare `import keras` still resolves to Keras 3 in
the same process. Files are therefore handled differently depending on who uses them:

| File | Import style | Why |
|---|---|---|
| `models/models.py` | unconditional `import tf_keras as keras` | QConv2D-exclusive — nothing else imports it |
| `models/mdmm.py` | **conditional** on `TF_USE_LEGACY_KERAS` | shared by ViT, plain Conv2D *and* QConv2D; the first two already work fine under Keras 3, so their behavior must stay byte-identical |
| `plotting/part2p5*/eval_*.py` | sets the env var too | mixing a `tf_keras` model with a Keras 3 optimizer raises `AttributeError: 'KerasTensor' object has no attribute 'ndim'` |

The ViT and plain-Conv2D stages never touch QKeras and are unaffected either way.

## MDMM: preventing angle-prediction collapse

Every stage from 1.5 onward wraps its model in `models/mdmm.py`'s `MDMM` class. Without it, angle
predictions (cotA/cotB) collapse to a near-constant value — this minimizes the NLL loss without
actually tracking the true signal, and correlation with truth drops to near zero (observed directly:
a pre-MDMM Stage 1.5 attempt landed cotA/cotB corr ~0.03/0.05). MDMM adds a Lagrangian penalty
(`MinCorrConstraint`) enforcing a minimum correlation between predictions and truth; the penalty
grows while violated and shrinks to ~0 once satisfied, so it's self-tuning — no manual weight to
hand-pick. It's training-time only: the Lagrange multipliers are discarded after training, so the
deployed model's architecture and weights are completely unaffected (`MDMM.save_weights`/
`load_weights` delegate straight to the wrapped model).

## Directory guide

```
ADC_effect_training/
├── train_vit_part1_rnd_thr_*.py          Stage 1: threshold search (soft ADC, various dataset variants)
├── train_vit_part1p5_..._mdmm_corr1e4.py Stage 1.5: frozen-threshold ViT
├── train_conv2d_part2_..._mdmm_corr1e4.py     Stage 2: plain Conv2D
├── train_qconv2d_part2p5_..._mdmm_corr1e4.py  Stage 2.5: QConv2D
├── train_*_no_noise_2ns5ns_mdmm_corr1e4.py    no-noise twins of Stages 1.5/2/2.5
├── generate_tfr_*.py                     TFRecord generation for each dataset variant
├── wrapper2-3_*.py                       self-sequencing launch chain (see below)
├── mdmm/
│   ├── 1ns6ns/ , 2ns5ns/                 Stage 1 MDMM threshold-search campaigns + their eval
│   ├── softrouter/                       learned readout: which 2 of T slices, jointly with
│   │                                      the thresholds. Own section below
│   └── status_and_plot.py                one-stop status/plot regen across Part 1/1.5/2.5
├── plotting/
│   ├── rnd_thr_*/                        Stage 1 (non-MDMM) threshold-search eval + GIFs
│   ├── transformer_eval_*/               Stage 1 (non-MDMM) prediction eval
│   ├── part1p5/ , part2/ , part2p5/      Stage 1.5/2/2.5 eval + plotting (mirrored structure)
│   ├── part1p5_no_noise/ , part2_no_noise/ , part2p5_no_noise/   same, no-noise condition
│   ├── comparison_stage2_stage3/         cross-stage overlay plots
│   └── residual_comparison/              forest-plot comparison across architectures, dataset
│                                          conditions and precision variants; adapted from
│                                          the prior team's compare-res-3sr-ONEBIG.ipynb pattern
├── campaign_records/                     synced threshold/seed provenance per campaign.
│                                          **MDMM only** — live set is mdmm_2ns5ns/corr1e4/
│                                          (13.001/21.902/57.135 mV); see its README
├── delays/                               comparator time-walk study (standalone, not part of
│                                          any stage's loop) — see below
└── repo-root modules used by the stages and by softrouter/:
    DG/OptimizedDataGenerator_v3.py        the data generator — see below
    models/SoftQuantizeLayer.py            soft -> hard 2-bit ADC, k annealed
    models/AnnealingScheduler.py           drives k; subclass it to pin the horizon
    models/PairLatticeRouterLayer.py       free logit per slice PAIR, optional 2-D blur
    models/SimpleRouterLayer.py            earlier rank-1 router, p({a,b}) ~ exp(th_a+th_b)
    models/DelayLUT.py                     charge->delay curves, DelayShiftLayer, WindowMaxLayer
    models/mdmm.py                         MDMM wrapper + MinCorr/MinStd/MinMad/ZeroBias
    losses/conditional_nll.py              custom_loss_v2 (softplus diagonal, unclipped)
```

Every `eval_*.py` in the repo ends by calling `make_pred_dists()` from `pred_dists.py` at the repo
root, which writes `pred_angle_dists.png` and `pred_pos_dists.png` into that run's output directory.
These overlay the predicted distribution against truth for cotA/cotB and x/y, and print the
predicted/true std ratio and the correlation on each axis. They are not optional: residual width
alone cannot distinguish a prediction that tracks truth but hedges toward the centre from one that
is anti-correlated with it, and the delay pass-through produced both at different stages.

Each stage's `plotting/<stage>/` directory follows the same pattern: `eval_*.py` (residuals, pulls,
sigma hists, summary "money" plot, predicted-vs-true distributions — run once per completed fingerprint), `plot_pred_angle_dists_*.py`
(reads that eval's `predictions.csv`), `plot_run_losses_*.py` and `plot_mdmm_state_*.py` (read
`training_log.csv` directly, work mid-training). `status_and_plot.py --part1 --part1p5 --part2p5`
(flags combine freely) drives all of these across every case in one shot.

## File reference

Every script in the tree, grouped by directory. "Case" below means the dataset variant a script is
specialized for (`1ns6ns`, `2ns5ns`, with/without correlated noise, with/without contained-cluster
selection) — most filenames encode this directly.

### Top level

| File | What it does |
|---|---|
| `generate_tfr_noise_corr_1ns6ns.py` | Builds TFRecords for the correlated-noise (no containment) 1ns/6ns dataset. |
| `generate_tfr_noise_corr_contained_1ns6ns.py` | Same, plus contained-cluster selection, 1ns/6ns. |
| `generate_tfr_noise_corr_contained_2ns5ns.py` | Same, 2ns/5ns case — this is the TFRecord source every Stage 1.5/2/2.5 script reads from. |
| `run_orchestrator_2ns5ns.py` | Launches the plain (non-MDMM) Stage 1 threshold search for 2ns/5ns: calls `train_vit_part1_rnd_thr_noise_corr_contained_2ns5ns.py --seed X --run_index Y` in a subprocess per run (no TF import itself, so the subprocess gets the full GPU budget), 5 target runs, deterministic seed pool (`np.random.default_rng(20260627)` — see the fingerprint-collision note above). |
| `sync_campaign_records.py` | Copies the small provenance files (threshold-run journal + median-thresholds JSON) out of a campaign's large, external-filesystem `trained_models_dir` into `campaign_records/<dest>/`, so seed/threshold provenance is git-tracked even though checkpoints/TFRecords never are. |
| `train_vit_part1_1ns6ns.py` | Stage 1 ViT, fixed initial thresholds, 1ns/6ns, no noise/containment — the earliest/simplest threshold-search variant. |
| `train_vit_part1_rnd_thr_1ns6ns.py` | Stage 1 ViT, **random** initial thresholds per attempt, 1ns/6ns, no noise/containment. |
| `train_vit_part1_rnd_thr_noise_corr_1ns6ns.py` | Same, + correlated noise. |
| `train_vit_part1_rnd_thr_noise_corr_contained_1ns6ns.py` | Same, + contained-cluster selection. |
| `train_vit_part1_rnd_thr_noise_corr_contained_2ns5ns.py` | Same, 2ns/5ns case. |
| `train_vit_part1p5_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | **Stage 1.5**: ViT, thresholds frozen from campaign 4's median, hard-digitized, MDMM. |
| `train_conv2d_part2_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | **Stage 2**: plain (unquantized) Conv2D twin of Stage 2.5, same MDMM/thresholds/retry design. Defines `CreatePlainModel` — every QKeras layer swapped for its plain Keras equivalent. |
| `train_qconv2d_part2p5_noise_corr_contained_2ns5ns_mdmm_corr1e4.py` | **Stage 2.5**: QKeras-quantized Conv2D (`models.models.CreateModel`), `run_eagerly=True` (required — `QSeparableConv2D`'s quantizer calls `.numpy()` internally, which breaks under graph tracing). Its 0/10 stuck record predates the Keras-2 fix; **not yet rerun with `TF_USE_LEGACY_KERAS=1`** — it still needs that line added before it can work. |
| `train_qconv2d_part2p5_noise_corr_contained_2ns5ns_no_mdmm.py` | Same Stage 2.5 architecture/thresholds/dataset, **MDMM removed** — diagnostic that ruled out MDMM as the cause of the stuck runs (also 0/10). Superseded: the real cause was the Keras 2/3 issue. Also predates the fix. |
| `train_vit_part1p5_no_noise_2ns5ns_mdmm_corr1e4.py` | **Stage 1.5, no-noise twin.** Best run `fc8976dc` (-39,321). |
| `train_conv2d_part2_no_noise_2ns5ns_mdmm_corr1e4.py` | **Stage 2, no-noise twin.** Best run `64d9b19b` (-28,657). Also sets `tf.config.experimental.enable_op_determinism()` after hitting a `CUDNN_STATUS_EXECUTION_FAILED` crash from cuDNN algorithm selection on the MIG partition. |
| `train_qconv2d_part2p5_no_noise_2ns5ns_mdmm_corr1e4.py` | **Stage 2.5, no-noise twin — the first QConv2D script that actually trains.** Sets `TF_USE_LEGACY_KERAS=1` before any import; otherwise identical to the noisy Stage 2.5 (original loss, plain Nadam, MDMM `1e4`, cold start). Best run `e61b24cc` (-20,864, attempt 1/10). |
| `generate_tfr_no_noise_contained_2ns5ns.py` | TFRecords for the no-noise condition (`noise=-1`); identical to the corr_noise generator otherwise. |
| `wrapper2_submit_part1p5.py` | Checks that the DG import swap (`v2p5` → `v3`) has landed in the target training script — a no-op check now, since all scripts are permanently on v3 — then launches Stage 1.5 and syncs its summary into `campaign_records/`. (Originally waited on `wrapper1_swap_v3.py`, a one-time migration script that performed that swap; wrapper1 has since been deleted since its job is permanently done and there was nothing left for it to do.) |
| `wrapper3_submit_part2p5.py` | Waits for the Stage 1.5 process to appear then exit (not just "is it running," which would misfire on cold start), then launches Stage 2.5. |

### `mdmm/` — Stage 1 MDMM threshold-search campaigns

| File | What it does |
|---|---|
| `mdmm/status_and_plot.py` | One-stop status + plot regeneration across every case and part (`--part1 --part1p5 --part2p5`, `1ns6ns\|2ns5ns\|all`, `--no-eval\|--all-runs\|--incremental`). Read-only on training processes; safe to run anytime. |
| `mdmm/1ns6ns/run_orchestrator_1ns6ns_mdmm.py` | Orchestrator for the 1ns/6ns MDMM threshold search — **not yet launched**. Uses `secrets.randbits(31)` for seeds (not the shared deterministic pool). |
| `mdmm/1ns6ns/train_loop_rnd_thr_noise_corr_contained_1ns6ns_mdmm.py` | The actual Stage 1 + MDMM training script the 1ns6ns orchestrator calls per attempt. |
| `mdmm/1ns6ns/plotting/corr1e4/eval_transformer_1ns6ns_mdmm.py` | Residuals/pulls/summary eval for the 1ns6ns MDMM campaign. |
| `mdmm/1ns6ns/plotting/corr1e4/plot_mdmm_state_1ns6ns_mdmm.py` | Per-run Lagrange multipliers, predicted correlation with truth, predicted std vs true std — the MDMM-specific diagnostic. |
| `mdmm/1ns6ns/plotting/corr1e4/plot_pred_angle_dists_1ns6ns_mdmm.py` | Predicted vs true cotA/cotB distributions — checks whether dispersion is honest input-dependent spread or gamed/uncorrelated. |
| `mdmm/1ns6ns/plotting/corr1e4/plot_run_losses_1ns6ns_mdmm.py` | Train/val loss curves, all runs overlaid. |
| `mdmm/1ns6ns/plotting/corr1e4/plot_thresholds_1ns6ns_mdmm.py` | Threshold-vs-epoch convergence plot, all runs + cross-run median. |
| `mdmm/2ns5ns/run_orchestrator_2ns5ns_mdmm.py` | Same as the 1ns6ns orchestrator, for 2ns/5ns — this is **campaign 4**, the one whose median thresholds (`[13.00, 21.90, 57.14]` mV) feed every Stage 1.5/2/2.5 script. Already completed. |
| `mdmm/2ns5ns/train_loop_rnd_thr_noise_corr_contained_2ns5ns_mdmm.py` | The per-attempt training script campaign 4's orchestrator calls. |
| `mdmm/2ns5ns/plotting/corr1e4/*.py` | Same five-script pattern as the 1ns6ns set above, for 2ns/5ns/campaign 4 (`eval_transformer_2ns5ns_mdmm.py`, `plot_mdmm_state_2ns5ns_mdmm.py`, `plot_pred_angle_dists_2ns5ns_mdmm.py`, `plot_run_losses_2ns5ns_mdmm.py`, `plot_thresholds_2ns5ns_mdmm.py`), plus `make_threshold_gif_2ns5ns_mdmm.py` (animated version of the threshold plot, dynamic per-frame median legend). |
| `mdmm/softrouter/train_loop_softrouter_mdmm.py` | The SoftRouter trainer. One script for both time axes and both delay conditions, switched by `SOFTROUTER_N_SLICES` (71\|101), `SOFTROUTER_NO_DELAY`, `SOFTROUTER_SMOOTH_SIGMA0/EPOCHS`, `SOFTROUTER_ANNEAL_EPOCHS`, `SOFTROUTER_ABORT_THR`. Each knob moves the TFRecord set, the input shape and the campaign tag together so they cannot disagree. Holds `HoldAnnealingScheduler` and `SmoothSigmaScheduler`. |
| `mdmm/softrouter/run_orchestrator_softrouter.py` | Campaign driver: `secrets.randbits(31)` seeds, journal-driven resume, 3 concurrent trainers (4 OOMs; see `benchmark_concurrency.py`). `live_trainer_seeds()` reads `/proc` so it never resumes a seed that already has a live process, and subtracts orphaned trainers from the worker count. |
| `mdmm/softrouter/supervise_campaigns.sh` | Chains 71-slice campaign -> 101-slice TFRecord build -> 101-slice campaign, each phase decided from disk state. Re-running it after a pod cull resumes rather than restarts; it is the single recovery command. |
| `mdmm/softrouter/plot_vitd_losses.py`, `plot_vitd_slices.py` | Train/val loss (symlog, since v2 is unbounded) and the committed slice pair per epoch. Both take `--campaign`; the slice plot takes `--n-slices`. NaN seeds are excluded from the figure but still reported. |
| `mdmm/softrouter/extract_psi_history.py`, `plot_pair_lattice.py` | `psi` was never logged, so the first pulls it out of every per-epoch checkpoint into `psi_history.npz`; the second draws the full pair distribution p(i,j) as a lower-triangular map, per epoch and at the best epoch. The committed pair alone cannot distinguish a router at 51% from one at 99.9%. |
| `mdmm/softrouter/plot_k_anneal.py` | Quantizer k and the thresholds under it, two campaigns side by side — the evidence for the held-anneal rule. |
| `mdmm/softrouter/benchmark_concurrency.py` | Measures aggregate epochs/hour at each concurrency level with the real trainer. n=3 is the fastest stable level (362 ep/hr, 3.30x); n=4 OOMs. |
| `mdmm/softrouter/archive_attempt1/`, `archive_logs_campaign1/` | Per-epoch CSV logs and journals of campaigns whose checkpoints were deleted to reclaim disk. The only surviving copies, hence re-included against the root `*.csv` ignore. |
| `mdmm/2ns5ns/plotting/archive_std1e4/`, `archive_mad1e4/`, `archive_scale1/` | Frozen snapshots from earlier MDMM constraint-metric iterations, back when the constraint was std-based, then MAD-based, before settling on the current Pearson-correlation constraint (`MinCorrConstraint`). The `plot_mdmm_state_*` scripts here are **reconstructions** (noted in their own docstrings) — the constraint metric changed in place via `Write` rather than `Edit` at the time, so the exact original bytes weren't preserved; these are faithful re-derivations of what produced the archived PNGs. Kept for historical reference, not meant to be re-run against current data. |

`generate_tfr_71slice_noise_corr_contained.py` and `generate_tfr_101slice_noise_corr_contained.py`
build the whole-time-axis TFRecord sets the SoftRouter trains on (14.2 ns and 20.2 ns at 200 ps).
They differ from each other in `N_SLICES` and the output directory only. Nothing new is simulated:
each source parquet row already carries 16x16x101 = 25,856 waveform columns, and the 71-slice set
simply took the first 71. Correlated noise uses rho for **adjacent** slices (0.9332 at 0.2 ns), not
the 2ns/5ns value; a 15-slice gap then gives 0.3546, which is what the 2ns/5ns set uses.

### `plotting/` — Stage-specific eval and plotting

| Directory | Case | Notes |
|---|---|---|
| `rnd_thr_1ns6ns/` | Stage 1, fixed-init, 1ns6ns | `plot_thresholds_rnd_thr_1ns6ns.py`, `plot_run_losses_rnd_thr_1ns6ns.py`, `make_threshold_gif_rnd_thr_1ns6ns.py`. |
| `rnd_thr_noise_corr_1ns6ns/` | Stage 1, random-init + correlated noise, 1ns6ns | Same pattern, no GIF built yet. |
| `rnd_thr_noise_corr_contained_1ns6ns/` | Stage 1, + containment, 1ns6ns | + `make_threshold_gif_rnd_thr_noise_corr_contained_1ns6ns.py`. |
| `rnd_thr_noise_corr_contained_2ns5ns/` | Stage 1, + containment, 2ns5ns | + `make_threshold_gif_2ns5ns.py`. |
| `rnd_thr_noise_corr_contained_compare/` | cross-case | `plot_median_thresholds_compare_1ns6ns_2ns5ns.py` — overlays the two cases' median threshold trajectories on one plot. |
| `fixed_init_thr_1ns6ns/` | Stage 1, fixed-init variant | `plot_run_losses_fixed_init_thr_1ns6ns.py`, `plot_thresholds_fixed_init_thr_1ns6ns.py`. |
| `transformer_eval_1ns6ns/`, `transformer_eval_2ns5ns/` | Stage 1 prediction eval (non-MDMM) | `eval_transformer_*.py` (residuals/pulls/summary) + `plot_pred_angle_dists_*.py`. The 1ns6ns one is hardcoded to a known-collapsed run (`3b9c78f7`, pre-MDMM) as a worked example of what collapse looks like; the 2ns5ns one takes `--fingerprint` and is neutral (no collapse assumed — its best run, `a43ed7b9`, is genuinely healthy). |
| `part1p5/` | Stage 1.5 | `eval_part1p5_2ns5ns.py`, `plot_mdmm_state_part1p5_2ns5ns.py`, `plot_pred_angle_dists_part1p5_2ns5ns.py`, `plot_run_losses_part1p5_2ns5ns.py`. |
| `part2/` | Stage 2 | Same four-script pattern, `CreatePlainModel`-based, no `run_eagerly`. |
| `part2p5/` | Stage 2.5 | Same four-script pattern, `run_eagerly=True`. All eval output so far is from failed/stuck (pre-fix) runs. |
| `part1p5_no_noise/`, `part2_no_noise/` | Stages 1.5/2, no-noise | Same pattern as their corr_noise twins. |
| `part2p5_no_noise/` | Stage 2.5, no-noise | Same pattern. `plot_run_losses_*` uses an **allowlist** (`INCLUDED_FINGERPRINTS`) rather than an exclusion list — every pre-fix stuck attempt shares this output tree and sits at a wildly different loss scale, so only the real run (`e61b24cc`) is plotted. The eval script sets `TF_USE_LEGACY_KERAS=1`. |
| `plot_ymidplane_containment_2ns5ns.py` | standalone (loose script, not a subdir) | Diagnostic, not part of any stage's eval loop. Confirms that the contained-cluster selection itself — not the `\|cotBeta\|<2` cut — skews surviving cotBeta negative, and via the fixed `y-midplane = y-entry − 50·cotBeta` relation (`z-entry` is a dataset-wide constant `100` here too) pushes mean y-midplane positive after containment. Same effect documented for the pixelAV-matched subsample in `raw_pixelAV_training/filter_subsample_pixelav.py`'s docstring; this confirms it holds for this dataset's own `contained/` source. |
| `comparison_stage2_stage3/` | cross-stage | `compare_stage2_stage3.py` — Stage 1.5 vs Stage 2 residuals+uncertainty and pull overlays, adapted from das's `performance_plots.ipynb` multi-model overlay pattern. |
| `part2_no_noise_delay/`, `part2p5_no_noise_delay/` | Stages 2/2.5, no-noise + comparator delay | Copies of the no-noise evals pointed at the delayed validation sets. Two differences: `digitize=False`, since those sets store levels already capped by the 12.5 ns window rather than mV, and a `--shift` argument (`0`, `1p6`, `3p2`) that picks the set and tags the output directory, so one script serves all three. Outputs land in `<fingerprint>_shift<tag>/`. The September run on the superseded LUT is kept as `*_SUPERSEDED_oldLUT/`. Its input TFR set (`..._delay_SUPERSEDED_oldLUT_interpolated`) was deleted on 2026-11-15, being built with slice interpolation that `delays/delay_plan.md` rules out as a method; regenerable from the committed LUTs. See `delays/`. |
| `residual_comparison/` | cross-stage, cross-dataset | `aggregate_frontend_results.py` — computes mean + shortest-68%-interval residual stats (plus mean predicted-uncertainty) from our own `predictions.csv` outputs, writing **one JSON per dataset condition**: `residuals_frontend.json` (corr_noise) and `residuals_no_noise.json`. `aggregate_pixelav_matched_results.py` — same stat logic, one more condition: `residuals_pixelav_matched.json`, sourced from `raw_pixelAV_training/`'s own pipeline (ViT Stage 1.5 fp `399ab9d5`, plain Conv2D Stage 2 fp `eded8400`, QConv2D Stage 2.5 fp `17f79cba`; no_noise only so far), using that dataset's own `LABELS_SCALE` (distinct from the frontend dataset's). `plot_residual_comparison.py` — forest-plot comparison (point + asymmetric 68%-interval bar + translucent predicted-uncertainty band) comparing residual performance across architectures/datasets, with precision variant (full precision / digitized inputs / quantized NN) as a sub-category within each; reads all of the above plus an optional `residuals_pixelav_3sr.json` (raw-charge, pre-CSA reference data pulled from the real `dataset3sr/residuals.json` via `convert_dataset3sr_residuals.py` — see `residuals_pixelav.template.json` for the schema if filling in by hand instead). Adapted from upstream's `read-all-models-2s.ipynb`/`compare-res-3sr-ONEBIG.ipynb` aggregation+plot pattern (copied into `plotting/` for reference, not executed directly — see below). Per collaborator confirmation, neither ViT nor Max Conv2D has a genuine full-precision variant on our own dataset (both always operate on digitized input in some form), so the full-precision variants are only populated on the pixelAV side. The `4-quantized` variant is populated for `no_noise`/`max_2dconv` from Stage 2.5's `e61b24cc` (frontend dataset) and `17f79cba` (pixelav_matched dataset). Row order/grouping (which architecture-dataset pairs sit next to each other, sub-gaps between full-precision and digitized/quantized variant markers, dotted grouping boxes) is deliberately curated in `GROUP_ORDER`/`VARIANT_Y_OFFSETS`, not alphabetical or insertion order. Two comparator-delay conditions are also carried: `no_noise_delay` (delay applied, readout left at 2/5 ns) and `no_noise_delay_retimed` (readout advanced 3.2 ns). Their residuals are 3-30x wider than everything else, so `plot_residual_comparison.py` takes a mode: `main` excludes them and keeps the cross-condition plot readable, `delay` plots them against their own baseline. `plot_residual_comparison_trials.py` holds two experimental layouts that keep all conditions on one figure, an 8-panel zoomed/full pairing and a 3-segment broken axis, pending a choice between them. |

## `delays/` — comparator time-walk

The hard digitization assumes a zero-delay comparator. A real front end has
charge-dependent time walk: a pixel just over threshold fires late, and if it fires
late enough it misses the 12.5 ns auto-zero window and reads out a level low. This
directory injects that effect and measures what it costs the trained networks.

| File | What it does |
|---|---|
| `VIZARD_ADC_LUT_PixB_27c_global.csv` | The delay LUT. 2D grid: a `Qin_e` index column and one `Qth_<n>` column per threshold, blank where untabulated. 235 x 264. Two older versions are kept beside it: `..._combined_sorted.csv` (ragged column pairs, superseded) and `..._global_hole_in_th3.csv` (had a coverage gap at 1100-1700 e-). |
| `lut_loader.py` | Parses the grid, selects **25 e- grid columns only** (225 / 375 / 975 for our thresholds), cross-checks against the old table. Run it directly for a coverage summary. |
| `lut_delay_stats.py` | Per-column and pooled delay statistics for three thresholds given on the command line, in mV or electrons. |
| `generate_tfr_delay_val.py` | Builds a delayed validation set for a given `--shift`. Refuses to overwrite, and asserts per batch that a zero-shift rebuild reproduces the source mV bit-for-bit. |
| `run_delay_study.py` | Standalone characterisation of the 12.5 ns window, independent of the pass-through. Takes a file count as `argv[1]`. |
| `delay_plan.md` | Full write-up: method, per-pixel delay distributions, results, settled decisions, open questions. |

**Method.** Per pixel, `Q_in` comes from the waveform peak (not the 20 ns plateau,
since ~6 % of hit pixels are induced-signal transients that decay back to zero),
`k_max` is the highest threshold it reaches, and `d` is the LUT value at that
column's row nearest `Q_in`. One delay per pixel, not three: the LUT gives a
separate delay per threshold, and a single value is what makes a rigid slide of the
sampling well defined. Samples are read at shifted slice **indices**,
`i = round((T + shift - d) / 0.2)`, with no interpolation anywhere, which also
quantises the delay to 200 ps. Levels are then capped by the fixed 12.5 ns window.

Thresholds are the **MDMM** campaign medians, 13.001 / 21.902 / 57.135 mV. See
`campaign_records/README.md` for why the non-MDMM campaign must not be used.

**Pass-through.** Three validation sets, evaluated against the frozen Stage 2
(`64d9b19b`) and Stage 2.5 (`e61b24cc`) no-noise weights. No retraining.

| shift | nominal slices | rationale | occupancy vs baseline |
|---|---|---|---|
| 0 | 10, 25 | delay applied, readout unchanged | 35 % |
| 1.6 ns | 18, 33 | minimum per-pixel delay (1.694) | 60 % |
| 3.2 ns | 26, 41 | median per-pixel delay (3.117) | 96 % |

At shift 0 the 2 ns channel is **entirely empty**, because the smallest per-pixel
delay already exceeds 2 ns. Stage 2's x-residual std goes 12.28 (baseline) to 28.16
(shift 0) to 15.73 (shift 3.2), so re-timing recovers most of the position
resolution. Angles do not recover: `cotA` stays about 5.8x baseline at every shift,
since angle information lives in the difference between the two channels and a
uniform shift cannot restore it.

Eval outputs are in `plotting/part2_no_noise_delay/64d9b19b_shift{0,1p6,3p2}/` and
`plotting/part2p5_no_noise_delay/e61b24cc_shift{0,1p6,3p2}/`. The delayed sets store
**levels**, not mV, so those evals run with `digitize=False` and take a `--shift`
argument.

**Known issue.** LUT column 975, which carries 68 % of the delayed pixels, rises
from 980 to 1050 e- instead of falling and its dense and coarse sweeps disagree by
0.4 ns at the seam. Raised with the LUT author; the numbers above carry it.

## `mdmm/softrouter/` — learning *which* two slices the chip reads

Every stage above fixes the two readout times by hand (1ns/6ns or 2ns/5ns) and learns only
the thresholds. This arm removes that assumption: the time axis is kept whole and a
differentiable **SoftRouter** learns which two slices the ASIC should sample, jointly with
the three ADC thresholds, in one training run. Only the committed pair and the thresholds
cross to the chip; the network is a design tool.

```
input (16,16,T)  ->  [DelayShiftLayer]  ->  PairLatticeRouterLayer  ->  SoftQuantizeLayer
                      optional, see below      picks 2 of T slices      3 learnable thresholds
                 ->  min(levels, WindowMax cap)  ->  ViT, deep (256,128,64) head
                 ->  14 outputs  ->  custom_loss_v2 + MDMM MinCorr >= 0.5 on all four targets
```

`PairLatticeRouterLayer` carries one free logit per unordered pair, so `p(pair) =
softmax(smooth(psi))` over C(T,2) entries. It samples one pair per training step (gradients
flow through a score-function estimator) and takes the argmax at inference. That argmax is
the answer. `SimpleRouterLayer` is the earlier rank-1 variant, `p({a,b}) ~ exp(th_a + th_b)`,
which cannot prefer one wide pair without inflating every pair sharing a slice with it.

**Two blocks exist only here.** `WindowMaxLayer` caps each digitized sample by the peak
inside the 12.5 ns auto-zero window, so a crossing outside it cannot register.
`DelayShiftLayer` applies the comparator time-walk of `delays/` in-loop, with the LUT rebuilt
from the live thresholds before every training step.

### Campaigns

| Campaign dir (under `shuffled_3d/`) | Config | Result |
|---|---|---|
| `trained_models_router71_delay_mdmm` | 71 slices, delay on, shallow `(64,)` head | **Deleted 2026-11-15** to reclaim 30 GB; logs preserved in `archive_logs_campaign1/`. 0 healthy runs, adjacency trap. See `archive_attempt1/README.md`, `RUN1_SHALLOW_HEAD.md`. |
| `..._vitd` | 71 slices, delay on, deep head, dropout 0.1 | 18 seeds, 0 healthy. Best val −26,963…−32,552, all collapsed onto adjacent pairs. `ARCHIVED_VITD_CAMPAIGN.md`. |
| `..._vitd_perbatch_do02` | + per-batch delay refresh, dropout 0.2 | 19 seeds, best val −19,110…−23,660. Worse: routers never concentrated (6.0–7.6 nats of 7.82 at their best epoch). |
| `..._vitd_nodelay` | 71 slices, **delay removed** | **5 of 5 healthy.** Anchor slice 10, median thresholds **9.68 / 19.35 / 44.93 mV**, best val −40,404…−40,889. |
| `..._vitd_nodelay_101sl` | 101 slices, delay off, pre-parity recipe | 1 of 3 good (−40,793 at anchor 10); two stuck at [82,100]. Archived, `ARCHIVED_101SL_PRE_PARITY.md`. |
| `trained_models_softrouter_mdmm_vitd_nodelay_o21parity_101sl` | 101 slices + reference parity (below) | **Running.** 3 of 3 at anchor 8–10, best val −40,744…−40,866. |

### Why the delay layer had to come out

`DelayShiftLayer` slides each pixel's trace later by its own time-walk and fills the exposed
head with **zeros**. Measured from the live LUT at thresholds [13.0, 21.9, 57.1] mV, that
blanks 39–43 of 71 slices for a near-threshold pixel and still 8 for a 16,000 e- one. Slice 7
is therefore identically zero in every pixel. The early slices the router was supposed to be
choosing between held nothing, and its drift to the late plateau was the only remaining
signal, not a routing failure. Removing the layer moved the whole family from −19k…−33k to
−40.4k…−40.9k and put every run on anchor 10.

Whether the right fill is zero (correct for a comparator that has not fired) or the
un-shifted baseline (these are analogue samples an ADC digitizes) is a physics decision that
has to be made before time-walk goes back in.

### Reference parity (O21.v2a2)

The collaborator's cold-discovery campaign, **O21.v2a2**, is the template: slices (10, 21),
thresholds [8.57, 20.23, 47.49] mV, plain val NLL −40,162. Note O22 is a 100-epoch bias
fine-tune with slices and thresholds *frozen*, and O24 a different experiment; neither is the
template. Our `PairLatticeRouterLayer` is byte-identical to theirs. Three settings were
adopted on review (2026-12-01):

| Setting | Was | Now | Why |
|---|---|---|---|
| Router smoothing | off | `smooth_logits=True`, sigma 4 -> 0 on a cosine over 3,000 ep, then exactly 0 | 2-D Gaussian blur in **pair** space, so neighbours of (11,26) are (10,27), (12,25). Stops the router committing while a cold head's reward is still noise. |
| Quantizer anneal | k 1 -> 67 across the whole fit | 1 -> 67 over 1,000 ep, then **held** | Measured on the old schedule: k was 2.6 at epoch 1,000 and 34 at 5,000, so the quantizer was still softening long after the router had committed. See `plot_k_anneal.py`. |
| Abort threshold | 1e5 | 1e12 | 1e5 is the *clipped*-loss plateau number. Under the unbounded v2 loss a legitimate spike tripped it, killing runs at 525–4,370 epochs and journalling them as healthy. |

**This rule is general, not specific to this arm:** any training of 1,000+ epochs should
anneal k over the first 1,000 epochs and hold. Ten other trainers in this repo still stretch
it across `fit(epochs=...)`, including `mdmm/2ns5ns/`, which produced the live thresholds.

### Running it

One trainer serves both time axes; `SOFTROUTER_N_SLICES` picks the TFRecord set, the model's
input shape and the campaign tag together so they cannot disagree.

```bash
SOFTROUTER_N_SLICES=101 SOFTROUTER_NO_DELAY=1 SOFTROUTER_SMOOTH_SIGMA0=4 SOFTROUTER_SMOOTH_EPOCHS=3000 SOFTROUTER_ANNEAL_EPOCHS=1000   nohup ./supervise_campaigns.sh > /dev/null 2>&1 &
```

`supervise_campaigns.sh` chains the 71-slice campaign, the 101-slice TFRecord build and the
101-slice campaign, deciding each phase from state on disk rather than from anything it
remembers, so re-running it after a session-pod cull resumes instead of restarting. It is the
single recovery command. Two guards matter: it will not start an orchestrator while trainers
already hold every concurrency slot, and `live_trainer_seeds()` in the orchestrator refuses to
resume a seed that already has a live process. Orphaned trainers survive their orchestrator
(they reparent to PID 1) and the journal cannot tell "still running" from "interrupted", so
without those guards a restart starts a second process writing the same checkpoint directory.

See `RUN_101_SLICE.md` for the full procedure and the open window-cap question.

## The launch chain (wrapper2-3)

Each wrapper polls real, independently-observable state rather than each other, so launch order
doesn't matter. (There used to be a `wrapper4_part2p5_then_fallback_part2.py` that launched Stage 2.5
and fell back to Stage 2 only if Stage 2.5 exhausted its retries — removed now that Stage 2 already
has a good result and won't be rerun as a fallback; going forward Stage 2 is run before Stage 2.5,
not after.)

## Data generator: v3 and `digitize`

All current scripts import `DG.OptimizedDataGenerator_v3`. v3 is a strict superset of v2p5 — it adds
opt-in `digitize`/`digitize_thresholds`/`digitize_levels` params (default off) implementing a real
`tf.raw_ops.Bucketize` hard step-function digitizer, applied in `__getitem__` after `quantize`. This
is what Stages 1.5/2/2.5 use to apply the frozen thresholds; Stage 1 instead digitizes inside the
model via the trainable `SoftQuantizeLayer`.

## Stopping/retry logic (Stages 1.5/2/2.5)

Each training attempt is governed by two independent, non-overlapping checks:
- **`AbortOnStuck`** (das's original design): aborts if `val_loss` stays above `1e5` for `patience`
  consecutive epochs, or goes non-finite — a pure divergence guard.
- **Floor gate**: after `EarlyStopping` (patience=100) ends an attempt, the run is only accepted if
  `best_val_loss` clears `GOOD_VAL_LOSS_THRESHOLD = -10000.0`; otherwise it's retried with a new
  seed, same as an `AbortOnStuck` abort. Calibrated against a real historical QConv2D reference
  (`HG_Convolution_train_model_conv2D.ipynb`, das's own, converges to -15,000 to -20,000) —
  deliberately lenient for now, to be tightened once Stage 2.5 has its own real reference.

This design replaced an earlier "stuck-at-init escape-window" check that lived inside `AbortOnStuck`
itself. That check only ever asked "did the loss move," never "is the loss any good" — a single
noisy dip counted as a permanent pass even if the run immediately reconverged to the same bad
plateau (this happened for real: QConv2D fp `4e4c3f5a` "escaped" at epoch 1, refroze by epoch 5, and
got accepted at epoch 52 with `best_val_loss=97154.6` — barely different from the runs correctly
flagged as stuck). The floor gate judges the actual achieved value instead of its trend, which no
trend-based check (this one, or `EarlyStopping` itself) can express.

## Status / known gaps

- **Stage 2.5 (QConv2D), corr_noise**: ~~stuck~~ **fixed, but not yet rerun.** The blocker was the
  Keras 2/3 issue (see [Results](#stage-25-qconv2d-root-caused-and-fixed)), proven fixed on the
  no-noise twin. The two noisy Stage 2.5 scripts still need `TF_USE_LEGACY_KERAS=1` added and
  relaunching — this is the single highest-value next run, and should complete the results table.
- **1ns/6ns**: has Stage 1 threshold-search results (both MDMM and non-MDMM) but Stages 1.5/2/2.5
  haven't been run for this case yet. The MDMM Stage-1 campaign orchestrator
  (`mdmm/1ns6ns/run_orchestrator_1ns6ns_mdmm.py`) is built but not launched.
- **Comparison plot**: `plotting/comparison_stage2_stage3/` still covers only Stage 1.5 vs Stage 2.
  `plotting/residual_comparison/` now includes Stage 2.5 (no-noise, `e61b24cc`) as the
  `4-quantized` variant, a full `pixelav_matched` condition (ViT/plain-Conv2D/QConv2D on the
  `raw_pixelAV_training/` pipeline, no-noise only), and the two comparator-delay conditions,
  alongside the existing `pixelav`/`frontend`/`no_noise` ones. Which of the three layouts to keep
  for the delay rows is undecided.
- **Comparator delay**: pass-through done against frozen Stage 2/2.5 weights (see `delays/`).
  Position largely recovers once the readout is advanced by the median delay; angles do not, staying
  about 5.8x baseline at every shift. Retraining on the delayed data has not been attempted, and LUT
  column 975, which carries 68 % of the delayed pixels, still misbehaves near threshold.
- **`plotting/plot_ymidplane_containment_2ns5ns.py`**: standalone diagnostic (not part of any
  stage's eval loop) confirming that the contained-cluster selection itself, not the `|cotBeta|<2`
  cut, skews surviving cotBeta negative and — via the fixed `y-midplane = y-entry - 50*cotBeta`
  relation (`z-entry` is a dataset-wide constant `100` for this dataset too) — pushes mean
  `y-midplane` positive after containment. Same effect as documented for the pixelAV-matched
  subsample in `filter_subsample_pixelav.py`'s docstring, confirmed here to also hold for this
  dataset's own `contained/` source.
- **SoftRouter (`mdmm/softrouter/`)**: the 101-slice reference-parity campaign is **running**,
  3 of 3 seeds at anchor 8-10 with best val -40,744...-40,866, against the reference parent's
  -40,162 at (10, 21). Seeds 4 and 5 have not been drawn yet. Three things are open:
  - **The second slice may not be determined at all.** Every run across every campaign pins the
    partner at the last slice on the axis (69/70 of 71, 100 of 101), and always past slice 62
    where the auto-zero window ends. `min(levels, cap)` returns the capped window peak for any
    late slice once the cap binds, so slices 62+ may be degenerate: identical output, no
    gradient between them, and the router drifts to the boundary. The reference, which has no
    window cap, chose slice **21**. Until this is tested on a finished checkpoint, the honest
    claim is "anchor at slice 10, partner anywhere past the window", not "[10, 100]". The test
    is cheap: one batch, measure how often the cap binds at the second slot, compare the
    digitized output for slot 62 / 66 / 70.
  - **Threshold draws still cost ~4 seeds in 5.** Under the unclipped v2 loss a first threshold
    above ~30 mV (534 e-) digitizes the cluster to near-zero and the likelihood goes non-finite
    on epoch one; 18 seeds separated with no overlap. The reference draws from a *wider* window
    (25-160 mV) with the same loss, so this is unexplained rather than understood. Band left at
    [12, 160] deliberately: a dead seed costs ~10 minutes, so the campaign just cycles.
  - **The anneal rule is unapplied elsewhere.** Ten trainers still stretch k across the full
    fit (`mdmm/2ns5ns/`, `mdmm/1ns6ns/`, five `train_vit_part1_*`, two in
    `raw_pixelAV_training/`), most at 5,000 epochs. That includes the campaign that produced
    the live 2ns/5ns thresholds.
- **Deferred renames**: the live SoftRouter campaign still writes `router71_delay_runs.jsonl`
  and `median_thresholds_router71_delay.json`, and the pre-2026-12-02 campaign directories keep
  the `trained_models_router71_delay_mdmm_*` prefix. Renaming either mid-campaign breaks resume,
  so it waits for the campaign to end. New campaigns already use `trained_models_softrouter_mdmm*`
  and `{N}slice_softrouter_mdmm_*`.
- **`ADC_effect_training/wrong_qconv_fixes/`**: untracked (gitignored) archive of the superseded QConv2D fix attempts —
  the warm-start script and its eval, the reverted `losses/loss.py` dead-zone patch, and the eval
  outputs of the stuck runs. Kept locally for reference; deliberately not part of the repo.

### Fingerprint collision (cosmetic, not a bug)

`rnd_thr_noise_corr_contained_1ns6ns` and `rnd_thr_noise_corr_contained_2ns5ns` (the plain,
non-MDMM Stage-1 threshold-search campaigns) share all 5 run fingerprints
(`dee839bb, 094f9cc3, a43ed7b9, 583866ca, 3b9c78f7`) — both orchestrators hardcode the same seed
pool (`np.random.default_rng(20260627)`), so `run_index=N` always draws the same seed, and hence the
same fingerprint, in both. The underlying trained models are genuinely different (different
`time_stamps`, different final thresholds, different `best_val_loss`) — only the fingerprint
*labels* collide. A fingerprint alone is never enough to identify a run between these two specific
cases; the case/directory must always be specified too. MDMM orchestrators use `secrets.randbits(31)`
instead and are not affected.

## Truth labels

Every stage's regression target is `[x-midplane, y-midplane, cotAlpha, cotBeta]` — one quadruple per
event (per simulated particle track), not per pixel. `x-midplane`/`y-midplane` are the track
position extrapolated to the sensor's mid-depth (not the raw entry point):
```python
x-midplane = x-entry + cotAlpha * (thickness/2 - z-entry)
y-midplane = y-entry + cotBeta  * (thickness/2 - z-entry)
```
a more physically representative "true" hit position, since charge deposition is smeared across the
sensor thickness along the track. The model output is 14 numbers: the 4 means above, plus 10
lower-triangular Cholesky-factor elements of the 4×4 output covariance (`M11, M21, M22, M31, M32,
M33, M41, M42, M43, M44`), giving a well-posed covariance via `Σ = L·Lᵀ`.
