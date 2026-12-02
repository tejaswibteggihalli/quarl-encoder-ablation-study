# Quarl Encoder Ablation: Results and Evidence

This report distinguishes completed, reproducible run artifacts from smoke
tests, notebook-only observations, legacy files, and missing evidence. It
does not treat every encoder as having a completed result.

## Study protocol

The intended comparison trains each encoder for 100 PPO iterations on
`tof_5` using seed 1, then runs a 240-second search with the iteration-0
control and final checkpoint on `tof_5`, plus the final checkpoint on five
held-out circuits. The code is pinned to Quarl commit `bee485f5`; searches
record the GPU, CPU, and vCPU count. The five encoders are QGNN, QGIN, QGAT,
QTransformer, and QTransformerDepth.

All models use four encoder layers and 128-dimensional hidden/output
representations. Training uses the `tdg_ft` PPO configuration and the
`h`, `cx`, `t`, `tdg`, and `x` gate set. Encoder parameter counts are recorded
with each completed run because model sizes differ substantially. See the
[encoder guide](../../docs/ENCODER_GUIDE.md) for implementation details.

## Evidence status

| Encoder / artifact | Status | Interpretation |
| --- | --- | --- |
| QGIN, seed 1 | Complete; standalone result JSON and recovered training metadata | One verified run. See the table below. |
| QGIN, seed 2 | Complete 100-iteration run and benchmarks in saved notebook output; no standalone JSON/checkpoint/logs | Supplementary evidence. The reported count includes model buffers; CPU/vCPU metadata is missing. |
| QGNN, seed 1 | Interrupted again when Colab disconnected the resumed T4 runtime; same-account GPU reconnect was refused due to usage limits | No final result. The latest output showed 36/100 local checkpoint files after 250.6 minutes; this is not a total-iteration count. |
| QGAT, seed 0 | Three-iteration smoke test | Pipeline check, not a study result. |
| QGAT, seed 1 | Not yet run | No result available. |
| QTransformer | No completed local result artifact found | Do not infer a result from the user-reported existence of results elsewhere. |
| QTransformerDepth | Legacy JSON only; provenance is incomplete | Unverified and not comparable to the pinned study. |

The QGNN and QGAT runs must finish before this report can be treated as a
completed seed-1 comparison. Transformer training is not part of the current
resume queue and must not be rerun as part of this recovery.

The first QGNN resume started from `iter_50.pt`; Colab later terminated that
runtime at its maximum duration and the same account could not immediately
reconnect to a GPU. Its last visible progress display showed 40/100 local
checkpoint files after 272.5 resumed minutes, which is not a total-iteration
count. On the alternate Colab tab, Drive access was restored and the QGNN
folder contained `iter_0.pt`, `iter_50.pt`, and `iter_60.pt`. The queue
verified resuming from `iter_60.pt` at iteration 61 on a T4. Colab later
disconnected that runtime at its maximum duration after 250.6 minutes; its
last output showed 36/100 local checkpoint files. A same-account GPU
reconnect was refused due to usage limits. The latest Drive checkpoint from
that session has not been independently verified, and there is no final result.

## Verified QGIN seed-1 run

Training completed in 52.1 minutes on a Colab Tesla T4 (15,360 MiB) with two
vCPUs. Training weights came from commit
`57287517a2c4ef989806ebc17e637ab0a1c4062c`; the training code and settings
match the frozen benchmark source `bee485f5`. Benchmarks ran at `bee485f5`.
The checkpoint contains 120,960 encoder parameters and 1,080,064 total
actor-critic parameters.

| Checkpoint / circuit | Original gates | Best gates | Reduction |
| --- | ---: | ---: | ---: |
| Iteration 0 / `tof_5` control | 105 | 105 | 0.0% |
| Final / `tof_5` | 105 | 81 | 22.9% |
| Final / `barenco_tof_3` | 58 | 46 | 20.7% |
| Final / `barenco_tof_4` | 114 | 98 | 14.0% |
| Final / `vbe_adder_3` | 150 | 114 | 24.0% |
| Final / `rc_adder_6` | 200 | 200 | 0.0% |
| Final / `mod_red_21` | 278 | 258 | 7.2% |

The `barenco_tof_3` search is close to saturation: earlier smoke evidence
found that even the untrained checkpoint could reach 52 gates. A low count
therefore does not by itself establish a strong learning effect.

## Supplementary QGIN seed-2 notebook run

The saved notebook reports a completed 100-iteration seed-2 run on commit
`bee485f5`, with 60.1 minutes of training. This evidence is complete in the
notebook output but lacks a standalone result JSON, checkpoint, and full logs.
The notebook reports a Tesla T4 but does not record CPU/vCPU details.

| Checkpoint / circuit | Original gates | Best gates | Reduction |
| --- | ---: | ---: | ---: |
| Iteration 0 / `tof_5` control | 105 | 105 | 0.0% |
| Final / `tof_5` | 105 | 75 | 28.6% |
| Final / `barenco_tof_3` | 58 | 46 | 20.7% |
| Final / `barenco_tof_4` | 114 | 90 | 21.1% |
| Final / `vbe_adder_3` | 150 | 112 | 25.3% |
| Final / `rc_adder_6` | 200 | 190 | 5.0% |
| Final / `mod_red_21` | 278 | 270 | 2.9% |

This is not pooled with seed 1 because its CPU/vCPU comparability cannot be
verified and there is no checkpoint to validate the inferred parameter count.

## Other observations and caveats

- The QGIN seed-2 notebook reports 1,082,894 state-dict tensors, unlike the
  verified seed-1 count of 1,080,064 trainable parameters. The difference is
  exactly 2,830 non-parameter buffers
  (BatchNorm running statistics/counters and fixed epsilon buffers), so the
  inferred trainable count matches seed 1. This inference is not independently
  verifiable without the checkpoint. The notebook shows a T4 but does not
  record CPU/vCPU details; the standalone JSON, checkpoint, and full logs were
  not found. Keep this notebook-only result separate and do not pool
  timing-sensitive results with seed 1.
- The QGAT seed-0 artifact is only a three-iteration smoke test. It did not
  improve `tof_5` (105 to 105) or `barenco_tof_3` (58 to 58); it is not a
  completed training result.
- The QTransformerDepth legacy JSON claims seed 1 and 100 iterations, with
  `tof_5` 105 to 101 for its iteration-0 control and 105 to 103 for its final
  checkpoint. It lacks weights, logs, platform and hardware metadata, and
  held-out results; its provenance and comparability cannot be verified.
- No completed local QTransformer result was found. Saved QTransformer
  notebooks had no execution outputs. Existing Transformer results should be
  added only after their original files and provenance are located; do not
  rerun training merely to fill the gap.
- These are single-seed observations. They cannot establish statistical
  significance, seed-to-seed variance, or general superiority of an encoder.
- Searches are time-bounded rather than step-bounded; a faster CPU can explore
  more candidates within the same 240 seconds. Hardware and circuit coverage
  are limited, and parameter counts differ across encoders.

## Provenance and files

The verified QGIN seed-1 JSON is retained in `results/`. The archived QGIN
seed-2 output was found in the saved `PPO_QGIN_final.ipynb` notebook
(SHA-256:
`7451243e429ee097fac182fdec05ed7b73cd6fb1bf1d3742bd82e595c35599ec`).
The parameter-count mismatch is explained by the difference between counting
trainable parameters and summing all state-dictionary tensors; the seed-2
trainable count is inferred, not independently checkpoint-verified.
Duplicate QGIN seed-1 and QTransformerDepth JSON files were present on the
Windows partition and USB drive. Raw notebook outputs and environment logs are omitted; the curated JSON
evidence and source hashes are retained instead. The Drive tabs for the other
Google accounts redirected to sign-in, so those accounts' files could not be
inspected; no credentials were entered.

The implementation used for the pinned experiment is in the
[`tejaswi` branch at commit `bee485f5`](https://github.com/tejaswibteggihalli/quarl-encoder-ablation-study/commit/bee485f5d908d8cef60a8ce74aeb662ce3bc458e).
Do not modify the results to imply that all five encoders completed.

## Attribution and license

This repository is a fork of [Quarl](https://github.com/quantum-compiler/Quarl)
and includes [Quartz](https://github.com/quantum-compiler/quartz). The existing
Apache-2.0 license and upstream notices are preserved. Quartz is described in
Mingkuan Xu et al., [“Quartz: Superoptimization of Quantum Circuits”,
PLDI 2022](https://arxiv.org/abs/2204.09033). The encoder-ablation results
are supplementary research materials and are not attributed to the upstream
authors.
