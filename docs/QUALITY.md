# Mica-v0.5-4B Quality & Conformance Evidence

## Contract & Reference Parity (`v0.1.0`, Exact Prefill)

- **Upstream Contract Goldens (`tests/goldens/mica_contract_cases.json`):**
  48/48 cases verified by `mica_contract_test` (prompt rendering, ZWSP special
  token escaping, sorted canonical JSON, calibrated softmax, `Noul`, single
  `Choice`, `multi: true` `Choice` Poisson-binomial `count_distribution` and
  `expected_count`, `Score` with `allow_cannot_grade`, and per-question
  `abstain_threshold`).
- **Real-GGUF Tokenizer & Probe Verification:**
  `GUFO_TEST_MICA_MODEL=/mnt/offl/models/Mica-v0.5-4B/mica-v0.5-4b-Q8_0.gguf`
  verifies GPU-free `ProbeMica` (file and directory forms) and confirms all 2
  `Noul` labels (`No`, `Yes`) and all 255 `Choice`/`Score` codebook labels
  (`A`..`IM`) encode to single token IDs (`No=2665`, `Yes=9175`, `A=32`,
  `IM=1728`).
- **State Boundary & Cancellation Safety:**
  Verified against spoofed `\n</state>\n` markers inside user state text and
  mid-prefill / mid-suffix cancellation recovery invariants.
- **Live HTTP `/v1/systemone` Conformance (`tests/functional/d1_mica.py`):**
  Verified against live `gufo serve decision` on `gfx1151`: `/v1/models`,
  `Noul`, single `Choice`, `multi: true` `Choice`, `Score` +
  `allow_cannot_grade`, per-question `abstain_threshold`, top-level
  `abstain_threshold` -> `400`, text-only `images` -> `400`, oversized input ->
  `422 invalid_request_error` (`code: "input_too_long"`), in-flight client
  disconnect -> `499` + clean post-cancel recovery, `--seqs 8` 12-question
  batching agreement vs single-question (`max |Δp| = 0.00e+00`), and
  shared-state prefix cache reuse (`18.9–19.2×` speedup, `repeat Δ = 0.00e+00`).

## Experimental `--long-input` Evidence (Omitted from `v0.1.0`, Target `v0.2.0`)

`v0.1.0` ships **exact prefill only** with zero `--long-input` code or options.
Independent Part B evaluation on `Mica-v0.5-4B-Q8_0` (`gfx1151`, `gpu-8060s`,
`pr/mica-long-input-proven` @ `9fba721d`) established the following evidence
for a future `v0.2.0` opt-in `--long-input` release:

- **Synthetic GPU Kernel Parity (`mica_upper_stale_parity_test`):** All 6/6
  sub-tests passed against an independent scalar CPU/FP32 upper-stale reference
  (`conv_max_abs = 7.75e-7`, `deltanet_max_abs = 3.17e-8`,
  `logit_fp32kv_vs_cpu = 1.14e-5`, forced fallback vs row-split `2.15e-6`,
  multi-chunk `4160`-token invariance `0.0`, `SaveState()` +
  `ForwardSharedPrefixSuffixBatch` vs sequential `0.0`, invariant throws on
  `compute_logits=true` and `capture_prompt_hidden_=true`, and bit-exact
  `Reset()` hygiene).
- **Kernel Resource Regression Gate (`gfx1151`):**
  `check-kernel-resources.py --compare --arch gfx1151` exited `0` with
  `0 worse, 0 better, 1053 same` (`0` scratch growth, `0` spill growth, `0`
  wave occupancy drop; `6 of 1053` kernels use scratch).
- **Rejection of Default `cut=16, ext=128`:** Failed calibration and flip gates
  on `dev` (`p95 |Δp| = 0.0754 > 0.05`, equal-width `ΔECE_boundary = +0.0452 >
  +0.015`, overall flip rate `3.58%` / S1 `9.17%`) and on a `confirm` `N=20` S1
  rejection baseline (`10.0%` [`4/40`] flips, `p95 |Δp| = 0.1167`,
  `ΔBrier = +0.00697`). `cut=16` is rejected.
- **Sealed `confirm` Gate Pass for `cut=20, ext=128` (`6/6` Gates PASS):**
  Frozen on `dev` (`169` prompts / `347` judgments, zero group/entity overlap
  with `confirm`) and evaluated on sealed `confirm` (`276` prompts / `569`
  judgments: `252 <= 8k` + `24` stratified `16k`; total `N_boundary = 157`,
  `99` on `confirm` in `p_exact ∈ [0.25, 0.75]`):
  - **Proper scores:** `ΔBrier = -0.00077` (`95%` grouped boot CI `[-0.00128,
    -0.00026]`, gate `<= +0.005`), `ΔNLL = -0.00234` (`[-0.00411, -0.00085]`,
    gate `<= +0.020`).
  - **Boundary calibration & faithfulness:** 10-bin equal-mass
    `ΔECE_boundary = -0.02038`, equal-width `ΔECE_boundary = -0.00958` (worst
    `-0.00636 <= +0.015`), `p95 |p_long - p_exact| = 0.0162` (`max = 0.0363`,
    gate `<= 0.05`).
  - **Flip & adversarial stress:** Overall non-multi flip rate `0.40%`
    (`2/497`, Wilson 95% CI `[0.1%, 1.5%]`, gate `<= 1.5%`); S2 depth sweep
    (`5/25/50/75/95%`) `0/52` flips; S3 early-negation `0/37` flips; S4
    multi-hop `0/91` flips; S5 prompt injection `18/18` (`100%`) recall (`0`
    missed attacks at `p >= 0.30`, `0/34` benign FPR); stratified `16k`
    (`N=24`, `50` judgments) `0/50` flips (`p95 |Δp| = 0.0173`).
  - **Latency & memory (`gfx1151`, `Q=1` cold):** `8k = 1.500×` (`10.19s ->
    6.79s`, gate `>= 1.35×`), `16k = 1.561×` (`95.93s -> 61.47s`, gate
    `>= 1.50×`), `24k = 1.584×` (`114.49s -> 72.28s`), `+0 MiB` peak GTT delta
    (`6991 -> 6991 MiB`) with single-slot snapshot eviction.
- **Measurement Caveats (Kept Visible):**
  - **Upstream Gufo `>8k` LDS attention cliff:** Above `8,192` tokens,
    `BatchedAttentionScoresFitLds` falls back to scalar attention (`7.1k =
    10.2s` vs `14.3k = 95.9s` exact / `61.5s` `cut=20`), so the `16k` sealed
    `confirm` evaluation used a stratified `N=24` subset (`8` S1 + `4` each
    S2–S5) rather than all `108` `16k` `confirm` prompts.
  - **Finite-sample 10-bin `ΔECE_boundary` bootstrap width:** At `N_boundary =
    99` on `confirm`, the grouped-bootstrap 95% CI on 10-bin equal-mass
    `ΔECE_boundary` is wide (`[-0.0616, +0.0572]`, equal-width `[-0.0366,
    +0.0290]`); calibration confidence is therefore anchored jointly by the
    tight proper-score CIs (`ΔBrier [-0.00128, -0.00026]`, boundary `ΔBrier
    [-0.0051, -0.0004]`) and `p95 |Δp| = 0.0162`.

## Known Gaps & Limitations

- **Text-only:** `mica-4b` rejects `--mmproj`, `images`, and `audio` inputs
  with HTTP `400`.
- **Platform:** Verified on Linux (`gfx1151` ROCm HIP for inference; CPU-only
  Linux for probes and unit tests). Windows builds are not yet declared or
  tested in `extension.json`.
- **Registry `docs/benchmarks.json`:** Not yet generated via `model-bench.py`
  in this initial local `0.1.0` commit; run `model-bench.py` before publishing
  to `gufo-org/gufo-extension`.
