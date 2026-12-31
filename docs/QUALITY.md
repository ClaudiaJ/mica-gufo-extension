# Mica-v0.5-4B Quality & Conformance Evidence

## Contract & Reference Parity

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
  (`A`..`IM`) encode to single token IDs.
- **State Boundary & Cancellation Safety:**
  Verified against spoofed `\n</state>\n` markers inside user state text and
  mid-prefill / mid-suffix cancellation recovery invariants.
- **Live HTTP `/v1/systemone` Conformance (`tests/functional/d1_mica.py`):**
  Verified against live `gufo serve decision` on `gfx1151`: `Noul`, single
  `Choice`, `multi: true` `Choice`, `Score` + `allow_cannot_grade`,
  per-question `abstain_threshold`, top-level `abstain_threshold` -> `400`,
  oversized input -> `422 invalid_request_error` (`code: "input_too_long"`),
  in-flight client disconnect -> `499` + clean post-cancel recovery, `--seqs 8`
  batching agreement vs `--seqs 1`, and shared-state prefix cache reuse.

## Known Gaps & Limitations

- **Text-only:** `mica-4b` rejects `--mmproj`, `images`, and `audio` inputs
  with HTTP `400`.
- **Platform:** Verified on Linux (`gfx1151` ROCm HIP for inference; CPU-only
  Linux for probes and unit tests). Windows builds are not yet declared or
  tested in `extension.json`.
- **Approximate `--long-input` omitted from v0.1.0:** Earlier exploratory
  measurements showed `5.12–12.40 pp` boundary-ECE drift on uncertain prompts,
  so `--long-input` is held back until synthetic GPU parity, kernel-resource
  checks, and sealed boundary-ECE / proper-score confirmation gates pass.
- **Registry `docs/benchmarks.json`:** Not yet generated via `model-bench.py`
  in this initial local `0.1.0` commit; run `model-bench.py` before publishing
  to `gufo-org/gufo-extension`.
