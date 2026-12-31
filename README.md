# Mica Gufo Extension (`mica`)

Out-of-tree [Gufo](https://github.com/gufo-org/gufo) decision extension for
**Mica-v0.5-4B** (dense Qwen3.5-4B architecture, `gguf:mica`) serving the
`/v1/systemone` HTTP API and `gufo decide` CLI.

- **Maintainer:** Claudia Justice Kane (`ClaudiaJ`)
- **License:** Apache-2.0 (see [LICENSE](LICENSE))
- **Provider ID:** `mica-4b` (`capability: decision`, keys: `["gguf:mica"]`,
  model IDs: `["mica-v0.5-4b", "mica-v0.5:4b"]`)
- **Platforms:** Linux (`gfx1151` / ROCm HIP for inference; CPU-only builds
  compile GPU-free probes and contract tests and report `mica-4b` as
  `available=false`)
- **Gufo API floor:** `>= 0.3.156` (`pr/decision-api-errors-cancel` +
  `pr/qwen-hip-export` + `pr/qwen-upper-stale-prefill`, plus `pr/qwen-wmma-16h`
  for `{16, 4, 256}` WMMA FlashAttention, depending on in-tree `qwen`)

## Features (v0.2.0)

- Exact single-pass prefill + packed 257-row codebook (`No`/`Yes` + `A..IM`)
  with `ComputeSubsetLogits` for zero wasted vocab matmul work.
- Opt-in `--long-input` upper-stale prefill (`cut=20, ext=128` for prompts over
  1,024 tokens) with single-slot bounded snapshot VRAM and incremental
  `long_start` caching for growing multi-turn transcripts (`4.16×–4.83×`
  per-turn speedup, `0.00e+00` delta vs cold).
- Two-tier prefix caching: fixed system-header snapshot + shared `<state>`
  snapshot across questions and across consecutive requests sharing the same
  state.
- Shared-prefix parallel suffix batching (`--seqs N`, default `8`; `1` disables
  batching) via `ForwardSharedPrefixSuffixBatch`.
- Full `/v1/systemone` primitives: `Noul`, single `Choice`, `multi: true`
  `Choice` (with exact Poisson-binomial `count_distribution` and
  `expected_count`), `Score` (with optional `allow_cannot_grade`), per-question
  `abstain_threshold`, and `--calibration` JSON (`temperature` + optional
  `noul_logit_bias`).
- Structured HTTP error & cancellation handling: `400` on invalid requests
  (including top-level `abstain_threshold`), `422 invalid_request_error`
  (`code: "input_too_long"`) when rendered prompt exceeds context, and `499` on
  cooperative in-flight client cancellation.
- Strict ZWSP special-token escaping and exact `</state>` boundary tracking.

## Model Weights

Mica-v0.5-4B weights are distributed separately under their own upstream model
license and are not bundled in this repository. Point `gufo serve decision` or
`gufo decide` at either a direct `.gguf` path (e.g. `mica-v0.5-4b-Q8_0.gguf`)
or a directory containing a single `*mica*.gguf` file.

## Building with Gufo

### CPU-only (probes + contract tests)

```sh
cmake -B build-cpu -DENGINE_ENABLE_HIP=OFF -DBUILD_TESTING=ON \
  -DGUFO_EXTENSIONS="qwen;mica" \
  -DGUFO_EXTENSION_DIRS=/path/to/mica-gufo-extension
cmake --build build-cpu --target gufo mica_contract_test --parallel
ctest --test-dir build-cpu -R mica_contract_test --output-on-failure
# or directly: ./build-cpu/extensions/build/mica/build/mica_contract_test
./build-cpu/gufo diagnose --section extensions --json
```

### GPU static (ROCm / `gfx1151`)

```sh
cmake -B build-gpu -DENGINE_ENABLE_HIP=ON -DGPU_TARGETS=gfx1151 \
  -DBUILD_TESTING=ON \
  -DGUFO_EXTENSIONS="qwen;mica" \
  -DGUFO_EXTENSION_DIRS=/path/to/mica-gufo-extension
cmake --build build-gpu --target gufo mica_contract_test --parallel
GUFO_TEST_MICA_MODEL=/path/to/mica-v0.5-4b-Q8_0.gguf \
  ./build-gpu/extensions/build/mica/build/mica_contract_test
```

### Linux loadable module (`gufo-ext-mica.so` / `gufo extension install`)

```sh
cmake -B build-mod -DENGINE_ENABLE_HIP=ON -DGPU_TARGETS=gfx1151 \
  -DGUFO_EXTENSIONS="qwen;mica" \
  -DGUFO_EXTENSION_DIRS=/path/to/mica-gufo-extension \
  -DGUFO_EXTENSION_MODULES=mica
cmake --build build-mod --target gufo gufo_ext_module_mica --parallel

# Or install directly into a Gufo extension store via the SDK:
./build-mod/gufo extension install /path/to/mica-gufo-extension --yes
./build-mod/gufo diagnose --section extensions --json
```

## Serving & Conformance Test

```sh
./build-gpu/gufo serve decision \
  --model /path/to/mica-v0.5-4b-Q8_0.gguf \
  --context 32768 --seqs 8 --port 8080

python3 tests/functional/d1_mica.py --url http://127.0.0.1:8080
```

## Documentation & Known Limits

- [Benchmarks](docs/BENCHMARKS.md) · [Benchmark config](docs/artifacts/bench.json)
- [Quality & Known Limits](docs/QUALITY.md)
- Text-only decision model (`--mmproj`, image, and audio payloads are rejected
  with HTTP `400`).
- `--long-input` approximate upper-layer prefill is intentionally omitted from
  `v0.1.0` (exact prefill only); see [QUALITY.md](docs/QUALITY.md) for the
  `cut=20, ext=128` verification evidence targeting a future `v0.2.0` release.

## Release History

- `0.1.0`: Initial standalone external extension ported from `pr/mica-v05-4b`
  with pure public-API GPU-free probe, static + Linux module builds, and live
  `/v1/systemone` conformance suite (`tests/functional/d1_mica.py`).
