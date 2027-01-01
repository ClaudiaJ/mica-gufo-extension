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
- **Gufo API floor:** `>= 0.3.157` (**stock upstream `gufo-org/gufo`**, zero
  fork patches required: uses merged `#2747` `<gufo/ext/ggml_dequant.hpp>`,
  `#2758` `DecideCancellable` / `400 context_length_exceeded`, `#2759`
  `gufo::qwen_hip` export, and `#2760` 16-head WMMA FlashAttention).

## Features (v0.3.0)

- **100% stock-upstream exact prefill** with `{16, 4, 256}` WMMA FlashAttention
  (`19.58×` speedup at 14.3K tokens on `gfx1151`) and host-decoded 257-row
  codebook scoring (`No`/`Yes` + `A..IM`, via promised `gufo::quant::DequantizeRow`
  and `CopyLastHidden()`) — zero wasted 248K-vocab GPU matmul work.
- Two-tier exact prefix caching: fixed system-header snapshot + shared `<state>`
  snapshot across questions and across consecutive requests sharing or growing
  the same state.
- Full `/v1/systemone` primitives: `Noul`, single `Choice`, `multi: true`
  `Choice` (with exact Poisson-binomial `count_distribution` and
  `expected_count`), `Score` (with optional `allow_cannot_grade`), per-question
  `abstain_threshold`, and `--calibration` JSON (`temperature` + optional
  `noul_logit_bias`).
- Structured HTTP error & cancellation handling: `400` on invalid requests
  (including top-level `abstain_threshold` and `code: "context_length_exceeded"`
  when rendered prompt exceeds context), and `499` on cooperative in-flight
  client cancellation.
- Strict ZWSP special-token escaping and exact `</state>` boundary tracking.
- *(Experimental `--long-input` approximate upper-layer prefill lives on the
  isolated `experimental/long-input` branch.)*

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

- `0.3.0`: **100% stock-upstream Gufo (`>= 0.3.157`)** — zero fork patches;
  host-decoded 257-row codebook scoring via promised `gufo::quant::DequantizeRow`
  + `CopyLastHidden()`, upstream WMMA-16 exact prefill (`#2760`), and `400
  context_length_exceeded` (`#2758`). Experimental `--long-input` moved to the
  `experimental/long-input` branch.
- `0.2.0`: Added opt-in `--long-input` (`cut=20, ext=128`) + incremental
  `long_start` caching (preserved on `experimental/long-input`).
- `0.1.0`: Initial standalone external extension ported from `pr/mica-v05-4b`
  with pure public-API GPU-free probe, static + Linux module builds, and live
  `/v1/systemone` conformance suite (`tests/functional/d1_mica.py`).
