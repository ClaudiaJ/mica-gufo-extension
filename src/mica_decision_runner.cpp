#include "src/mica_decision_runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/families/qwen/models/qwen/executor.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <limits>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "src/mica_codebook.hpp"
#include "src/mica_contract.hpp"
#include "src/mica_probe.hpp"

namespace gufo::models::qwen::mica {
namespace {

constexpr std::string_view kStateEndMarker = "\n</state>\n";
constexpr std::size_t kInFlightCancelMinTokens = 256;
constexpr std::uint32_t kDefaultMaxContext = 32768;
constexpr std::size_t kLongInputMin = 1024;
constexpr std::uint32_t kLongInputCut = 20;
constexpr std::size_t kLongInputExt = 128;
constexpr std::size_t kDefaultSeqs = 8;

struct UpperStaleGuard {
  hip::QwenGpuExecutor* executor;
  explicit UpperStaleGuard(hip::QwenGpuExecutor* exec, std::uint32_t cut)
      : executor(exec) {
    executor->SetUpperStaleCut(cut);
  }
  ~UpperStaleGuard() { executor->SetUpperStaleCut(0); }
  UpperStaleGuard(const UpperStaleGuard&) = delete;
  UpperStaleGuard& operator=(const UpperStaleGuard&) = delete;
};

struct HipDeleter {
  void operator()(void* ptr) const noexcept {
    if (ptr != nullptr) {
      (void)hipFree(ptr);
    }
  }
};

struct CancellationGuard {
  hip::QwenGpuExecutor* executor;
  explicit CancellationGuard(hip::QwenGpuExecutor* exec,
                             const std::function<bool()>& check)
      : executor(exec) {
    executor->SetCancellationCheck(check);
  }
  ~CancellationGuard() { executor->SetCancellationCheck({}); }
  CancellationGuard(const CancellationGuard&) = delete;
  CancellationGuard& operator=(const CancellationGuard&) = delete;
};

std::size_t CommonPrefixLen(
    const std::vector<std::vector<tokenization::TokenId>>& sequences) noexcept {
  if (sequences.empty())
    return 0;
  std::size_t shortest = sequences[0].size();
  for (std::size_t i = 1; i < sequences.size(); ++i) {
    shortest = std::min(shortest, sequences[i].size());
  }
  for (std::size_t pos = 0; pos < shortest; ++pos) {
    const auto tok = sequences[0][pos];
    for (std::size_t i = 1; i < sequences.size(); ++i) {
      if (sequences[i][pos] != tok)
        return pos;
    }
  }
  return shortest;
}

class MicaDecisionRunner final : public ext::DecisionRunner {
public:
  MicaDecisionRunner(
      std::shared_ptr<const hip::QwenGpuModel> model,
      std::unique_ptr<hip::QwenGpuExecutor> executor,
      std::array<tokenization::TokenId, 2> noul_token_ids,
      std::array<tokenization::TokenId, kMaxCandidates> option_token_ids,
      std::unique_ptr<void, HipDeleter> d_codebook_weights,
      core::GgmlType output_weight_type, std::size_t codebook_row_bytes,
      std::vector<tokenization::TokenId> header_tokens,
      MicaCalibration calibration, std::uint32_t max_context, bool long_input,
      std::uint32_t long_input_cut, std::size_t seqs)
      : model_(std::move(model)),
        executor_(std::move(executor)),
        noul_token_ids_(noul_token_ids),
        option_token_ids_(option_token_ids),
        d_codebook_weights_(std::move(d_codebook_weights)),
        output_weight_type_(output_weight_type),
        codebook_row_bytes_(codebook_row_bytes),
        header_tokens_(std::move(header_tokens)),
        calibration_(calibration),
        max_context_(max_context),
        long_input_(long_input),
        long_input_cut_(long_input_cut),
        seqs_(seqs) {}

  [[nodiscard]] bool Multimodal() const override { return false; }

  [[nodiscard]] std::string ModelId() const override { return "mica-v0.5-4b"; }

  [[nodiscard]] json::Value Decide(const json::Value& request) override {
    return DecideCancellable(request, {});
  }

  [[nodiscard]] json::Value DecideCancellable(
      const json::Value& request,
      const std::function<bool()>& is_cancelled) override {
    const auto t0 = std::chrono::steady_clock::now();
    const auto check_cancelled = [&] {
      if (is_cancelled && is_cancelled()) {
        throw ext::DecisionCancelledError("decision request cancelled");
      }
    };
    const auto parsed = ParseSystemOneRequest(request);

    std::vector<const JudgmentRow*> all_rows;
    all_rows.reserve(parsed.plain_rows.size() + parsed.expanded_rows.size());
    for (const auto& r : parsed.plain_rows)
      all_rows.push_back(&r);
    for (const auto& r : parsed.expanded_rows)
      all_rows.push_back(&r);

    const auto& tokenizer = model_->GetTokenizer();
    const tokenization::TokenizerOptions tok_opts{
        .add_bos = false, .add_eos = false, .parse_special_tokens = true};

    std::vector<std::string> rendered;
    std::vector<std::size_t> state_end_offsets;
    std::vector<std::vector<tokenization::TokenId>> prompts;
    rendered.reserve(all_rows.size());
    state_end_offsets.reserve(all_rows.size());
    prompts.reserve(all_rows.size());
    for (const auto* row : all_rows) {
      check_cancelled();
      auto built = RenderMicaPromptWithBoundary(*row);
      auto ids = tokenizer.Encode(built.text, tok_opts);
      if (ids.empty()) {
        throw std::invalid_argument("rendered prompt tokenized to empty");
      }
      if (ids.size() > max_context_) {
        throw ext::DecisionInputTooLongError(
            "Input exceeds max_context (" + std::to_string(ids.size()) + " > " +
            std::to_string(max_context_) + "); evidence was not truncated");
      }
      rendered.push_back(std::move(built.text));
      state_end_offsets.push_back(built.state_end_offset);
      prompts.push_back(std::move(ids));
    }

    // Usage counts shared prefix once across all rows in this call.
    std::size_t usage_common = 0;
    if (prompts.size() > 1) {
      usage_common = CommonPrefixLen(prompts);
    }
    std::size_t input_tokens = 0;
    for (const auto& p : prompts)
      input_tokens += p.size();
    if (prompts.size() > 1) {
      input_tokens -= usage_common * (prompts.size() - 1);
    }

    // Deduplicate identical (tokens, label_count, kind) rows within the call.
    struct RowKey {
      std::vector<tokenization::TokenId> tokens;
      std::size_t label_count;
      JudgmentKind kind;
      bool operator<(const RowKey& other) const {
        if (kind != other.kind)
          return kind < other.kind;
        if (label_count != other.label_count)
          return label_count < other.label_count;
        return tokens < other.tokens;
      }
    };
    std::map<RowKey, std::size_t> seen;
    std::vector<std::size_t> unique_indices;
    std::vector<std::size_t> source_map;
    source_map.reserve(all_rows.size());
    for (std::size_t i = 0; i < all_rows.size(); ++i) {
      const std::size_t label_count = all_rows[i]->kind == JudgmentKind::kNoul
                                          ? 2U
                                          : all_rows[i]->candidates.size();
      RowKey key{prompts[i], label_count, all_rows[i]->kind};
      auto [it, inserted] = seen.emplace(std::move(key), unique_indices.size());
      if (inserted)
        unique_indices.push_back(i);
      source_map.push_back(it->second);
    }

    std::vector<std::vector<tokenization::TokenId>> unique_prompts;
    std::vector<std::size_t> unique_lengths;
    unique_prompts.reserve(unique_indices.size());
    unique_lengths.reserve(unique_indices.size());
    std::size_t min_len = prompts[unique_indices[0]].size();
    for (const std::size_t idx : unique_indices) {
      min_len = std::min(min_len, prompts[idx].size());
      unique_prompts.push_back(prompts[idx]);
      unique_lengths.push_back(prompts[idx].size());
    }
    const std::size_t limit = min_len > 0 ? (min_len - 1) : 0;
    const std::size_t state_cut = ComputeStateCut(
        rendered[unique_indices[0]], state_end_offsets[unique_indices[0]],
        unique_prompts, limit, tokenizer, tok_opts);
    const bool matches_header = MatchesHeader(unique_prompts[0], limit);
    const auto partition = PartitionLongInputBatch(
        long_input_, matches_header, header_tokens_.size(), state_cut,
        unique_lengths, kLongInputMin, kLongInputExt);

    std::vector<std::vector<double>> unique_dists(unique_indices.size());
    std::vector<float> candidate_logits;
    bool in_prefix_prep = false;
    const auto recover_cancelled = [&] {
      switch (ResolveCancelRecovery(in_prefix_prep, pinned_len_)) {
        case MicaCancelRecovery::kInvalidateAndReset:
          InvalidateCaches();
          executor_->Reset();
          break;
        case MicaCancelRecovery::kRestorePinnedState:
          executor_->RestoreState();
          break;
        case MicaCancelRecovery::kResetExecutor:
          executor_->Reset();
          break;
      }
    };
    try {
      const bool use_codebook = d_codebook_weights_ != nullptr;
      const auto* option_weights =
          use_codebook
              ? static_cast<const std::uint8_t*>(d_codebook_weights_.get()) +
                    (2U * codebook_row_bytes_)
              : nullptr;
      const std::size_t max_batch = executor_->GetMaxPromptBatch();

      const auto run_group = [&](const std::vector<std::size_t>& group_u,
                                 std::size_t group_long_start) {
        if (group_u.empty())
          return;
        check_cancelled();
        std::vector<std::vector<tokenization::TokenId>> group_prompts;
        group_prompts.reserve(group_u.size());
        std::size_t group_min_len = prompts[unique_indices[group_u[0]]].size();
        for (const std::size_t u : group_u) {
          const auto& p = prompts[unique_indices[u]];
          group_min_len = std::min(group_min_len, p.size());
          group_prompts.push_back(p);
        }
        const std::size_t group_limit =
            group_min_len > 0 ? (group_min_len - 1) : 0;
        const std::size_t group_shared =
            group_prompts.size() > 1
                ? std::min(CommonPrefixLen(group_prompts), group_limit)
                : 0;
        const std::size_t group_state_cut =
            state_cut <= group_limit ? state_cut : 0;

        in_prefix_prep = true;
        const std::size_t pin_len = PreparePrefix(
            group_prompts[0], group_prompts.size(), group_limit,
            group_state_cut, group_shared, group_long_start, is_cancelled);
        in_prefix_prep = false;

        std::size_t cursor = 0;
        while (cursor < group_u.size()) {
          check_cancelled();
          if (seqs_ > 1 && pin_len > 0 && use_codebook &&
              group_u.size() - cursor > 1) {
            std::vector<std::span<const tokenization::TokenId>> batch_suffixes;
            std::vector<const void*> batch_weights;
            std::vector<std::vector<float>> batch_logit_bufs;
            std::vector<std::span<float>> batch_logit_spans;
            std::size_t batch_rows = 0;
            std::size_t count = 0;
            while (cursor + count < group_u.size() && count < seqs_) {
              const std::size_t idx = unique_indices[group_u[cursor + count]];
              const std::size_t suf_len = prompts[idx].size() - pin_len;
              if (count > 0 && batch_rows + suf_len > max_batch) {
                break;
              }
              if (suf_len == 0 || suf_len > max_batch) {
                break;
              }
              batch_rows += suf_len;
              ++count;
            }
            if (count >= 2) {
              batch_suffixes.reserve(count);
              batch_weights.reserve(count);
              batch_logit_bufs.resize(count);
              batch_logit_spans.reserve(count);
              for (std::size_t k = 0; k < count; ++k) {
                const std::size_t idx = unique_indices[group_u[cursor + k]];
                const auto& tokens = prompts[idx];
                const auto* row = all_rows[idx];
                batch_suffixes.emplace_back(tokens.data() + pin_len,
                                            tokens.size() - pin_len);
                if (row->kind == JudgmentKind::kNoul) {
                  batch_weights.push_back(d_codebook_weights_.get());
                  batch_logit_bufs[k].resize(2);
                } else {
                  batch_weights.push_back(option_weights);
                  batch_logit_bufs[k].resize(row->candidates.size());
                }
              }
              for (std::size_t k = 0; k < count; ++k) {
                batch_logit_spans.emplace_back(batch_logit_bufs[k]);
              }
              if (is_cancelled && batch_rows >= kInFlightCancelMinTokens) {
                CancellationGuard guard(executor_.get(), is_cancelled);
                executor_->ForwardSharedPrefixSuffixBatch(
                    static_cast<std::uint32_t>(pin_len), batch_suffixes,
                    batch_weights, output_weight_type_, batch_logit_spans);
              } else {
                executor_->ForwardSharedPrefixSuffixBatch(
                    static_cast<std::uint32_t>(pin_len), batch_suffixes,
                    batch_weights, output_weight_type_, batch_logit_spans);
              }
              for (std::size_t k = 0; k < count; ++k) {
                const std::size_t u = group_u[cursor + k];
                const std::size_t idx = unique_indices[u];
                unique_dists[u] = CalibratedDistribution(
                    batch_logit_bufs[k], all_rows[idx]->kind, calibration_);
              }
              cursor += count;
              continue;
            }
          }

          const std::size_t u = group_u[cursor++];
          const std::size_t idx = unique_indices[u];
          const auto& tokens = prompts[idx];
          if (pin_len > 0) {
            executor_->RestoreState();
          } else {
            executor_->Reset();
          }
          const std::span<const tokenization::TokenId> suffix(
              tokens.data() + pin_len, tokens.size() - pin_len);
          const auto* row = all_rows[idx];
          if (use_codebook) {
            ForwardPrefixOrSuffix(suffix, static_cast<std::uint32_t>(pin_len),
                                  /*compute_logits=*/false, is_cancelled);
            if (row->kind == JudgmentKind::kNoul) {
              candidate_logits.resize(2);
              executor_->ComputeSubsetLogits(d_codebook_weights_.get(),
                                             output_weight_type_,
                                             candidate_logits);
            } else {
              const std::size_t n = row->candidates.size();
              candidate_logits.resize(n);
              executor_->ComputeSubsetLogits(
                  option_weights, output_weight_type_, candidate_logits);
            }
          } else {
            ForwardPrefixOrSuffix(suffix, static_cast<std::uint32_t>(pin_len),
                                  /*compute_logits=*/true, is_cancelled);
            const auto logits = executor_->CopyLastLogits();
            if (row->kind == JudgmentKind::kNoul) {
              candidate_logits.resize(2);
              candidate_logits[0] = logits[noul_token_ids_[0]];
              candidate_logits[1] = logits[noul_token_ids_[1]];
            } else {
              const std::size_t n = row->candidates.size();
              candidate_logits.resize(n);
              for (std::size_t c = 0; c < n; ++c) {
                candidate_logits[c] = logits[option_token_ids_[c]];
              }
            }
          }
          unique_dists[u] =
              CalibratedDistribution(candidate_logits, row->kind, calibration_);
        }
      };

      if (!partition.exact_group.empty() && !partition.long_group.empty()) {
        run_group(partition.exact_group, /*group_long_start=*/0);
        run_group(partition.long_group, /*group_long_start=*/0);
      } else {
        run_group(partition.exact_group, /*group_long_start=*/0);
        run_group(partition.long_group, partition.long_start);
      }
    } catch (const ext::DecisionCancelledError&) {
      recover_cancelled();
      throw;
    } catch (const hip::QwenPrefillCancelled&) {
      recover_cancelled();
      throw ext::DecisionCancelledError("decision request cancelled");
    } catch (...) {
      InvalidateCaches();
      executor_->Reset();
      throw;
    }

    std::vector<std::vector<double>> plain_probs;
    plain_probs.reserve(parsed.plain_rows.size());
    for (std::size_t i = 0; i < parsed.plain_rows.size(); ++i) {
      plain_probs.push_back(unique_dists[source_map[i]]);
    }
    std::vector<std::vector<double>> expanded_probs;
    expanded_probs.reserve(parsed.expanded_rows.size());
    for (std::size_t i = 0; i < parsed.expanded_rows.size(); ++i) {
      expanded_probs.push_back(
          unique_dists[source_map[parsed.plain_rows.size() + i]]);
    }

    const double latency_ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
    return BuildSystemOneResponse(parsed, plain_probs, expanded_probs,
                                  ModelId(), input_tokens, latency_ms);
  }

private:
  void InvalidateCaches() noexcept {
    cached_state_tokens_.clear();
    cached_pinned_tokens_.clear();
    state_snapshot_.reset();
    state_snapshot_is_long_ = false;
    cached_state_long_start_ = 0;
    pinned_len_ = 0;
    pinned_is_long_ = false;
    pinned_long_start_ = 0;
  }

  bool MatchesHeader(const std::vector<tokenization::TokenId>& prompt,
                     std::size_t limit) const noexcept {
    const std::size_t header_len = header_tokens_.size();
    return header_len > 0 && header_len <= limit && header_len < max_context_ &&
           prompt.size() >= header_len &&
           std::equal(header_tokens_.begin(), header_tokens_.end(),
                      prompt.begin());
  }

  std::size_t ComputeStateCut(
      std::string_view first_rendered, std::size_t state_end_offset,
      const std::vector<std::vector<tokenization::TokenId>>& unique_prompts,
      std::size_t limit, const tokenization::QwenTokenizer& tokenizer,
      const tokenization::TokenizerOptions& tok_opts) const {
    if (state_end_offset == 0 || state_end_offset > first_rendered.size())
      return 0;
    if (!first_rendered.substr(state_end_offset).starts_with(kStateEndMarker))
      return 0;
    const auto head =
        tokenizer.Encode(first_rendered.substr(0, state_end_offset), tok_opts);
    if (head.size() <= header_tokens_.size() + 2)
      return 0;
    const std::size_t cut = head.size() - 2;
    if (cut > limit)
      return 0;
    for (const auto& p : unique_prompts) {
      if (p.size() < cut ||
          !std::equal(head.begin(),
                      head.begin() + static_cast<std::ptrdiff_t>(cut),
                      p.begin())) {
        return 0;
      }
    }
    return cut;
  }

  void ForwardPrefixOrSuffix(std::span<const tokenization::TokenId> tokens,
                             std::uint32_t start_pos, bool compute_logits,
                             const std::function<bool()>& is_cancelled) {
    if (is_cancelled && tokens.size() >= kInFlightCancelMinTokens) {
      CancellationGuard guard(executor_.get(), is_cancelled);
      (void)executor_->ForwardPromptBatch(tokens, start_pos, compute_logits);
    } else {
      (void)executor_->ForwardPromptBatch(tokens, start_pos, compute_logits);
    }
  }

  void ForwardSplit(const std::vector<tokenization::TokenId>& prompt,
                    std::size_t lo, std::size_t hi, std::size_t long_start,
                    std::size_t exact_header_end,
                    const std::function<bool()>& is_cancelled) {
    if (hi <= lo)
      return;
    const auto split =
        ComputeLongInputSplit(lo, hi, long_start, exact_header_end);
    if (split.head_exact_hi > split.head_exact_lo) {
      ForwardPrefixOrSuffix(std::span<const tokenization::TokenId>(
                                prompt.data() + split.head_exact_lo,
                                split.head_exact_hi - split.head_exact_lo),
                            static_cast<std::uint32_t>(split.head_exact_lo),
                            /*compute_logits=*/false, is_cancelled);
    }
    if (split.long_hi > split.long_lo) {
      UpperStaleGuard stale_guard(executor_.get(), long_input_cut_);
      ForwardPrefixOrSuffix(
          std::span<const tokenization::TokenId>(prompt.data() + split.long_lo,
                                                 split.long_hi - split.long_lo),
          static_cast<std::uint32_t>(split.long_lo), /*compute_logits=*/false,
          is_cancelled);
    }
    if (split.exact_hi > split.exact_lo) {
      ForwardPrefixOrSuffix(
          std::span<const tokenization::TokenId>(
              prompt.data() + split.exact_lo, split.exact_hi - split.exact_lo),
          static_cast<std::uint32_t>(split.exact_lo), /*compute_logits=*/false,
          is_cancelled);
    }
  }

  std::size_t PreparePrefix(const std::vector<tokenization::TokenId>& prompt,
                            std::size_t unique_count, std::size_t limit,
                            std::size_t state_cut, std::size_t shared,
                            std::size_t long_start,
                            const std::function<bool()>& is_cancelled) {
    const bool active_long = long_start > 0;
    const bool matches_header = MatchesHeader(prompt, limit);
    const std::size_t header_len = header_tokens_.size();
    const std::size_t exact_header_end = matches_header ? header_len : 0;
    const std::size_t base_len =
        state_cut > 0 ? state_cut : (matches_header ? header_len : 0);
    const std::size_t desired_pin =
        (unique_count > 1 && shared > base_len) ? shared : base_len;

    // Single-slot active state snapshot bounded to one mode at a time
    // (`state_snapshot_is_long_` tags exact vs `--long-input`), preventing dual
    // simultaneous KV+GDN snapshot retention under mixed short+long workloads,
    // while sharing one exact `header_snapshot_` so the static header is always
    // exact. In `--long-input` mode we snapshot at `long_start` (before the
    // exact tail) so growing multi-turn agent transcripts resume stale prefill
    // incrementally from `prev_long_start` without re-prefilling earlier turns.
    const std::size_t long_save_len =
        (active_long && state_cut > 0 && long_start > header_len &&
         long_start <= base_len)
            ? long_start
            : 0;

    auto advance_and_pin_from = [&](std::size_t from_pos) {
      if (long_save_len > 0 && from_pos < long_save_len) {
        ForwardSplit(prompt, from_pos, long_save_len, long_start,
                     exact_header_end, is_cancelled);
        state_snapshot_ =
            executor_->SaveSnapshot(static_cast<std::uint32_t>(long_save_len));
        cached_state_tokens_.assign(
            prompt.begin(),
            prompt.begin() + static_cast<std::ptrdiff_t>(long_save_len));
        state_snapshot_is_long_ = true;
        cached_state_long_start_ = long_save_len;
        from_pos = long_save_len;
      }
      if (from_pos < base_len) {
        ForwardSplit(prompt, from_pos, base_len, long_start, exact_header_end,
                     is_cancelled);
      }
      executor_->SaveState(static_cast<std::uint32_t>(base_len));
      pinned_len_ = base_len;
      pinned_is_long_ = active_long;
      pinned_long_start_ = active_long ? long_start : 0;
      cached_pinned_tokens_.assign(
          prompt.begin(),
          prompt.begin() + static_cast<std::ptrdiff_t>(base_len));
      if (!active_long && state_cut > 0) {
        cached_state_tokens_.assign(
            prompt.begin(),
            prompt.begin() + static_cast<std::ptrdiff_t>(state_cut));
        state_snapshot_is_long_ = false;
        cached_state_long_start_ = 0;
      }
    };

    // Fast path: the exact desired prefix (either state_cut or shared) is
    // already live in the zero-copy rollback slot for this mode and split.
    if (desired_pin > 0 && pinned_is_long_ == active_long &&
        (!active_long || pinned_long_start_ == long_start) &&
        pinned_len_ == desired_pin &&
        cached_pinned_tokens_.size() == desired_pin &&
        std::equal(cached_pinned_tokens_.begin(), cached_pinned_tokens_.end(),
                   prompt.begin())) {
      return desired_pin;
    }

    // Lazily capture the static system + <state> header snapshot once (always
    // exact across all layers).
    if (matches_header && !header_snapshot_) {
      cached_state_tokens_.clear();
      state_snapshot_.reset();
      state_snapshot_is_long_ = false;
      cached_state_long_start_ = 0;
      cached_pinned_tokens_.clear();
      pinned_len_ = 0;
      pinned_is_long_ = false;
      pinned_long_start_ = 0;
      executor_->Reset();
      const std::span<const tokenization::TokenId> hdr(header_tokens_.data(),
                                                       header_len);
      ForwardPrefixOrSuffix(hdr, 0, /*compute_logits=*/false, is_cancelled);
      header_snapshot_ =
          executor_->SaveSnapshot(static_cast<std::uint32_t>(header_len));
      advance_and_pin_from(header_len);
    } else {
      bool positioned = false;
      const std::size_t cached = cached_state_tokens_.size();
      const bool mode_matches = state_snapshot_is_long_ == active_long;
      if (state_cut > 0 && mode_matches && !active_long &&
          cached == state_cut &&
          std::equal(cached_state_tokens_.begin(), cached_state_tokens_.end(),
                     prompt.begin())) {
        // Exact cross-request state cache hit in exact mode.
        if (!pinned_is_long_ && pinned_len_ == state_cut) {
          positioned = true;
        } else if (state_snapshot_) {
          executor_->RestoreSnapshot(*state_snapshot_);
          executor_->SaveState(static_cast<std::uint32_t>(state_cut));
          pinned_len_ = state_cut;
          pinned_is_long_ = false;
          pinned_long_start_ = 0;
          cached_pinned_tokens_.assign(
              prompt.begin(),
              prompt.begin() + static_cast<std::ptrdiff_t>(state_cut));
          positioned = true;
        }
      } else if (state_cut > 0 && mode_matches &&
                 CanExtendCachedState(cached, state_cut, active_long,
                                      cached_state_long_start_, long_start) &&
                 std::equal(cached_state_tokens_.begin(),
                            cached_state_tokens_.end(), prompt.begin())) {
        // Incremental state cache hit: extends exact states directly, and in
        // `--long-input` mode resumes stale prefill from `prev_long_start`
        // (`cached == cached_state_long_start_`) with zero re-prefill of
        // earlier turns.
        if (pinned_is_long_ == active_long &&
            (!active_long || pinned_long_start_ == cached_state_long_start_) &&
            pinned_len_ == cached) {
          executor_->RestoreState();
          positioned = true;
        } else if (state_snapshot_) {
          executor_->RestoreSnapshot(*state_snapshot_);
          positioned = true;
        }
        if (positioned) {
          if (!active_long) {
            state_snapshot_.reset();
          }
          advance_and_pin_from(cached);
        }
      }

      if (!positioned) {
        // State miss (including exact <-> long-input mode switch): release any
        // prior snapshot before rebuilding canonically from `header_snapshot_`.
        cached_state_tokens_.clear();
        cached_pinned_tokens_.clear();
        state_snapshot_.reset();
        state_snapshot_is_long_ = false;
        cached_state_long_start_ = 0;
        if (base_len == 0) {
          executor_->Reset();
          pinned_len_ = 0;
          pinned_is_long_ = false;
          pinned_long_start_ = 0;
        } else if (matches_header && header_snapshot_) {
          executor_->RestoreSnapshot(*header_snapshot_);
          advance_and_pin_from(header_len);
        } else {
          executor_->Reset();
          advance_and_pin_from(0);
        }
      }
    }

    // For multi-question requests sharing a long prefix past `</state>` (e.g.
    // `multi: true`), pin `shared` temporarily without disturbing
    // `cached_state_tokens_` (backing up state_cut into `state_snapshot_` in
    // exact mode; `--long-input` mode already keeps its snapshot at
    // `long_start`).
    if (desired_pin > base_len) {
      if (base_len > 0) {
        executor_->RestoreState();
      } else {
        executor_->Reset();
      }
      if (!active_long && state_cut > 0 && !state_snapshot_) {
        state_snapshot_ =
            executor_->SaveSnapshot(static_cast<std::uint32_t>(state_cut));
        state_snapshot_is_long_ = false;
      }
      const std::span<const tokenization::TokenId> extra(
          prompt.data() + base_len, desired_pin - base_len);
      ForwardPrefixOrSuffix(extra, static_cast<std::uint32_t>(base_len),
                            /*compute_logits=*/false, is_cancelled);
      executor_->SaveState(static_cast<std::uint32_t>(desired_pin));
      pinned_len_ = desired_pin;
      pinned_is_long_ = active_long;
      pinned_long_start_ = active_long ? long_start : 0;
      cached_pinned_tokens_.assign(
          prompt.begin(),
          prompt.begin() + static_cast<std::ptrdiff_t>(desired_pin));
      return desired_pin;
    }

    return base_len;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::unique_ptr<hip::QwenGpuExecutor> executor_;
  std::array<tokenization::TokenId, 2> noul_token_ids_;
  std::array<tokenization::TokenId, kMaxCandidates> option_token_ids_;
  std::unique_ptr<void, HipDeleter> d_codebook_weights_;
  core::GgmlType output_weight_type_{core::GgmlType::kF32};
  std::size_t codebook_row_bytes_{0};
  std::vector<tokenization::TokenId> header_tokens_;
  MicaCalibration calibration_;
  std::uint32_t max_context_{kDefaultMaxContext};
  bool long_input_{false};
  std::uint32_t long_input_cut_{kLongInputCut};
  std::size_t seqs_{kDefaultSeqs};
  std::unique_ptr<hip::QwenGpuSnapshot> header_snapshot_;
  std::unique_ptr<hip::QwenGpuSnapshot> state_snapshot_;
  std::vector<tokenization::TokenId> cached_state_tokens_;
  bool state_snapshot_is_long_{false};
  std::size_t cached_state_long_start_{0};
  std::vector<tokenization::TokenId> cached_pinned_tokens_;
  std::size_t pinned_len_{0};
  bool pinned_is_long_{false};
  std::size_t pinned_long_start_{0};
};

bool ResolveCodebookTokenIds(
    const tokenization::QwenTokenizer& tokenizer, std::size_t vocab_size,
    std::array<tokenization::TokenId, 2>* noul_ids,
    std::array<tokenization::TokenId, kMaxCandidates>* option_ids,
    std::string* error) {
  const tokenization::TokenizerOptions label_opts{
      .add_bos = false, .add_eos = false, .parse_special_tokens = false};
  std::unordered_set<tokenization::TokenId> seen;
  const auto resolve_one = [&](std::string_view label,
                               tokenization::TokenId* out) -> bool {
    const auto ids = tokenizer.Encode(label, label_opts);
    if (ids.size() != 1 || ids[0] >= vocab_size) {
      if (error) {
        *error = "Mica codebook label '" + std::string(label) +
                 "' is not a single valid token in this GGUF tokenizer";
      }
      return false;
    }
    if (!seen.insert(ids[0]).second) {
      if (error) {
        *error = "Mica codebook label '" + std::string(label) +
                 "' collides on token id " + std::to_string(ids[0]);
      }
      return false;
    }
    *out = ids[0];
    return true;
  };
  for (std::size_t i = 0; i < kNoulLabels.size(); ++i) {
    if (!resolve_one(kNoulLabels[i], &(*noul_ids)[i]))
      return false;
  }
  for (std::size_t i = 0; i < kOptionLabels.size(); ++i) {
    if (!resolve_one(kOptionLabels[i], &(*option_ids)[i]))
      return false;
  }
  return true;
}

std::unique_ptr<void, HipDeleter> PackCodebookWeights(
    const hip::QwenGpuModel& model,
    const std::array<tokenization::TokenId, 2>& noul_ids,
    const std::array<tokenization::TokenId, kMaxCandidates>& option_ids,
    core::GgmlType* out_type, std::size_t* out_row_bytes, std::string* error) {
  const auto& output_weight = model.GetWeights().output;
  const std::size_t hidden_size = model.GetConfig().hidden_size;
  const std::size_t row_bytes =
      core::EncodedSizeBytes(output_weight.type, hidden_size);
  if (row_bytes == 0 || output_weight.data == nullptr) {
    if (out_type)
      *out_type = output_weight.type;
    if (out_row_bytes)
      *out_row_bytes = 0;
    return nullptr;
  }
  const std::size_t total_rows = noul_ids.size() + option_ids.size();
  void* d_buf = nullptr;
  const hipError_t alloc_err = hipMalloc(&d_buf, total_rows * row_bytes);
  if (alloc_err != hipSuccess) {
    if (error) {
      *error = std::string("failed to allocate Mica codebook weights: ") +
               hipGetErrorString(alloc_err);
    }
    return nullptr;
  }
  std::unique_ptr<void, HipDeleter> packed(d_buf);
  const auto* src_base = static_cast<const std::uint8_t*>(output_weight.data);
  auto* dst_base = static_cast<std::uint8_t*>(packed.get());
  auto copy_row = [&](std::size_t dst_row,
                      tokenization::TokenId token_id) -> bool {
    const hipError_t err =
        hipMemcpy(dst_base + (dst_row * row_bytes),
                  src_base + (static_cast<std::size_t>(token_id) * row_bytes),
                  row_bytes, hipMemcpyDefault);
    if (err != hipSuccess) {
      if (error) {
        *error = std::string("failed to pack Mica codebook row: ") +
                 hipGetErrorString(err);
      }
      return false;
    }
    return true;
  };
  for (std::size_t i = 0; i < noul_ids.size(); ++i) {
    if (!copy_row(i, noul_ids[i]))
      return nullptr;
  }
  for (std::size_t i = 0; i < option_ids.size(); ++i) {
    if (!copy_row(noul_ids.size() + i, option_ids[i]))
      return nullptr;
  }
  if (out_type)
    *out_type = output_weight.type;
  if (out_row_bytes)
    *out_row_bytes = row_bytes;
  return packed;
}

}  // namespace

std::unique_ptr<ext::DecisionRunner> CreateMicaDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* error) {
  if (!options.projector_path.empty()) {
    if (error) {
      *error = "Mica text decision runtime does not accept --mmproj";
    }
    return nullptr;
  }
  const std::string gguf_path = ResolveMicaGgufPath(options.model_root);
  if (gguf_path.empty()) {
    if (error) {
      *error = "Could not locate Mica GGUF in " + options.model_root;
    }
    return nullptr;
  }
  std::string local_err;
  auto unique_reader = core::GgufReader::OpenFile(gguf_path, &local_err);
  if (!unique_reader) {
    if (error)
      *error = local_err;
    return nullptr;
  }
  std::shared_ptr<const core::GgufReader> reader(std::move(unique_reader));
  auto model = hip::QwenGpuModel::CreateFromGguf(reader, &local_err);
  if (!model) {
    if (error)
      *error = local_err;
    return nullptr;
  }

  std::array<tokenization::TokenId, 2> noul_ids{};
  std::array<tokenization::TokenId, kMaxCandidates> option_ids{};
  if (!ResolveCodebookTokenIds(model->GetTokenizer(),
                               model->GetConfig().vocab_size, &noul_ids,
                               &option_ids, &local_err)) {
    if (error)
      *error = local_err;
    return nullptr;
  }

  core::GgmlType output_weight_type = model->GetWeights().output.type;
  std::size_t codebook_row_bytes = 0;
  auto d_codebook_weights =
      PackCodebookWeights(*model, noul_ids, option_ids, &output_weight_type,
                          &codebook_row_bytes, &local_err);
  if (!local_err.empty()) {
    if (error)
      *error = local_err;
    return nullptr;
  }

  MicaCalibration calibration;
  if (const auto* cal_path = ext::FindOption<std::string>(
          options.provider_options, "--calibration");
      cal_path != nullptr && !cal_path->empty()) {
    try {
      calibration = LoadMicaCalibrationFile(*cal_path);
    } catch (const std::exception& ex) {
      if (error)
        *error = ex.what();
      return nullptr;
    }
  }

  bool long_input = false;
  if (const auto* flag =
          ext::FindOption<bool>(options.provider_options, "--long-input");
      flag != nullptr) {
    long_input = *flag;
  }

  const std::uint32_t num_layers = model->GetConfig().num_layers;
  const std::uint32_t long_input_cut =
      num_layers > 1 ? std::min<std::uint32_t>(kLongInputCut, num_layers - 1)
                     : 1U;

  std::size_t seqs = kDefaultSeqs;
  if (const auto* seqs_opt =
          ext::FindOption<std::int64_t>(options.provider_options, "--seqs");
      seqs_opt != nullptr) {
    if (*seqs_opt <= 0) {
      if (error)
        *error = "--seqs must be a positive integer";
      return nullptr;
    }
    seqs = static_cast<std::size_t>(*seqs_opt);
  }

  const std::size_t trained_context =
      model->GetConfig().context_length > 0
          ? static_cast<std::size_t>(model->GetConfig().context_length)
          : static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
  if (options.maximum_context_tokens == 0 ||
      options.maximum_context_tokens > trained_context) {
    if (error) {
      *error = "the context must be between 1 and " +
               std::to_string(trained_context) + " tokens";
    }
    return nullptr;
  }
  const auto max_context =
      static_cast<std::uint32_t>(options.maximum_context_tokens);

  auto executor = hip::QwenGpuExecutor::Create(model, &local_err, max_context);
  if (!executor) {
    if (error)
      *error = local_err;
    return nullptr;
  }

  const std::string header_text = MicaHeaderPrefix();
  const tokenization::TokenizerOptions header_opts{
      .add_bos = false, .add_eos = false, .parse_special_tokens = true};
  auto header_tokens = model->GetTokenizer().Encode(header_text, header_opts);

  return std::make_unique<MicaDecisionRunner>(
      std::move(model), std::move(executor), noul_ids, option_ids,
      std::move(d_codebook_weights), output_weight_type, codebook_row_bytes,
      std::move(header_tokens), calibration, max_context, long_input,
      long_input_cut, seqs);
}

}  // namespace gufo::models::qwen::mica

#endif  // defined(ENGINE_ENABLE_HIP)
