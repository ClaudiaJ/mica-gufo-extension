#include "src/mica_decision_runner.hpp"

#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/families/qwen/models/qwen/executor.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/ggml_dequant.hpp>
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
constexpr std::size_t kDefaultSeqs = 8;
constexpr float kRmsNormEps = 1e-6F;

template<typename Executor>
constexpr bool kHasSharedPrefixSuffixHidden = requires(
    Executor& e, std::uint32_t pin_len,
    std::span<const std::span<const tokenization::TokenId>> suffixes) {
  {
    e.ForwardSharedPrefixSuffixHidden(pin_len, suffixes)
  } -> std::convertible_to<std::vector<float>>;
};

template<typename Executor>
std::vector<float> CallSharedPrefixSuffixHidden(
    Executor& exec, std::uint32_t pin_len,
    std::span<const std::span<const tokenization::TokenId>> suffixes) {
  if constexpr (kHasSharedPrefixSuffixHidden<Executor>) {
    return exec.ForwardSharedPrefixSuffixHidden(pin_len, suffixes);
  } else {
    (void)exec;
    (void)pin_len;
    (void)suffixes;
    return {};
  }
}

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

struct HostCodebook {
  std::size_t hidden_size{0};
  std::vector<float> output_norm;
  // Row-major [2 + kMaxCandidates, hidden_size]:
  //   [0, 2)                    -> Noul labels ("No", "Yes")
  //   [2, 2 + kMaxCandidates)   -> Choice/Score labels ("A".."IM")
  std::vector<float> rows;

  [[nodiscard]] bool Valid() const noexcept {
    return hidden_size > 0 && output_norm.size() == hidden_size &&
           rows.size() == (2U + kMaxCandidates) * hidden_size;
  }

  void Score(std::span<const float> hidden, std::size_t row_offset,
             std::span<float> out_logits,
             std::vector<float>& normed_scratch) const {
    if (hidden.size() != hidden_size) {
      throw std::runtime_error("Mica final hidden state size mismatch");
    }
    normed_scratch.resize(hidden_size);
    double sum_sq = 0.0;
    for (std::size_t i = 0; i < hidden_size; ++i) {
      const double v = static_cast<double>(hidden[i]);
      sum_sq += v * v;
    }
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt((sum_sq / static_cast<double>(hidden_size)) +
                        static_cast<double>(kRmsNormEps)));
    for (std::size_t i = 0; i < hidden_size; ++i) {
      normed_scratch[i] = hidden[i] * inv_rms * output_norm[i];
    }
    for (std::size_t r = 0; r < out_logits.size(); ++r) {
      const float* w = rows.data() + ((row_offset + r) * hidden_size);
      double acc = 0.0;
      for (std::size_t i = 0; i < hidden_size; ++i) {
        acc +=
            static_cast<double>(normed_scratch[i]) * static_cast<double>(w[i]);
      }
      out_logits[r] = static_cast<float>(acc);
    }
  }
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
      HostCodebook codebook, std::vector<tokenization::TokenId> header_tokens,
      MicaCalibration calibration, std::uint32_t max_context, std::size_t seqs)
      : model_(std::move(model)),
        executor_(std::move(executor)),
        noul_token_ids_(noul_token_ids),
        option_token_ids_(option_token_ids),
        codebook_(std::move(codebook)),
        header_tokens_(std::move(header_tokens)),
        calibration_(calibration),
        max_context_(max_context),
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
    unique_prompts.reserve(unique_indices.size());
    std::size_t min_len = prompts[unique_indices[0]].size();
    for (const std::size_t idx : unique_indices) {
      min_len = std::min(min_len, prompts[idx].size());
      unique_prompts.push_back(prompts[idx]);
    }
    const std::size_t limit = min_len > 0 ? (min_len - 1) : 0;
    const std::size_t state_cut = ComputeStateCut(
        rendered[unique_indices[0]], state_end_offsets[unique_indices[0]],
        unique_prompts, limit, tokenizer, tok_opts);
    const std::size_t shared =
        unique_prompts.size() > 1
            ? std::min(CommonPrefixLen(unique_prompts), limit)
            : 0;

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
      const bool use_codebook = codebook_.Valid();
      in_prefix_prep = true;
      const std::size_t pin_len =
          PreparePrefix(unique_prompts[0], unique_prompts.size(), limit,
                        state_cut, shared, is_cancelled);
      in_prefix_prep = false;

      // Score unique suffixes against the pinned prefix state. When built
      // against Gufo with Option 3 ForwardSharedPrefixSuffixHidden (unified
      // prefill loop + Hydragen prefix-suffix cascade) and seqs_ > 1, pack up
      // to seqs_ suffixes per batch; otherwise run the stock-upstream >=0.3.157
      // sequential RestoreState + CopyLastHidden path.
      auto score_one_sequential = [&](std::size_t u) {
        check_cancelled();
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
          const auto hidden = executor_->CopyLastHidden();
          if (row->kind == JudgmentKind::kNoul) {
            candidate_logits.resize(2);
            codebook_.Score(hidden, /*row_offset=*/0, candidate_logits,
                            normed_scratch_);
          } else {
            const std::size_t n = row->candidates.size();
            candidate_logits.resize(n);
            codebook_.Score(hidden, /*row_offset=*/2, candidate_logits,
                            normed_scratch_);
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
      };

      bool used_batched = false;
      if constexpr (kHasSharedPrefixSuffixHidden<hip::QwenGpuExecutor>) {
        if (use_codebook && pin_len > 0 && seqs_ > 1 &&
            unique_indices.size() >= 2) {
          used_batched = true;
          const std::size_t max_batch = executor_->GetMaxPromptBatch();
          const std::size_t hidden_size = codebook_.hidden_size;
          std::size_t u = 0;
          while (u < unique_indices.size()) {
            check_cancelled();
            std::vector<std::span<const tokenization::TokenId>> chunk_spans;
            std::vector<std::size_t> chunk_u;
            std::size_t chunk_tokens = 0;
            while (u < unique_indices.size() && chunk_u.size() < seqs_) {
              const auto& tokens = prompts[unique_indices[u]];
              const std::size_t slen = tokens.size() - pin_len;
              if (slen == 0 || slen > max_batch) {
                break;
              }
              if (!chunk_u.empty() && chunk_tokens + slen > max_batch) {
                break;
              }
              chunk_spans.emplace_back(tokens.data() + pin_len, slen);
              chunk_u.push_back(u);
              chunk_tokens += slen;
              ++u;
            }
            if (chunk_u.size() >= 2) {
              std::vector<float> hiddens;
              if (is_cancelled &&
                  (chunk_tokens >= kInFlightCancelMinTokens ||
                   pin_len >= kInFlightCancelMinTokens)) {
                CancellationGuard guard(executor_.get(), is_cancelled);
                hiddens = CallSharedPrefixSuffixHidden(
                    *executor_, static_cast<std::uint32_t>(pin_len),
                    chunk_spans);
              } else {
                hiddens = CallSharedPrefixSuffixHidden(
                    *executor_, static_cast<std::uint32_t>(pin_len),
                    chunk_spans);
              }
              if (hiddens.size() != chunk_u.size() * hidden_size) {
                throw std::runtime_error(
                    "Mica batched hidden state size mismatch");
              }
              for (std::size_t k = 0; k < chunk_u.size(); ++k) {
                const std::size_t ui = chunk_u[k];
                const auto* row = all_rows[unique_indices[ui]];
                const std::span<const float> hidden(
                    hiddens.data() + (k * hidden_size), hidden_size);
                if (row->kind == JudgmentKind::kNoul) {
                  candidate_logits.resize(2);
                  codebook_.Score(hidden, /*row_offset=*/0, candidate_logits,
                                  normed_scratch_);
                } else {
                  const std::size_t n = row->candidates.size();
                  candidate_logits.resize(n);
                  codebook_.Score(hidden, /*row_offset=*/2, candidate_logits,
                                  normed_scratch_);
                }
                unique_dists[ui] = CalibratedDistribution(
                    candidate_logits, row->kind, calibration_);
              }
            } else if (chunk_u.size() == 1) {
              score_one_sequential(chunk_u[0]);
            } else {
              score_one_sequential(u++);
            }
          }
        }
      }
      if (!used_batched) {
        (void)seqs_;
        for (std::size_t u = 0; u < unique_indices.size(); ++u) {
          score_one_sequential(u);
        }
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
    pinned_len_ = 0;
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

  std::size_t PreparePrefix(const std::vector<tokenization::TokenId>& prompt,
                            std::size_t unique_count, std::size_t limit,
                            std::size_t state_cut, std::size_t shared,
                            const std::function<bool()>& is_cancelled) {
    const bool matches_header = MatchesHeader(prompt, limit);
    const std::size_t header_len = header_tokens_.size();
    const std::size_t base_len =
        state_cut > 0 ? state_cut : (matches_header ? header_len : 0);
    const std::size_t desired_pin =
        (unique_count > 1 && shared > base_len) ? shared : base_len;

    auto advance_and_pin_from = [&](std::size_t from_pos) {
      if (from_pos < base_len) {
        ForwardPrefixOrSuffix(
            std::span<const tokenization::TokenId>(prompt.data() + from_pos,
                                                   base_len - from_pos),
            static_cast<std::uint32_t>(from_pos),
            /*compute_logits=*/false, is_cancelled);
      }
      executor_->SaveState(static_cast<std::uint32_t>(base_len));
      pinned_len_ = base_len;
      cached_pinned_tokens_.assign(
          prompt.begin(),
          prompt.begin() + static_cast<std::ptrdiff_t>(base_len));
      if (state_cut > 0) {
        cached_state_tokens_.assign(
            prompt.begin(),
            prompt.begin() + static_cast<std::ptrdiff_t>(state_cut));
      }
    };

    // Fast path: the exact desired prefix is already live in the zero-copy
    // rollback slot.
    if (desired_pin > 0 && pinned_len_ == desired_pin &&
        cached_pinned_tokens_.size() == desired_pin &&
        std::equal(cached_pinned_tokens_.begin(), cached_pinned_tokens_.end(),
                   prompt.begin())) {
      return desired_pin;
    }

    // Lazily capture the static system + <state> header snapshot once.
    if (matches_header && !header_snapshot_) {
      InvalidateCaches();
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
      if (state_cut > 0 && cached == state_cut &&
          std::equal(cached_state_tokens_.begin(), cached_state_tokens_.end(),
                     prompt.begin())) {
        if (pinned_len_ == state_cut) {
          positioned = true;
        } else if (state_snapshot_) {
          executor_->RestoreSnapshot(*state_snapshot_);
          executor_->SaveState(static_cast<std::uint32_t>(state_cut));
          pinned_len_ = state_cut;
          cached_pinned_tokens_.assign(
              prompt.begin(),
              prompt.begin() + static_cast<std::ptrdiff_t>(state_cut));
          positioned = true;
        }
      } else if (state_cut > 0 &&
                 CanExtendCachedState(cached, state_cut, /*active_long=*/false,
                                      /*cached_long_start=*/0,
                                      /*target_long_start=*/0) &&
                 std::equal(cached_state_tokens_.begin(),
                            cached_state_tokens_.end(), prompt.begin())) {
        if (pinned_len_ == cached) {
          executor_->RestoreState();
          positioned = true;
        } else if (state_snapshot_) {
          executor_->RestoreSnapshot(*state_snapshot_);
          positioned = true;
        }
        if (positioned) {
          state_snapshot_.reset();
          advance_and_pin_from(cached);
        }
      }

      if (!positioned) {
        InvalidateCaches();
        if (base_len == 0) {
          executor_->Reset();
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
    // `multi: true`), pin `shared` temporarily while backing up `state_cut`
    // into `state_snapshot_`.
    if (desired_pin > base_len) {
      if (base_len > 0) {
        executor_->RestoreState();
      } else {
        executor_->Reset();
      }
      if (state_cut > 0 && !state_snapshot_) {
        state_snapshot_ =
            executor_->SaveSnapshot(static_cast<std::uint32_t>(state_cut));
      }
      const std::span<const tokenization::TokenId> extra(
          prompt.data() + base_len, desired_pin - base_len);
      ForwardPrefixOrSuffix(extra, static_cast<std::uint32_t>(base_len),
                            /*compute_logits=*/false, is_cancelled);
      executor_->SaveState(static_cast<std::uint32_t>(desired_pin));
      pinned_len_ = desired_pin;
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
  HostCodebook codebook_;
  std::vector<float> normed_scratch_;
  std::vector<tokenization::TokenId> header_tokens_;
  MicaCalibration calibration_;
  std::uint32_t max_context_{kDefaultMaxContext};
  std::size_t seqs_{kDefaultSeqs};
  std::unique_ptr<hip::QwenGpuSnapshot> header_snapshot_;
  std::unique_ptr<hip::QwenGpuSnapshot> state_snapshot_;
  std::vector<tokenization::TokenId> cached_state_tokens_;
  std::vector<tokenization::TokenId> cached_pinned_tokens_;
  std::size_t pinned_len_{0};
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

HostCodebook DecodeHostCodebook(
    const core::GgufReader& reader, const core::ModelConfig& config,
    const std::array<tokenization::TokenId, 2>& noul_ids,
    const std::array<tokenization::TokenId, kMaxCandidates>& option_ids) {
  HostCodebook cb;
  const std::size_t hidden = config.hidden_size;
  const std::size_t vocab = config.vocab_size;
  if (hidden == 0 || vocab == 0)
    return {};

  const auto* norm_tensor = reader.FindTensor("output_norm.weight");
  const auto* out_tensor = reader.FindTensor("output.weight");
  if (out_tensor == nullptr) {
    out_tensor = reader.FindTensor("token_embd.weight");
  }
  if (norm_tensor == nullptr || norm_tensor->data == nullptr ||
      out_tensor == nullptr || out_tensor->data == nullptr) {
    return {};
  }

  const std::size_t norm_bytes =
      core::EncodedSizeBytes(norm_tensor->type, hidden);
  const std::size_t row_bytes =
      core::EncodedSizeBytes(out_tensor->type, hidden);
  if (norm_bytes == 0 || norm_tensor->size_bytes < norm_bytes ||
      row_bytes == 0 || out_tensor->size_bytes / row_bytes < vocab) {
    return {};
  }

  cb.hidden_size = hidden;
  cb.output_norm.resize(hidden);
  if (!quant::DequantizeRow(norm_tensor->type, norm_tensor->data,
                            cb.output_norm.data(), hidden)) {
    return {};
  }

  const std::size_t total_rows = noul_ids.size() + option_ids.size();
  cb.rows.resize(total_rows * hidden);
  const auto* src_base = static_cast<const std::uint8_t*>(out_tensor->data);
  auto decode_row = [&](std::size_t dst_row,
                        tokenization::TokenId token_id) -> bool {
    const void* src =
        src_base + (static_cast<std::size_t>(token_id) * row_bytes);
    float* dst = cb.rows.data() + (dst_row * hidden);
    return quant::DequantizeRow(out_tensor->type, src, dst, hidden);
  };
  for (std::size_t i = 0; i < noul_ids.size(); ++i) {
    if (!decode_row(i, noul_ids[i]))
      return {};
  }
  for (std::size_t i = 0; i < option_ids.size(); ++i) {
    if (!decode_row(noul_ids.size() + i, option_ids[i]))
      return {};
  }
  return cb;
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

  HostCodebook codebook =
      DecodeHostCodebook(*reader, model->GetConfig(), noul_ids, option_ids);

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
      std::move(codebook), std::move(header_tokens), calibration, max_context,
      seqs);
}

}  // namespace gufo::models::qwen::mica

#endif  // defined(ENGINE_ENABLE_HIP)
