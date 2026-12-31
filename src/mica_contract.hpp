#ifndef GUFO_MODELS_QWEN_MICA_CONTRACT_HPP_
#define GUFO_MODELS_QWEN_MICA_CONTRACT_HPP_

#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen::mica {

enum class JudgmentKind : std::uint8_t {
  kNoul,
  kChoice,
  kScore,
};

struct Candidate {
  std::string id;
  std::string text;
  std::string description;
  std::optional<int> ordinal;
};

struct JudgmentRow {
  std::string id;
  JudgmentKind kind{JudgmentKind::kNoul};
  std::string state_text;  ///< Raw (unescaped) state text or JSON string.
  std::string question;
  std::vector<Candidate> candidates;
  bool allow_cannot_grade{false};
  bool multi{false};
  std::optional<double> abstain_threshold;
  /// Populated on expanded inclusion rows of a multi-answer Choice.
  std::string multi_of;
  std::string multi_option;
};

struct ParsedSystemOneRequest {
  std::vector<JudgmentRow> plain_rows;
  std::vector<JudgmentRow> multi_rows;
  std::vector<JudgmentRow> expanded_rows;
};

struct MicaCalibration {
  double temperature{1.0};
  double noul_logit_bias{0.0};
};

/// Escapes chat-control tokens in untrusted text by inserting U+200B after `<`.
[[nodiscard]] std::string EscapeSpecial(std::string_view text);

/// Serializes `value` as compact sorted-key UTF-8 JSON matching Python's
/// `json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",",
/// ":"), allow_nan=False)`.
[[nodiscard]] std::string DumpCanonicalSortedJson(const json::Value& value);

/// Rendered Mica prompt together with the exact byte offset of the closing
/// `\n</state>\n` marker (immune to `</state>` text inside `row.state_text`).
struct RenderedMicaPrompt {
  std::string text;
  std::size_t state_end_offset{0};
};

/// Renders a single judgment row to the exact Qwen3.5 `enable_thinking=False`
/// Mica prompt bytes and returns the exact byte offset of the closing
/// `\n</state>\n` boundary.
[[nodiscard]] RenderedMicaPrompt RenderMicaPromptWithBoundary(
    const JudgmentRow& row);

/// Renders a single judgment row to the exact Qwen3.5 `enable_thinking=False`
/// Mica prompt bytes.
[[nodiscard]] std::string RenderMicaPrompt(const JudgmentRow& row);

/// Returns the fixed system prompt string used by Mica.
[[nodiscard]] std::string_view MicaSystemPrompt() noexcept;

/// Returns the static chat + `<state>` prefix shared by every rendered Mica
/// prompt prior to the state payload (safe across BPE boundaries for object,
/// array, string, number, empty, and leading-newline states).
[[nodiscard]] std::string MicaHeaderPrefix();

/// Validates and expands a `/v1/systemone` JSON request.
/// Throws `std::invalid_argument` on contract violations.
[[nodiscard]] ParsedSystemOneRequest ParseSystemOneRequest(
    const json::Value& request);

/// Loads a Mica calibration JSON file (`{"temperature": T[, "noul_logit_bias":
/// B]}`). Throws `std::invalid_argument` on invalid calibration files.
[[nodiscard]] MicaCalibration LoadMicaCalibrationFile(const std::string& path);

/// Parses a Mica calibration JSON value.
[[nodiscard]] MicaCalibration ParseMicaCalibration(const json::Value& value);

/// Applies temperature scaling (and optional noul logit bias) followed by
/// numerically stable softmax in double precision.
[[nodiscard]] std::vector<double> CalibratedDistribution(
    std::span<const float> logits, JudgmentKind kind,
    const MicaCalibration& calibration);

/// Computes the Poisson-binomial count distribution from independent inclusion
/// probabilities.
[[nodiscard]] std::vector<double> CountDistribution(
    std::span<const double> inclusion_probabilities);

/// Builds the typed answer object for one row given its probability vector
/// (in [false, true] order for Noul, candidate order for Choice/Score).
[[nodiscard]] json::Value BuildTypedResult(
    const JudgmentRow& row, std::span<const double> probabilities);

/// Builds the typed result for a `multi: true` Choice row.
[[nodiscard]] json::Value AssembleMultiResult(
    const JudgmentRow& row, std::span<const double> inclusion_probabilities);

/// Packages all plain + multi answers, optional usage, and latency into the
/// `/v1/systemone` response object.
[[nodiscard]] json::Value BuildSystemOneResponse(
    const ParsedSystemOneRequest& parsed,
    const std::vector<std::vector<double>>& plain_probabilities,
    const std::vector<std::vector<double>>& expanded_probabilities,
    std::string_view model_id, std::size_t input_tokens, double latency_ms);

/// Recovery action after a mid-prefill cancellation inside MicaDecisionRunner.
enum class MicaCancelRecovery : std::uint8_t {
  kInvalidateAndReset,
  kRestorePinnedState,
  kResetExecutor,
};

[[nodiscard]] constexpr MicaCancelRecovery ResolveCancelRecovery(
    bool in_prefix_prep, std::size_t pinned_len) noexcept {
  if (in_prefix_prep)
    return MicaCancelRecovery::kInvalidateAndReset;
  return pinned_len > 0 ? MicaCancelRecovery::kRestorePinnedState
                        : MicaCancelRecovery::kResetExecutor;
}

/// Split ranges for `--long-input` prefill over `[lo, hi)`:
///   - `[head_exact_lo, head_exact_hi)`: system prompt / header prefix (always
///   exact)
///   - `[long_lo, long_hi)`: long state body running with `upper_stale_cut`
///   - `[exact_lo, exact_hi)`: trailing exact tail before `</state>`
struct LongInputSplit {
  std::size_t head_exact_lo{0};
  std::size_t head_exact_hi{0};
  std::size_t long_lo{0};
  std::size_t long_hi{0};
  std::size_t exact_lo{0};
  std::size_t exact_hi{0};
};

[[nodiscard]] LongInputSplit ComputeLongInputSplit(
    std::size_t lo, std::size_t hi, std::size_t long_start,
    std::size_t exact_header_end = 0) noexcept;

/// Whether a cached state prefix of length `cached_len` (built with
/// `cached_long_start` when `active_long` is true) can be incrementally
/// extended to `target_len` with `target_long_start` without creating a
/// `[STALE|EXACT|STALE|EXACT]` sandwich.
[[nodiscard]] constexpr bool CanExtendCachedState(
    std::size_t cached_len, std::size_t target_len, bool active_long,
    std::size_t cached_long_start, std::size_t target_long_start) noexcept {
  if (cached_len == 0 || cached_len >= target_len)
    return false;
  if (!active_long)
    return true;
  // Pure-stale snapshot ending at `cached_long_start` (no exact tail baked in)
  // can be extended across any growing transcript where `target_long_start >=
  // cached_len`, resuming stale prefill at `cached_len` before running the new
  // exact tail `[target_long_start, target_len)`.
  if (cached_len == cached_long_start)
    return target_long_start >= cached_len;
  return target_long_start == cached_long_start &&
         cached_long_start <= cached_len;
}

/// Partitions unique prompts in a single request into exact vs `--long-input`
/// groups. When any prompt in the batch requires exact state for the shared
/// `state_cut`, all prompts reuse that exact state instead of switching caches
/// and redundantly re-prefilling `[header_len, state_cut)` in stale mode.
struct LongInputPartition {
  std::size_t long_start{0};
  std::vector<std::size_t> exact_group;
  std::vector<std::size_t> long_group;
};

[[nodiscard]] LongInputPartition PartitionLongInputBatch(
    bool long_input_enabled, bool matches_header, std::size_t header_len,
    std::size_t state_cut, std::span<const std::size_t> prompt_lengths,
    std::size_t min_prompt_tokens, std::size_t exact_tail_tokens);

}  // namespace gufo::models::qwen::mica

#endif  // GUFO_MODELS_QWEN_MICA_CONTRACT_HPP_
