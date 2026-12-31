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

}  // namespace gufo::models::qwen::mica

#endif  // GUFO_MODELS_QWEN_MICA_CONTRACT_HPP_
