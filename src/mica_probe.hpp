#ifndef GUFO_MODELS_QWEN_MICA_PROBE_HPP_
#define GUFO_MODELS_QWEN_MICA_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::core {
class GgufReader;
}

namespace gufo::models::qwen::mica {

/// Resolves either a direct .gguf file or a model directory containing a Mica
/// GGUF artifact (preferring `mica-v0.5-4b-Q8_0.gguf`, else a single
/// `*mica*.gguf` file). Returns empty string if no unique artifact is found.
[[nodiscard]] std::string ResolveMicaGgufPath(std::string_view model_root);

/// Returns true if `reader` is a dense Qwen3.5-4B Mica decision GGUF
/// (`general.architecture == "qwen35"`, `embedding_length == 2560`,
/// `block_count == 32`, and `general.name` or `path_hint` contains `"mica"`
/// case-insensitively).
[[nodiscard]] bool ProbeMicaGguf(const core::GgufReader& reader,
                                 std::string_view path_hint = {});

/// DecisionProvider probe callback for `model_root`.
[[nodiscard]] bool ProbeMica(std::string_view model_root);

}  // namespace gufo::models::qwen::mica

#endif  // GUFO_MODELS_QWEN_MICA_PROBE_HPP_
