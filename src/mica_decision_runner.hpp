#ifndef GUFO_MODELS_QWEN_MICA_DECISION_RUNNER_HPP_
#define GUFO_MODELS_QWEN_MICA_DECISION_RUNNER_HPP_

#include <gufo/ext/decision.hpp>
#include <memory>
#include <string>

namespace gufo::models::qwen::mica {

#if defined(ENGINE_ENABLE_HIP)
[[nodiscard]] std::unique_ptr<ext::DecisionRunner> CreateMicaDecisionRunner(
    const ext::DecisionRunnerOptions& options, std::string* error);
#endif

}  // namespace gufo::models::qwen::mica

#endif  // GUFO_MODELS_QWEN_MICA_DECISION_RUNNER_HPP_
