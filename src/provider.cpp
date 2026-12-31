#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/mica_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/mica_decision_runner.hpp"
#include "src/mica_probe.hpp"

void mica_provider_register(gufo::ext::Registry& registry) {
  const auto& provider =
      gufo::ext::generated::extension_mica::kProvider_mica_4b;
  registry.AddProvider(provider);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddDecisionProvider({
      .id = provider.id,
      .probe = &gufo::models::qwen::mica::ProbeMica,
      .resolve = nullptr,
      .create = &gufo::models::qwen::mica::CreateMicaDecisionRunner,
      .default_context_tokens = 32768,
  });
#endif
}
