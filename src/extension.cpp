#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/mica_constants.hpp>
#include <gufo/ext/registry.hpp>

#include "src/mica_probe.hpp"

void mica_register(gufo::ext::Registry& registry) {
  const auto& provider =
      gufo::ext::generated::extension_mica::kProvider_mica_4b;
  if (!provider.available) {
    registry.AddDecisionProvider({
        .id = provider.id,
        .probe = &gufo::models::qwen::mica::ProbeMica,
        .resolve = nullptr,
        .create = nullptr,
        .default_context_tokens = 32768,
    });
  }
}
