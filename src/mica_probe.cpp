#include "src/mica_probe.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen::mica {
namespace {

bool ContainsCaseInsensitive(std::string_view haystack,
                             std::string_view needle) noexcept {
  if (needle.empty())
    return true;
  if (haystack.size() < needle.size())
    return false;
  const auto it =
      std::search(haystack.begin(), haystack.end(), needle.begin(),
                  needle.end(), [](unsigned char a, unsigned char b) {
                    return std::tolower(a) == std::tolower(b);
                  });
  return it != haystack.end();
}

bool EndsWithGguf(const std::filesystem::path& path) {
  auto ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return ext == ".gguf";
}

}  // namespace

std::string ResolveMicaGgufPath(std::string_view model_root) {
  try {
    const std::filesystem::path p(model_root);
    if (!std::filesystem::exists(p)) {
      return {};
    }
    if (std::filesystem::is_regular_file(p)) {
      return EndsWithGguf(p) ? p.string() : std::string{};
    }
    if (!std::filesystem::is_directory(p)) {
      return {};
    }
    const auto preferred = p / "mica-v0.5-4b-Q8_0.gguf";
    if (std::filesystem::is_regular_file(preferred)) {
      return preferred.string();
    }
    std::vector<std::string> matches;
    for (const auto& entry : std::filesystem::directory_iterator(p)) {
      if (!entry.is_regular_file())
        continue;
      const auto& candidate = entry.path();
      if (EndsWithGguf(candidate) &&
          ContainsCaseInsensitive(candidate.filename().string(), "mica")) {
        matches.push_back(candidate.string());
      }
    }
    if (matches.size() == 1) {
      return matches.front();
    }
    return {};
  } catch (...) {
    return {};
  }
}

bool ProbeMicaGguf(const core::GgufReader& reader, std::string_view path_hint) {
  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  if (architecture != "qwen35") {
    return false;
  }
  const auto embedding_length =
      reader.GetMetadataUint64("qwen35.embedding_length").value_or(0);
  const auto block_count =
      reader.GetMetadataUint64("qwen35.block_count").value_or(0);
  if (embedding_length != 2560 || block_count != 32) {
    return false;
  }
  const auto head_count =
      reader.GetMetadataUint64("qwen35.attention.head_count").value_or(0);
  const auto head_count_kv =
      reader.GetMetadataUint64("qwen35.attention.head_count_kv").value_or(0);
  const auto key_length =
      reader.GetMetadataUint64("qwen35.attention.key_length").value_or(0);
  const auto full_attention_interval =
      reader.GetMetadataUint64("qwen35.full_attention_interval").value_or(0);
  const auto ssm_conv_kernel =
      reader.GetMetadataUint64("qwen35.ssm.conv_kernel").value_or(0);
  const auto ssm_state_size =
      reader.GetMetadataUint64("qwen35.ssm.state_size").value_or(0);
  const auto ssm_group_count =
      reader.GetMetadataUint64("qwen35.ssm.group_count").value_or(0);
  const auto ssm_time_step_rank =
      reader.GetMetadataUint64("qwen35.ssm.time_step_rank").value_or(0);
  const auto ssm_inner_size =
      reader.GetMetadataUint64("qwen35.ssm.inner_size").value_or(0);
  if (head_count == 0 || head_count_kv == 0 || head_count_kv > head_count ||
      key_length == 0 || full_attention_interval == 0 || ssm_conv_kernel == 0 ||
      ssm_state_size == 0 || ssm_group_count == 0 || ssm_time_step_rank == 0 ||
      ssm_inner_size == 0) {
    return false;
  }
  if (reader.HasVisionTensors()) {
    return false;
  }
  const auto name = reader.GetMetadataString("general.name").value_or("");
  const std::string filename =
      std::filesystem::path(path_hint).filename().string();
  if (!ContainsCaseInsensitive(name, "mica") &&
      !ContainsCaseInsensitive(filename, "mica")) {
    return false;
  }
  return true;
}

bool ProbeMica(std::string_view model_root) {
  const std::string gguf_path = ResolveMicaGgufPath(model_root);
  if (gguf_path.empty()) {
    return false;
  }
  try {
    std::string err;
    auto reader = core::GgufReader::OpenFile(gguf_path, &err);
    if (!reader) {
      return false;
    }
    return ProbeMicaGguf(*reader, gguf_path);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::qwen::mica
