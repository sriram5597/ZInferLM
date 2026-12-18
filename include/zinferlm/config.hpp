#pragma once
#include <cstddef>
#include <memory>
#include <mutex>
#include <string>

#include <zinferlm/export.h>

namespace zinferlm {
struct config_t {
  /*
  size_t prefill_chunk_size = 192;
  size_t max_tokens = 512;
  size_t max_ctx = 1024;
  size_t max_batched_tokens_per_step = 16;
  float mem_util = 0.5;
  */
  size_t prefill_chunk_size = 512;
  size_t max_tokens = 1024;
  size_t max_ctx = 4096;
  size_t max_batched_tokens_per_step = 4;
  float mem_util = 0.025;
  bool debug_graph = false;
  // When non-empty, the logits passed to the sampler are dumped to this file
  // as raw float32, overwriting the file on each sampling step so only the
  // latest logits are kept.
  std::string logits_out_path;
};

class ZINFERLM_API ConfigManager {
private:
  const config_t config_;

  inline static std::unique_ptr<ConfigManager> instance_ = nullptr;
  inline static std::once_flag init_flag_;

  explicit ConfigManager(config_t cfg) noexcept : config_(std::move(cfg)) {}

  ConfigManager(const ConfigManager &) = delete;
  ConfigManager &operator=(const ConfigManager &) = delete;
  ConfigManager(ConfigManager &&) = delete;
  ConfigManager &operator=(ConfigManager &&) = delete;

public:
  static void init(config_t config);
  static const config_t &get_config();
};
} // namespace zinferlm
