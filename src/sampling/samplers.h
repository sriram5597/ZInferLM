#pragma once

#include <cstdint>
#include <random>
#include <span>
#include <utility>
#include <vector>

namespace zinferlm {
namespace internal {

struct sampler_params_t {
  float temperature;
  uint32_t top_k;
  float top_p;
};

class Sampler {
private:
  float temp_;
  uint32_t top_k_;
  float top_p_;
  // Optional per-sequence generator; when null a thread-local fallback is used.
  std::mt19937 *rng_ = nullptr;

  std::mt19937 &rng();
  std::pair<uint64_t, float> greedy_(std::span<const float> logits);
  std::pair<uint64_t, float> top_k_sample_(std::span<const float> logits);
  std::vector<float> softmax_(std::span<const float> logits);
  std::pair<uint64_t, float> top_p_sample_(std::span<const float> logits);

public:
  explicit Sampler(sampler_params_t params, std::mt19937 *rng = nullptr);
  Sampler();
  std::pair<uint64_t, float> sample(std::span<const float> logits);
};

} // namespace internal
} // namespace zinferlm
