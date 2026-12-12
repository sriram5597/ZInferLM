#include "samplers.h"
#include "logging/log.h"

#include "metrics/metrics.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <ostream>
#include <random>
#include <utility>

namespace zinferlm {
namespace internal {

Sampler::Sampler() : temp_(0.0), top_k_(0), top_p_(1.0) {}

Sampler::Sampler(sampler_params_t params, std::mt19937 *rng)
    : temp_(params.temperature), top_k_(params.top_k), top_p_(params.top_p),
      rng_(rng) {}

std::mt19937 &Sampler::rng() {
  if (rng_ != nullptr) {
    return *rng_;
  }
  static thread_local std::mt19937 fallback{std::random_device{}()};
  return fallback;
}

std::pair<uint64_t, float> Sampler::greedy_(std::span<const float> logits) {
  auto max_logit = std::max_element(logits.begin(), logits.end());
  uint64_t max_ele = std::distance(logits.begin(), max_logit);
  return std::pair<uint64_t, float>(max_ele, *max_logit);
}

std::vector<float> Sampler::softmax_(std::span<const float> logits) {
  float m = *std::max_element(logits.begin(), logits.end());
  std::vector<float> p(logits.size());
  double sum = 0.0;
  for (size_t i = 0; i < logits.size(); i++) {
    p[i] = std::exp(logits[i] - m);
    sum += p[i];
  }
  for (auto &v : p)
    v /= sum;
  return p;
}

std::pair<uint64_t, float>
Sampler::top_k_sample_(std::span<const float> logits) {
  size_t k = std::min<size_t>(top_k_, logits.size());
  std::vector<float> vals(logits.begin(), logits.end());
  std::partial_sort(vals.begin(), vals.begin() + k, vals.end(),
                    std::greater<float>());
  float threshold = vals[k - 1];
  for (auto &l : vals) {
    if (l < threshold)
      l = -INFINITY;
  }
  auto probs = softmax_(vals);
  double cum = 0.0;

  std::uniform_real_distribution<float> dist(0.0f, 1.0f);
  double rand = dist(rng());
  for (size_t i = 0; i < probs.size(); i++) {
    if (probs[i] <= 0.0f)
      continue;
    cum += probs[i];
    if (cum >= rand) {
      return std::pair<uint64_t, float>{i, probs[i]};
    }
  }
  return std::pair<uint64_t, float>{logits.size() - 1, probs.back()};
}

std::pair<uint64_t, float>
Sampler::top_p_sample_(std::span<const float> logits) {
  auto probs = softmax_(logits);
  std::vector<std::pair<uint64_t, float>> prob_pairs;
  for (size_t i = 0; i < probs.size(); i++) {
    prob_pairs.push_back({i, probs[i]});
  }
  std::sort(prob_pairs.begin(), prob_pairs.end(),
            [](auto a, auto b) { return a.second > b.second; });
  float cum = 0.0;
  size_t cutoff_ind = logits.size();
  for (size_t i = 0; i < prob_pairs.size(); i++) {
    cum += prob_pairs[i].second;
    if (cum >= top_p_) {
      cutoff_ind = i + 1;
      break;
    }
  }
  prob_pairs.resize(cutoff_ind);
  LOG_DBG("[Top-p Sample] Cutoff size: %zu\n", cutoff_ind);
  std::vector<double> weights(prob_pairs.size());
  for (size_t i = 0; i < weights.size(); i++) {
    weights[i] = static_cast<double>(prob_pairs[i].second / cum);
  }
  std::discrete_distribution<uint32_t> dist(weights.begin(), weights.end());
  return prob_pairs[dist(rng())];
}

std::pair<uint64_t, float> Sampler::sample(std::span<const float> logits) {
  if (logits.empty()) {
    return std::pair<uint64_t, float>{0, 0.0f};
  }

  if (temp_ <= 0.0f) {
    LOG_DBG("Using greedy technique for sampling\n");
    return greedy_(logits);
  }

  std::vector<float> scaled;
  std::span<const float> in = logits;
  if (temp_ != 1.0f) {

    double temp_duration;
    {
      ScopedObserver _(&temp_duration);
      scaled.assign(logits.begin(), logits.end());
      for (auto &l : scaled) {
        l /= temp_;
      }
    }
    LOG_DBG("Applying temperature temp=%.2f duration=%.2f\n", temp_,
            temp_duration);
    in = scaled;
  }

  if (top_k_ > 0 && top_k_ < in.size()) {
    LOG_DBG("Using top_k sampling top_k=%d\n", top_k_);
    return top_k_sample_(in);
  }

  LOG_DBG("using top_p sampling top_p=%.2f\n", top_p_);
  return top_p_sample_(in);
}

} // namespace internal
} // namespace zinferlm
