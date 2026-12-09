#pragma once

#include <cstddef>
#include <cstdint>
#include <prometheus/family.h>
#include <prometheus/gauge.h>
#include <prometheus/info.h>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>
#include <zinferlm/models.h>

#include "engine/debug.h"
#include "graph.hpp"
#include "models/model_impl.h"
#include "sampling/samplers.h"

namespace zinferlm {
namespace internal {
enum SeqType {
  DECODE_ONLY,
  MIXED,
};

struct runtime_metrics_t {
  prometheus::Family<prometheus::Gauge> *reserved_memory_size;
  prometheus::Family<prometheus::Gauge> *max_ctx;
  prometheus::Family<prometheus::Gauge> *max_output_tokens;
  prometheus::Family<prometheus::Gauge> *max_batched_tokens_per_step;
  prometheus::Family<prometheus::Gauge> *prefill_chunk_size;
};

constexpr std::pair<size_t, size_t> CTX_BUCKET_RANGE = {256, 4096};

class Inference {
private:
  ggml_backend_sched_ptr sched_;
  Sampler sampler_;

  int max_batched_tokens_per_step_ = 16;
  uint32_t prefill_chunksize_ = 16;
  bool reserved = false;
  bool dry_run_ = false;
  size_t size_ = 0;
  size_t metadata_size_ = 0;
  std::vector<size_t> backend_sizes_;

  std::unordered_map<size_t, ggml_cgraph *> cached_graphs_;

  bool debug_ = false;
  DebugCallbackData debug_cb_data_;

  runtime_metrics_t metrics_;

  ggml_cgraph *new_graph_(size_t n_tokens, size_t total_filled);
  ggml_cgraph *create_graph_(const graph_input_t &input, size_t n_tokens,
                             size_t total_filled);
  void set_output(ggml_tensor *out);
  bool prepare(ComputeGraph &graph);
  void compute(ggml_cgraph *gf, const graph_input_t &input);
  bool reserve_memory();
  void init_metrics();
  void init_ctx_(size_t n_op);
  void pad_input_(graph_input_t &input, size_t total_filled,
                  size_t aligned_ctx);

public:
  explicit Inference(uint32_t p_chunk_size, bool dry_run = false);
  std::string invoke(std::string input, uint32_t max_tokens);
  std::pair<std::vector<float>, int64_t> predict(graph_input_t &input,
                                                 size_t n_tokens,
                                                 size_t total_filled,
                                                 SeqType seq_type);

  // Bytes reserved for compute buffers (all backends).
  size_t compute_size() const { return size_; }
  // Host bytes used by the measure graph.
  size_t metadata_size() const { return metadata_size_; }
  // Per-backend compute-buffer bytes, in model backend order.
  const std::vector<size_t> &backend_sizes() const { return backend_sizes_; }

  void set_debug(bool enabled) { debug_ = enabled; }
  void set_sampler(Sampler &sampler) { sampler_ = sampler; }
};

} // namespace internal
} // namespace zinferlm
