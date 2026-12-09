#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include <cstdint>
#include <vector>
namespace zinferlm {
namespace internal {

struct graph_input_t {
  std::vector<int32_t> tokens;
  std::vector<int32_t> positions;
  std::vector<ggml_fp16_t> causal_mask;
  std::vector<int32_t> cache_lookup_rows;
  std::vector<int64_t> cache_write_rows;
  std::vector<int32_t> offsets;
};

struct graph_inp_tensors_t {
  ggml_tensor *tokens;
  ggml_tensor *positions;
  ggml_tensor *causal_mask;
  ggml_tensor *cache_lookup_rows;
  ggml_tensor *cache_write_rows;
  ggml_tensor *offsets;
};

class ComputeGraph {
private:
  ggml_context_ptr ctx_;
  ggml_cgraph *gf_;
  ggml_tensor *output_;
  graph_inp_tensors_t inp_tensors_;

  void create_ctx_();
  ComputeGraph() = default;

  graph_inp_tensors_t create_input_tensors_(size_t n_tokens, size_t ctx_len,
                                            size_t tokens_per_step);
  void init(size_t n_tokens, size_t ctx_len,
                                   size_t tokens_per_step);

public:
  ggml_cgraph *get_graph(const graph_input_t &input, size_t ctx_len,
                         size_t n_tokens);
  static ComputeGraph create_graph(size_t n_tokens, size_t ctx_len,
                                   size_t tokens_per_step);
  static ComputeGraph &instance();
  void set_backend(ggml_backend_sched *sched, ggml_backend *backend);
  void set_input(const graph_input_t &input);

  ggml_cgraph *graph() { return gf_; }
  ggml_context *ctx() { return ctx_.get(); }
  ggml_tensor *output() { return output_; }
};
} // namespace internal
} // namespace zinferlm
