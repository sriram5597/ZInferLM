#include "graph.hpp"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "models/model_impl.h"
#include "zinferlm/models.h"
#include <cstdint>

namespace zinferlm {
namespace internal {

ComputeGraph &ComputeGraph::instance() {
  static ComputeGraph inst;
  return inst;
}

void ComputeGraph::create_ctx_() {
  auto cfg = zinferlm::Model::instance().config();
  size_t op_estimate = cfg.n_blocks * 64 + 256;
  uint64_t ctx_size = op_estimate * ggml_tensor_overhead() +
                      ggml_graph_overhead_custom(op_estimate, false) + 1024;
  ggml_init_params params = {
      .mem_size = ctx_size, .mem_buffer = nullptr, .no_alloc = true};
  ctx_ = ggml_context_ptr{ggml_init(params)};
}

graph_inp_tensors_t
ComputeGraph::create_input_tensors_(size_t n_tokens, size_t ctx_len,
                                    size_t tokens_per_step) {
  graph_inp_tensors_t inp_tensors;
  inp_tensors.tokens = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, n_tokens);
  ggml_set_input(inp_tensors.tokens);
  ggml_set_name(inp_tensors.tokens, "input");

  inp_tensors.positions =
      ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, n_tokens);
  ggml_set_input(inp_tensors.positions);
  ggml_set_name(inp_tensors.positions, "positions");

  inp_tensors.causal_mask =
      ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F16, ctx_len, n_tokens);
  ggml_set_input(inp_tensors.causal_mask);
  ggml_set_name(inp_tensors.causal_mask, "causal_mask");

  inp_tensors.cache_lookup_rows =
      ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, ctx_len);
  ggml_set_input(inp_tensors.cache_lookup_rows);
  ggml_set_name(inp_tensors.cache_lookup_rows, "lookup_rows");

  inp_tensors.cache_write_rows =
      ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I64, n_tokens);
  ggml_set_input(inp_tensors.cache_write_rows);
  ggml_set_name(inp_tensors.cache_write_rows, "write_rows");

  inp_tensors.offsets =
      ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_I32, tokens_per_step);
  ggml_set_input(inp_tensors.offsets);
  ggml_set_name(inp_tensors.offsets, "seq_offsets");

  return inp_tensors;
}

void ComputeGraph::set_backend(ggml_backend_sched *sched,
                               ggml_backend *backend) {
  std::vector<ggml_tensor *> input_tensors = {inp_tensors_.tokens,
                                              inp_tensors_.positions,
                                              inp_tensors_.causal_mask,
                                              inp_tensors_.cache_write_rows,
                                              inp_tensors_.cache_lookup_rows,
                                              inp_tensors_.offsets};
  for (auto &t : input_tensors) {

    ggml_backend_sched_set_tensor_backend(sched, t, backend);
  }
}

void ComputeGraph::init(size_t n_tokens, size_t ctx_len,
                        size_t tokens_per_step) {

  auto &model_impl = zinferlm::Model::instance().impl();
  zinferlm::model_config_t cfg = model_impl.config();
  create_ctx_();
  gf_ = ggml_new_graph(ctx_.get());
  inp_tensors_ = create_input_tensors_(n_tokens, ctx_len, tokens_per_step);
  ggml_tensor *model_out =
      model_impl.build_graph(ctx_.get(), gf_, inp_tensors_);
  output_ = ggml_get_rows(ctx_.get(), model_out, inp_tensors_.offsets);
  ggml_build_forward_expand(gf_, output_);
}

ComputeGraph ComputeGraph::create_graph(size_t n_tokens, size_t ctx_len,
                                        size_t tokens_per_step) {
  ComputeGraph c_graph;
  c_graph.init(n_tokens, ctx_len, tokens_per_step);
  return c_graph;
}

void ComputeGraph::set_input(const graph_input_t &input) {
  ggml_backend_tensor_set(inp_tensors_.tokens, input.tokens.data(), 0,
                          input.tokens.size() * sizeof(int32_t));
  ggml_backend_tensor_set(inp_tensors_.positions, input.positions.data(), 0,
                          input.positions.size() * sizeof(int32_t));
  ggml_backend_tensor_set(inp_tensors_.causal_mask, input.causal_mask.data(), 0,
                          input.causal_mask.size() * sizeof(ggml_fp16_t));
  ggml_backend_tensor_set(inp_tensors_.cache_lookup_rows,
                          input.cache_lookup_rows.data(), 0,
                          input.cache_lookup_rows.size() * sizeof(int32_t));
  ggml_backend_tensor_set(inp_tensors_.cache_write_rows,
                          input.cache_write_rows.data(), 0,
                          input.cache_write_rows.size() * sizeof(int64_t));
  ggml_backend_tensor_set(inp_tensors_.offsets, input.offsets.data(), 0,
                          input.offsets.size() * sizeof(int32_t));
}

} // namespace internal
} // namespace zinferlm
