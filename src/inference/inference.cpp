#include <bit>
#include <cassert>
#include <cstdint>
#include <prometheus/gauge.h>
#include <prometheus/histogram.h>
#include <prometheus/info.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>
#include <ggml.h>

#include <zinferlm/events.h>
#include <zinferlm/models.h>
#include <zinferlm/tokenizer.h>

#include "graph.hpp"
#include "inference.h"
#include "logging/log.h"
#include "metrics/metrics.hpp"
#include "models/model_impl.h"

#ifdef ZINFER_NVTX_ENABLED
#include <cub/detail/nvtx.cuh>
#endif

namespace zinferlm {
namespace internal {

Inference::Inference(size_t max_ctx, size_t max_tokens, size_t tokens_per_step,
                     bool dry_run, bool debug_gf)
    : dry_run_(dry_run), max_ctx_(max_ctx), max_tokens_(max_tokens),
      max_batched_tokens_per_step_(tokens_per_step), debug_(debug_gf) {
  debug_cb_data_.debug_mode = debug_;
  auto &model_impl = zinferlm::Model::instance().impl();
  auto backend_ptrs = model_impl.backends();
  sched_ = ggml_backend_sched_ptr{ggml_backend_sched_new(
      backend_ptrs.data(), nullptr, backend_ptrs.size(), 16384, false, true)};
  cached_graphs_.resize(max_cached_graph_seq_size_);
  init_metrics();
  reserve_memory();
}

bool Inference::reserve_memory() {
  if (reserved) {
    return true;
  }
  auto &model_impl = zinferlm::Model::instance().impl();
  zinferlm::model_config_t cfg = model_impl.config();

  ComputeGraph graph = ComputeGraph::create_graph(max_tokens_, max_ctx_,
                                                  max_batched_tokens_per_step_);

  metrics_.max_ctx->Add({}).Set(max_ctx_);
  metrics_.max_output_tokens->Add({}).Set(max_tokens_);
  metrics_.max_batched_tokens_per_step->Add({}).Set(
      max_batched_tokens_per_step_);

  if (!dry_run_) {
    graph.set_backend(sched_.get(), model_impl.get_backend());
  }

  std::vector<ggml_backend *> backends = model_impl.backends();
  backend_sizes_.assign(backends.size(), 0);

  bool ok = true;
  if (dry_run_) {
    std::vector<ggml_backend_buffer_type_t> bufts;
    bufts.reserve(backends.size());
    for (ggml_backend *backend : backends) {
      bufts.push_back(ggml_backend_get_default_buffer_type(backend));
    }

    ggml_gallocr_t galloc =
        ggml_gallocr_new_n(bufts.data(), static_cast<int>(bufts.size()));
    ggml_gallocr_reserve_n_size(galloc, graph.graph(), nullptr, nullptr,
                                backend_sizes_.data());
    ggml_gallocr_free(galloc);
  } else {
    ok = ggml_backend_sched_reserve(sched_.get(), graph.graph());
    if (ok) {
      for (size_t i = 0; i < backends.size(); i++) {
        backend_sizes_[i] =
            ggml_backend_sched_get_buffer_size(sched_.get(), backends[i]);
        metrics_.reserved_memory_size
            ->Add({{"backend", ggml_backend_name(backends[i])}})
            .Set(backend_sizes_[i]);
      }
    }
  }

  size_ = 0;
  for (size_t bytes : backend_sizes_) {
    size_ += bytes;
  }
  metadata_size_ = ggml_used_mem(graph.ctx());

  if (ok) {
    LOG_INF("compute buffers reserved: max_tokens=%zu max_ctx=%zu "
            "size=%zu metadata=%zu dry_run=%d\n",
            max_tokens_, max_ctx_, size_, metadata_size_, (int)dry_run_);
    for (size_t i = 0; i < backends.size(); i++) {
      LOG_INF("  backend %s: %zu bytes\n", ggml_backend_name(backends[i]),
              backend_sizes_[i]);
    }
  } else {
    LOG_ERR("compute buffer reservation FAILED (tokens=%zu ctx=%zu)\n",
            max_tokens_, max_ctx_);
    throw std::runtime_error("Unable to allocate memory");
  }
  reserved = ok;
  return ok;
}

bool Inference::prepare(ComputeGraph &graph) {
  auto &model_impl = zinferlm::Model::instance().impl();
  ggml_backend_sched_reset(sched_.get());
  graph.set_backend(sched_.get(), model_impl.get_backend());

  if (!ggml_backend_sched_alloc_graph(sched_.get(), graph.graph())) {
    LOG_ERR("Failed to allocate scheduler memory\n");
    return false;
  }
  return true;
}

void Inference::compute(ggml_cgraph *gf, const graph_input_t &input) {
  auto nvtx_cb = [](ggml_tensor *t, bool ask, void *user_data) -> bool {
    if (ask) {
      const char *label = (t->name[0] != '\0') ? t->name : ggml_op_name(t->op);
#ifdef ZINFER_NVTX_ENABLED
      nvtxRangePushA(label);
#endif
    } else {
#ifdef ZINFER_NVTX_ENABLED
      nvtxRangePop();
#endif
    }
    return true;
  };
  debug_cb_data_.debug_mode = debug_;
  if (debug_) {
    ggml_backend_sched_set_eval_callback(sched_.get(), debug_eval_callback,
                                         &debug_cb_data_);
  }

  if (debug_) {
    std::string tokens_str;
    for (auto t : input.tokens) {
      tokens_str += std::to_string(t) + ", ";
    }
    LOG_DBG("Input Tokens: [ %s]\n", tokens_str.c_str());
  }

#ifdef ZINFER_NVTX_ENABLED
  nvtxRangePushA("graph_compute");
#endif
  auto status = ggml_backend_sched_graph_compute(sched_.get(), gf);
#ifdef ZINFER_NVTX_ENABLED
  nvtxRangePop();
#endif
  if (status != GGML_STATUS_SUCCESS) {
    LOG_ERR("Graph compute failed with status: %d\n", (int)status);
  }
}

std::pair<std::vector<float>, int64_t> Inference::predict(graph_input_t &input,
                                                          size_t n_tokens,
                                                          size_t total_filled,
                                                          SeqType seq_type) {
  GGML_ASSERT(!dry_run_ && "predict() on a measure-only Inference");
  auto &model_impl = zinferlm::Model::instance().impl();
  zinferlm::model_config_t cfg = model_impl.config();
  double init_duration;
  ComputeGraph graph;
  LOG_DBG("Running compute ctx_len=%zu, total_tokens=%zu\n", total_filled,
          n_tokens);
  int cached_seq = std::countr_zero(n_tokens);
  if (seq_type == SeqType::DECODE_ONLY &&
      cached_seq < max_cached_graph_seq_size_ &&
      cached_graphs_[cached_seq].contains(total_filled)) {
    graph = std::move(cached_graphs_[cached_seq][total_filled]);
    LOG_DBG("Reusing graph ctx_len=%zu\n", total_filled);
  } else {
    graph = ComputeGraph::create_graph(n_tokens, total_filled,
                                       input.offsets.size());
  }

  prepare(graph);
  graph.set_input(input);

  double compute_duration;
  {
    ScopedObserver _(&compute_duration);
    compute(graph.graph(), input);
  }
  LOG_DBG("compute completed duration(ms)=%f\n", compute_duration);
  ggml_tensor *output = graph.output();
  std::vector<float> logits(input.offsets.size() * output->ne[0]);
  ggml_backend_tensor_get(output, logits.data(), 0,
                          output->ne[0] * output->ne[1] *
                              ggml_type_size(output->type));
  if (seq_type == SeqType::DECODE_ONLY &&
      cached_seq < max_cached_graph_seq_size_ &&
      total_filled < CTX_BUCKET_RANGE.second) {
    cached_graphs_[cached_seq][total_filled] = std::move(graph);
  }
  return std::make_pair(logits, output->ne[0]);
}

void Inference::init_metrics() {
  ZinferMetrics &metrics = ZinferMetrics::instance();
  metrics_.reserved_memory_size =
      &prometheus::BuildGauge()
           .Name("zinfer_runtime_reserved_memeory_bytes")
           .Help("Reserved memory for running computation in bytes")
           .Register(metrics.get_registry());
  metrics_.max_ctx = &prometheus::BuildGauge()
                          .Name("zinfer_runtime_max_ctx")
                          .Help("Maximum Context the computation can handle")
                          .Register(metrics.get_registry());
  metrics_.max_output_tokens =
      &prometheus::BuildGauge()
           .Name("zinfer_runtime_max_output_tokens")
           .Help("Maximum tokens the computation can generate per prompt")
           .Register(metrics.get_registry());
  metrics_.max_batched_tokens_per_step =
      &prometheus::BuildGauge()
           .Name("zinfer_runtime_max_batches")
           .Help("Maximum batches the computation can handle")
           .Register(metrics.get_registry());
}
} // namespace internal
} // namespace zinferlm
