#include "cache.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <ostream>
#include <prometheus/gauge.h>
#include <prometheus/registry.h>
#include <string>
#include <utility>

#include "engine/measure.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"
#include "logging/log.h"
#include "metrics/metrics.hpp"

namespace zinferlm {
namespace internal {

KVCache::KVCache(ggml_backend *backend, int layers, int n_kv, int d_head,
                 ggml_type type)
    : layers_(layers), d_head_(d_head), n_kv_(n_kv), dtype_(type),
      blocks_used_(0) {
  block_size_ = 16;
  total_blocks_ = 1;
  backend_ = backend;
  pool_.resize(layers_);
  init_metrics();
  create_pool_();
  for (int i = 0; i < layers_; i++) {
    mark_external_tensor(pool_[i].entry.K);
    mark_external_tensor(pool_[i].entry.V);
  }
}

void KVCache::create_pool_() {
  size_t ctx_size = 2 * layers_ * ggml_tensor_overhead() + layers_ * 128 + 2;
  ggml_init_params params = {
      .mem_size = ctx_size,
      .mem_buffer = nullptr,
      .no_alloc = true,
  };
  ctx_kv_ = ggml_context_ptr{ggml_init(params)};
  for (int i = 0; i < layers_; i++) {
    pool_[i].entry.K = ggml_new_tensor_2d(
        ctx_kv_.get(), dtype_, d_head_ * n_kv_, block_size_ * total_blocks_);
    pool_[i].entry.V = ggml_new_tensor_2d(
        ctx_kv_.get(), dtype_, d_head_ * n_kv_, block_size_ * total_blocks_);
    ggml_set_name(pool_[i].entry.K, ("cache->k_l" + std::to_string(i)).c_str());
    ggml_set_name(pool_[i].entry.V, ("cache->v_l" + std::to_string(i)).c_str());
  }
}

size_t KVCache::reserve_memory(size_t avail_mem, size_t max_ctx, bool dry_run) {
  size_per_block_ =
      2ull * layers_ * d_head_ * n_kv_ * block_size_ * ggml_type_size(dtype_);
  size_t min_req_mem = max_ctx * (size_per_block_ / block_size_) + 1;
  total_blocks_ = (avail_mem - avail_mem % size_per_block_) / size_per_block_;
  if (dry_run) {
    return total_blocks_ * size_per_block_;
  }
  metrics_.cache_size_per_block->Add({}).Set(size_per_block_);
  metrics_.block_size->Add({}).Set(block_size_);
  LOG_INF("Creating kv cache layers=%d, block_size=%d, total_blocks=%zu, "
          "size_per_block=%zu, reserved_size=%zu, min_memory_required=%zu\n",
          layers_, block_size_, total_blocks_, size_per_block_,
          size_per_block_ * total_blocks_, min_req_mem);

  GGML_ASSERT(avail_mem > min_req_mem &&
              "Minimum memory requirement is not met");
  create_pool_();
  pad_block_ = total_blocks_ - 1;
  free_.resize(total_blocks_ - 1, true);
  blocks_.resize(total_blocks_ - 1);
  total_blocks_--;
  metrics_.total_blocks->Add({{{"device", ggml_backend_name(backend_)}}})
      .Set(total_blocks_);
  buffer_ = ggml_backend_buffer_ptr{ggml_backend_alloc_ctx_tensors_from_buft(
      ctx_kv_.get(), ggml_backend_get_default_buffer_type(backend_))};
  const size_t row_size = ggml_row_size(dtype_, d_head_ * n_kv_);
  const size_t pad_base = pad_block_ * block_size_ * row_size;
  const size_t pad_size = pad_base + block_size_ * row_size;
  for (auto &entry : pool_) {
    ggml_backend_tensor_memset(entry.entry.K, 0, pad_base,
                               block_size_ * row_size);
    ggml_backend_tensor_memset(entry.entry.V, 0, pad_base,
                               block_size_ * row_size);
  }
  metrics_.reserved_cache_size->Add({{{"device", ggml_backend_name(backend_)}}})
      .Set(ggml_backend_buffer_get_size(buffer_.get()));
  return ggml_backend_buffer_get_size(buffer_.get());
}

std::vector<ggml_tensor *> KVCache::tensors() const {
  std::vector<ggml_tensor *> out;
  out.reserve(pool_.size() * 2);
  for (const auto &entry : pool_) {
    out.push_back(entry.entry.K);
    out.push_back(entry.entry.V);
  }
  return out;
}

void KVCache::set_graph(ggml_cgraph *gf) { gf_ = gf; }

void KVCache::reset() {
  std::lock_guard<std::mutex> lock(mutex_);
  std::fill(free_.begin(), free_.end(), false);
  for (auto &b : blocks_) {
    b = {.slot_id = -1, .start_pos = 0, .num_entries = 0};
  }
  blocks_used_ = 0;
  metrics_.cache_blocks_used->Add({{"device", ggml_backend_name(backend_)}})
      .Set(blocks_used_);
  metrics_.cache_size_utilized->Add({{"device", ggml_backend_name(backend_)}})
      .Set(blocks_used_ * size_per_block_);

  usage_table_.clear();
}

int KVCache::alloc_block() {
  for (int i = 0; i < (int)free_.size(); i++) {
    if (free_[i]) {
      free_[i] = false;
      blocks_[i] = {.slot_id = -1, .start_pos = 0, .num_entries = 0};
      blocks_used_ += 1;
      metrics_.cache_blocks_used->Add({{"device", ggml_backend_name(backend_)}})
          .Increment();
      metrics_.cache_size_utilized
          ->Add({{"device", ggml_backend_name(backend_)}})
          .Set(blocks_used_ * size_per_block_);
      return i;
    }
  }
  return -1;
}

bool KVCache::can_accomodate(size_t total_tokens) {
  std::lock_guard<std::mutex> lock(mutex_);
  size_t required_blocks = (total_tokens + block_size_ - 1) / block_size_;
  return blocks_used_ + required_blocks <= total_blocks_;
}

bool KVCache::can_accomodate(int slot_id, size_t filled) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = usage_table_.find(slot_id);
  size_t allocated =
      it != usage_table_.end() ? it->second.block_list.size() : 0;
  size_t needed = (filled + block_size_ - 1) / block_size_;
  if (allocated >= needed) {
    return true;
  }
  return blocks_used_ + (needed - allocated) <= total_blocks_;
}

void KVCache::assign_blocks(int slot_id, size_t filled) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto &&it = usage_table_.find(slot_id);
  if (it == usage_table_.end()) {
    usage_table_[slot_id] = {.slot_id = slot_id, .seq_len = 0};
  }
  kv_cache_usage_t &usage = usage_table_[slot_id];
  size_t needed = (filled + block_size_ - 1) / block_size_;
  while (usage.block_list.size() < needed) {
    int b = alloc_block();
    if (b < 0) {
      LOG_WRN("assign blocks: OUT OF BLOCKS! seq=%d filled=%zu needed=%zu "
              "allocated=%zu\n",
              slot_id, filled, needed, usage.block_list.size());
      break;
    }
    usage.block_list.push_back(b);
  }
  LOG_DBG("assign_blocks: seq=%d filled=%zu needed=%zu allocated=%zu "
          "free_count=%zu\n",
          slot_id, filled, needed, usage.block_list.size(),
          total_blocks_ - blocks_used_);
}

void KVCache::free_blocks(int slot_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = usage_table_.find(slot_id);
  if (it == usage_table_.end()) {
    return;
  }
  LOG_INF("Removing kv cache blocks block_count=%zu\n",
          it->second.block_list.size());
  for (int b : it->second.block_list) {
    free_[b] = true;
    blocks_[b] = {.slot_id = -1, .start_pos = 0, .num_entries = 0};
    blocks_used_--;
  }
  metrics_.cache_blocks_used->Add({{"device", ggml_backend_name(backend_)}})
      .Set(blocks_used_);
  metrics_.cache_size_utilized->Add({{"device", ggml_backend_name(backend_)}})
      .Set(blocks_used_ * size_per_block_);
  usage_table_.erase(it);
}

std::vector<int32_t> KVCache::get_lookup_rows(int slot_id,
                                              size_t filled) const {
  const auto &blocks = usage_table_.at(slot_id).block_list;
  std::vector<int32_t> rows(filled);
  for (size_t p = 0; p < filled; p++) {
    rows[p] = blocks[p / block_size_] * block_size_ +
              static_cast<size_t>(p % block_size_);
  }
  return rows;
}

std::vector<int64_t> KVCache::get_write_rows(int slot_id, size_t past_tokens,
                                             size_t n_tokens) const {
  const auto &blocks = usage_table_.at(slot_id).block_list;
  std::vector<int64_t> rows(n_tokens);
  LOG_DBG(
      "get_write_rows: block_list.size=%zu blocks_count=%zu past_tokens=%zu "
      "n_tokens=%zu\n",
      blocks.size(), total_blocks_, past_tokens, n_tokens);
  for (size_t i = 0; i < n_tokens; i++) {
    size_t pos = past_tokens + i;
    size_t logical = pos / block_size_;
    if (logical >= blocks.size()) {
      LOG_DBG("get_write_rows: OOB logical=%zu >= block_list.size=%zu\n",
              logical, blocks.size());
      break;
    }
    rows[i] =
        blocks[logical] * block_size_ + static_cast<int>(pos % block_size_);
  }
  return rows;
}

void KVCache::write_kv(ggml_context *ctx, int layer, ggml_tensor *K,
                       ggml_tensor *V, ggml_tensor *write_rows) {
  const int emb_dim = d_head_ * n_kv_;
  const int n_tokens = K->ne[2];
  cache_entry_t &entry = pool_[layer].entry;
  ggml_tensor *K_cur = ggml_reshape_2d(ctx, K, emb_dim, n_tokens);
  ggml_tensor *V_cur = ggml_reshape_2d(ctx, V, emb_dim, n_tokens);

  ggml_build_forward_expand(gf_,
                            ggml_set_rows(ctx, entry.K, K_cur, write_rows));
  ggml_build_forward_expand(gf_,
                            ggml_set_rows(ctx, entry.V, V_cur, write_rows));
}

std::pair<ggml_tensor *, ggml_tensor *>
KVCache::get_slice(ggml_context *graph_ctx, int l, ggml_tensor *lookup_rows) {
  cache_entry_t &entry = pool_[l].entry;
  ggml_tensor *K_slice = ggml_get_rows(graph_ctx, entry.K, lookup_rows);
  ggml_tensor *V_slice = ggml_get_rows(graph_ctx, entry.V, lookup_rows);

  K_slice = ggml_view_3d(graph_ctx, K_slice, d_head_, lookup_rows->ne[0], n_kv_,
                         ggml_row_size(K_slice->type, d_head_ * n_kv_),
                         ggml_row_size(K_slice->type, d_head_), 0);
  V_slice = ggml_view_3d(graph_ctx, V_slice, d_head_, lookup_rows->ne[0], n_kv_,
                         ggml_row_size(V_slice->type, d_head_ * n_kv_),
                         ggml_row_size(V_slice->type, d_head_), 0);
  return std::make_pair(K_slice, V_slice);
}

void KVCache::init_metrics() {
  prometheus::Registry &registry = ZinferMetrics::instance().get_registry();
  metrics_.reserved_cache_size =
      &prometheus::BuildGauge()
           .Name("zinfer_kv_cache_reserved_size_bytes")
           .Help("measures the total reserved memory size for kv cache")
           .Register(registry);
  metrics_.cache_size_utilized =
      &prometheus::BuildGauge()
           .Name("zinfer_kv_cache_memory_utilized_bytes")
           .Help("measures kv cache memory utilized in bytes")
           .Register(registry);
  metrics_.cache_blocks_used =
      &prometheus::BuildGauge()
           .Name("zinfer_kv_cache_blocks_used")
           .Help("measures number of kv cache blocks used")
           .Register(registry);
  metrics_.total_blocks = &prometheus::BuildGauge()
                               .Name("zinfer_kv_cache_blocks_total")
                               .Help("measures total number of kv cache blocks")
                               .Register(registry);
  metrics_.cache_size_per_block = &prometheus::BuildGauge()
                                       .Name("zinfer_kv_cache_block_size_bytes")
                                       .Help("size per block in bytes")
                                       .Register(registry);
  metrics_.block_size = &prometheus::BuildGauge()
                             .Name("zinfer_kv_cache_block_size")
                             .Help("size per block")
                             .Register(registry);
}

} // namespace internal
} // namespace zinferlm
