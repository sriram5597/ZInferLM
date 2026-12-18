#include "scheduler.hpp"
#include "ggml-backend.h"
#include "ggml.h"
#include "inference/graph.hpp"
#include "inference/inference.h"
#include "kv_cache/cache.h"
#include "logging/log.h"
#include "metrics/metrics.hpp"
#include "sampling/samplers.h"
#include "worker/worker.hpp"
#include "zinferlm/config.hpp"
#include "zinferlm/events.h"
#include "zinferlm/models.h"
#include "zinferlm/tokenizer.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <mutex>
#include <optional>
#include <prometheus/counter.h>
#include <prometheus/histogram.h>
#include <ratio>
#include <span>
#include <stop_token>
#include <sys/stat.h>
#include <thread>
#include <utility>

#include <iostream>

namespace zinferlm {
namespace internal {

static void dump_logits_binary(const std::string &path,
                               std::span<const float> logits) {
  if (path.empty()) {
    return;
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    LOG_ERR("Failed to open logits output file: %s\n", path.c_str());
    return;
  }
  out.write(reinterpret_cast<const char *>(logits.data()),
            static_cast<std::streamsize>(logits.size() * sizeof(float)));
  out.flush();
  if (!out) {
    LOG_ERR("Failed while writing logits to %s\n", path.c_str());
    return;
  }
  out.close();
}

static const char *seq_status_str(SeqStatus status) {
  switch (status) {
  case SeqStatus::PENDING:
    return "PENDING";
  case SeqStatus::PREFILL:
    return "PREFILL";
  case SeqStatus::DECODE:
    return "DECODE";
  case SeqStatus::COMPLETED:
    return "COMPLETED";
  }
  return "UNKNOWN";
}

InferenceScheduler::InferenceScheduler()
    : tokenizer_(zinferlm::Tokenizer::instance(zinferlm::Model::instance())) {
  zinferlm::model_config_t cfg = zinferlm::Model::instance().config();
  ModelImpl &model_impl = zinferlm::Model::instance().impl();
  zinferlm::config_t config = zinferlm::ConfigManager::get_config();
  prefill_chunk_size_ = config.prefill_chunk_size;
  max_batches_ = (int)config.max_batched_tokens_per_step;
  mem_util_ = config.mem_util;
  logits_out_path_ = config.logits_out_path;
  cache_ =
      std::make_unique<KVCache>(model_impl.get_backend(), cfg.n_blocks, cfg.nkv,
                                cfg.embedding_dim / cfg.nheads, GGML_TYPE_F16);
  model_impl.set_cache(cache_.get());
  runtime_ = std::make_unique<Inference>(
      config.max_ctx * config.max_batched_tokens_per_step,
      config.max_tokens * config.max_batched_tokens_per_step,
      config.max_batched_tokens_per_step, false, config.debug_graph);
  active_seq_count_ = 0;
  prefill_count_ = 0;
  seq_list_.resize(max_batches_);
  init_metrics();
  sched_thread_ = std::jthread([this](std::stop_token tok) { this->run(tok); });
  metrics_.prefill_chunk_size->Add({}).Set(config.prefill_chunk_size);

  for (int s = 0; s < max_batches_; s++) {
    free_slot_ids_.push(s);
  }
}

InferenceScheduler::~InferenceScheduler() {
  stop();
  release_state();
}

void InferenceScheduler::reserve_memory() {
  float max_util = mem_util_;
  size_t free_mem, mem_total;
  auto config = ConfigManager::get_config();
  auto backend = zinferlm::Model::instance().impl().get_backend();
  ggml_backend_dev_memory(ggml_backend_get_device(backend), &free_mem,
                          &mem_total);
  LOG_INF("reserving memory for compute and cache, free_memory=%zu, "
          "total_memory=%zu, "
          "max_utilization=%.2f\n",
          free_mem, mem_total, max_util);
  size_t compute_mem = runtime_->compute_size();
  size_t cache_mem = std::floor(max_util * free_mem);
  LOG_INF("Reserved memory for compute, compute_mem=%zu, cache_mem=%zu\n",
          compute_mem, cache_mem);
  cache_->reserve_memory(cache_mem, config.max_ctx);
}

void InferenceScheduler::run(std::stop_token tok) {
  while (true) {
    {
      std::unique_lock<std::mutex> lock(seq_lock_);
      cv_.wait(lock, tok, [this] {
        return !pending_deque_.empty() || active_seq_count_ > 0;
      });
    }
    if (tok.stop_requested()) {
      {
        std::lock_guard<std::mutex> lock(seq_lock_);
        LOG_INF("scheduler stopping: active=%d pending=%zu\n",
                active_seq_count_, pending_deque_.size());
      }
      // Teardown happens in release_state(), called by the owner after the
      // join, so nothing is freed while this thread is still inside a step.
      break;
    }
    step_();
  }
}

void InferenceScheduler::stop() {
  accepting_.store(false, std::memory_order_release);
  sched_thread_.request_stop();
  cv_.notify_all();
  if (sched_thread_.joinable() &&
      sched_thread_.get_id() != std::this_thread::get_id()) {
    sched_thread_.join();
  }
}

bool InferenceScheduler::on_scheduler_thread() const {
  return sched_thread_.get_id() == std::this_thread::get_id();
}

void InferenceScheduler::release_state() {
  std::vector<std::pair<std::string, std::promise<std::string>>> cancelled;
  {
    std::lock_guard<std::mutex> lock(seq_lock_);
    auto take = [&cancelled](seq_info_t &info) {
      cancelled.emplace_back(info.seq_id, std::move(info.promise));
    };
    while (!pending_deque_.empty()) {
      take(pending_deque_.front());
      pending_deque_.pop_front();
    }
    for (auto &slot : seq_list_) {
      if (slot.has_value()) {
        take(*slot);
        slot = std::nullopt;
      }
    }
    active_slots_.clear();
    active_seq_count_ = 0;
    prefill_count_ = 0;
  }

  metrics_.scheduled_sequences->Add({{"status", "pending"}}).Set(0);
  metrics_.scheduled_sequences->Add({{"status", "prefill"}}).Set(0);
  metrics_.scheduled_sequences->Add({{"status", "decode"}}).Set(0);

  for (auto &[seq_id, promise] : cancelled) {
    LOG_WRN("sequence cancelled: seq_id=%s reason=engine shutdown\n",
            seq_id.c_str());
    events::EventDispatcher::get_instance().dispatch(
        seq_id, events::InferenceEvent::GENERATION_COMPLETED,
        events::generation_completed_event_t{.status = StreamStatus::CANCELLED,
                                             .num_tokens = 0});
    promise.set_exception(
        std::make_exception_ptr(worker_stopped("engine shutting down")));
  }
  runtime_.reset();
  cache_.reset();
}

void InferenceScheduler::add_new_sequence_() {
  std::lock_guard<std::mutex> lock(seq_lock_);
  int slot_id = -1;
  int admitted = 0;
  while (active_seq_count_ < max_batches_ && !pending_deque_.empty()) {
    if (free_slot_ids_.empty()) {
      break;
    }
    slot_id = free_slot_ids_.front();
    free_slot_ids_.pop();
    if (slot_id < 0) {
      LOG_DBG("batch full: active=%d/%d pending=%zu\n", active_seq_count_,
              max_batches_, pending_deque_.size());
      return;
    }
    size_t chunk_size =
        std::min(pending_deque_.front().inp_tokens.size(), prefill_chunk_size_);
    size_t tokens_count = pending_deque_.front().inp_tokens.size();
    size_t required_size =
        tokens_count +
        std::min(2ul * cache_->block_size(), pending_deque_.front().max_tokens);
    if (!cache_->can_accomodate(required_size)) {
      LOG_WRN("Insufficient KV Cache memory tokens_count=%zu\n", chunk_size);
      break;
    }
    seq_list_[slot_id] = std::move(pending_deque_.front());
    cache_->assign_blocks(slot_id, required_size);
    SeqStatus status = seq_list_[slot_id]->status;
    seq_list_[slot_id]->status = SeqStatus::PREFILL;
    seq_list_[slot_id]->scheduled_time = std::chrono::steady_clock::now();
    seq_list_[slot_id]->seq_len = chunk_size;
    pending_deque_.pop_front();
    ++active_seq_count_;
    ++prefill_count_;
    ++admitted;
    if (status == SeqStatus::PREEMPTED) {
      metrics_.scheduled_sequences->Add({{"status", "preempted"}}).Decrement();
    }
    metrics_.scheduled_sequences->Add({{"status", "prefill"}})
        .Set(prefill_count_);
    metrics_.total_admitted_sequences->Add({}).Increment();
    double waiting_time = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() -
                              seq_list_[slot_id]->creation_time)
                              .count();

    LOG_INF("sequence scheduled: seq_id=%s slot=%d (PREFILL), "
            "waiting_time(ms)=%.2f\n",
            seq_list_[slot_id]->seq_id.c_str(), slot_id, waiting_time);
  }
  if (!pending_deque_.empty()) {
    LOG_DBG("admission done: admitted=%d active=%d/%d pending=%zu\n", admitted,
            active_seq_count_, max_batches_, pending_deque_.size());
  }
  metrics_.scheduled_sequences->Add({{"status", "pending"}})
      .Set(pending_deque_.size());
}

void InferenceScheduler::build_causal_mask_(graph_input_t &input,
                                            size_t total_filled, size_t ctx_pad,
                                            size_t batch_pad) {
  size_t start_row = 0;
  size_t start_col = 0;
  std::fill(input.causal_mask.begin(), input.causal_mask.end(),
            ggml_fp32_to_fp16(-INFINITY));
  for (auto slot_id : active_slots_) {
    const seq_info_t &info = seq_list_[slot_id].value();
    const size_t filled = info.past_tokens + info.seq_len;
    for (size_t row = 0; row < info.seq_len; row++) {
      const size_t pos = info.past_tokens + row;
      for (size_t col = 0; col < filled; col++) {
        if (col > pos) {
          break;
        }
        const size_t ind =
            (start_row + row) * (total_filled + ctx_pad) + start_col + col;
        input.causal_mask[ind] = 0;
      }
    }
    start_row += info.seq_len;
    start_col += filled;
  }

  for (int row = 0; row < batch_pad; row++) {
    input.causal_mask[(start_row + row) * (total_filled + ctx_pad)] = 0;
  }
}

void InferenceScheduler::build_input_(int slot_id, graph_input_t &input) {
  seq_info_t &info = seq_list_[slot_id].value();
  const size_t len = info.inp_tokens.size();
  if (info.past_tokens < len) {
    input.tokens.insert(
        input.tokens.end(), info.inp_tokens.begin() + info.past_tokens,
        info.inp_tokens.begin() + info.past_tokens + info.seq_len);
    LOG_DBG("prefill chunk: seq_id=%s chunk=%zu remaining=%zu\n",
            info.seq_id.c_str(), info.seq_len, len - info.seq_len);
    for (size_t i = 0; i < info.seq_len; i++) {
      input.positions.push_back(info.past_tokens + i);
    }
  } else {
    input.tokens.push_back(info.out_tokens.back());
    input.positions.push_back(info.past_tokens);
    info.seq_len = 1;
  }
  if (input.offsets.empty()) {
    input.offsets.emplace_back(info.seq_len - 1);
  } else {
    input.offsets.emplace_back(input.offsets.back() + info.seq_len);
  }
}

void InferenceScheduler::complete_sequence_(int slot_id) {
  GGML_ASSERT(slot_id >= 0 && slot_id < max_batches_);
  GGML_ASSERT(seq_list_[slot_id].has_value());
  seq_info_t &info = seq_list_[slot_id].value();
  info.promise.set_value(info.out_str);
  metrics_.scheduled_sequences->Add({{"status", "decode"}})
      .Set(active_seq_count_ - prefill_count_);
  LOG_INF("sequence finished: seq_id=%s slot=%d output_chars=%zu\n",
          info.seq_id.c_str(), slot_id, info.out_str.size());
  metrics_.total_completed_sequences->Add({}).Increment();

  remove_from_slot_(slot_id);
}

void InferenceScheduler::init_cache_info_(int slot_id, graph_input_t &input) {
  auto &info = seq_list_[slot_id].value();
  const size_t filled = info.past_tokens + info.seq_len;
  auto lookup_rows = cache_->get_lookup_rows(slot_id, filled);
  auto write_rows =
      cache_->get_write_rows(slot_id, info.past_tokens, info.seq_len);
  input.cache_lookup_rows.insert(input.cache_lookup_rows.end(),
                                 lookup_rows.begin(), lookup_rows.end());
  input.cache_write_rows.insert(input.cache_write_rows.end(),
                                write_rows.begin(), write_rows.end());
}

StreamStatus InferenceScheduler::get_seq_status_(const std::string &token,
                                                 seq_info_t &current_seq,
                                                 std::string &emitted) {
  auto config = ConfigManager::get_config();
  const bool hit_eos = tokenizer_.is_stop_token(token);
  emitted = token;

  if (hit_eos) {
    // End-of-sequence markers are never part of the visible content.
    emitted.clear();
    return StreamStatus::EOS;
  }

  if (!current_seq.stop.empty()) {
    const std::string combined = current_seq.out_str + token;
    size_t stop_pos = std::string::npos;
    for (const auto &sequence : current_seq.stop) {
      const size_t pos = combined.find(sequence);
      if (pos != std::string::npos &&
          (stop_pos == std::string::npos || pos < stop_pos)) {
        stop_pos = pos;
      }
    }
    if (stop_pos != std::string::npos) {
      // Keep only the text that precedes the stop sequence; the handler holds
      // back enough bytes that none of it was streamed already.
      const size_t prefix = current_seq.out_str.size();
      if (stop_pos > prefix) {
        emitted = combined.substr(prefix, stop_pos - prefix);
      } else {
        emitted.clear();
      }
      current_seq.out_str = combined.substr(0, stop_pos);
      return StreamStatus::EOS;
    }
  }

  const bool hit_max_tokens =
      current_seq.out_tokens.size() + 1 >= current_seq.max_tokens ||
      current_seq.out_tokens.size() + 1 >= config.max_tokens;
  if (hit_max_tokens) {
    return StreamStatus::MAX_TOKENS_REACHED;
  }
  if (current_seq.past_tokens >= config.max_ctx) {
    return StreamStatus::MAX_CTX_REACHED;
  }
  return StreamStatus::CONTINUE;
}

bool InferenceScheduler::update_seq_(
    int slot_id, const std::pair<uint64_t, float> &sample,
    std::chrono::steady_clock::time_point &computed_time) {
  events::EventDispatcher &dispatcher = events::EventDispatcher::get_instance();
  auto &current_seq = seq_list_[slot_id];
  current_seq->past_tokens += current_seq->seq_len;
  std::string token = tokenizer_.decode(sample.first);
  LOG_DBG("token decoded: seq_id=%s pos=%zu token_id=%" PRIu64 " prob=%.4f\n",
          current_seq->seq_id.c_str(), current_seq->past_tokens - 1,
          sample.first, sample.second);

  const auto &config = zinferlm::ConfigManager::get_config();
  const bool prefill_done =
      current_seq->past_tokens >= current_seq->inp_tokens.size();

  if (!prefill_done) {
    return false;
  }

  ++current_seq->generated_tokens;

  if (current_seq->status != SeqStatus::DECODE) {
    current_seq->status = SeqStatus::DECODE;
    --prefill_count_;
    current_seq->last_token_time = computed_time;
    metrics_.scheduled_sequences->Add({{"status", "decode"}})
        .Set(active_seq_count_ - prefill_count_);
    metrics_.scheduled_sequences->Add({{"status", "prefill"}})
        .Set(prefill_count_);

    metrics_.ttft->Observe(
        std::chrono::duration<double>(current_seq->last_token_time -
                                      current_seq->creation_time)
            .count());
    metrics_.prefill_latency->Observe(
        std::chrono::duration<double>(current_seq->last_token_time -
                                      current_seq->scheduled_time)
            .count());
    LOG_INF("prefill completed: seq_id=%s prompt_tokens=%zu, entering "
            "DECODE\n",
            current_seq->seq_id.c_str(), current_seq->inp_tokens.size());
  } else {
    metrics_.itl->Observe(std::chrono::duration<double>(
                              computed_time - current_seq->last_token_time)
                              .count());
    current_seq->last_token_time = computed_time;
  }
  std::string emitted;
  StreamStatus status = get_seq_status_(token, *current_seq, emitted);

  metrics_.total_tokens_generated->Add({}).Increment();

  if (!emitted.empty()) {
    dispatcher.dispatch(
        current_seq->seq_id, events::InferenceEvent::TOKEN_GENERATED,
        events::token_generated_event_t{.seq_id = current_seq->seq_id,
                                        .token = emitted,
                                        .pos = current_seq->past_tokens - 1});
  }

  if (status != StreamStatus::EOS) {
    current_seq->out_tokens.push_back(sample.first);
    current_seq->out_str += token;
  }

  if (status != StreamStatus::CONTINUE) {
    LOG_INF("generation completed: seq_id=%s tokens=%zu reason=%s\n",
            current_seq->seq_id.c_str(), current_seq->past_tokens,
            status == StreamStatus::EOS ? "EOS" : "MAX_TOKENS");
    dispatcher.dispatch(
        current_seq->seq_id, events::InferenceEvent::GENERATION_COMPLETED,
        events::generation_completed_event_t{
            .status = status,
            .num_tokens = current_seq->past_tokens,
            .prompt_tokens = current_seq->inp_tokens.size(),
            .completion_tokens = current_seq->generated_tokens});
    return true;
  }

  return false;
}

void InferenceScheduler::pad_input_(graph_input_t &input, size_t ctx_pad,
                                    size_t batch_pad) {
  size_t pad_base = cache_->pad_block() * cache_->block_size();
  for (size_t i = 0; i < ctx_pad; i++) {
    input.cache_lookup_rows.push_back(
        (int32_t)(pad_base + (int64_t)(i % cache_->block_size())));
  }
  int seq_len = input.offsets.size();
  for (size_t i = 0; i < batch_pad; i++) {
    input.tokens.push_back(0);
    input.positions.push_back(0);
    input.cache_write_rows.push_back((int64_t)pad_base +
                                     (int64_t)(i % cache_->block_size()));

    input.offsets.push_back(seq_len + i);
  }
}

void InferenceScheduler::remove_from_slot_(int slot_id) {
  cache_->free_blocks(slot_id);
  free_slot_ids_.push(slot_id);
  seq_list_[slot_id] = std::nullopt;
  --active_seq_count_;
  LOG_INF("seq removed slot_id=%d active=%d/%d\n", slot_id, active_seq_count_,
          max_batches_);
}

bool InferenceScheduler::schedule_or_preempt_() {
  std::vector<int> active_sequences;
  int prev_seq_count = active_seq_count_;
  for (int i = 0; i < max_batches_; i++) {
    if (seq_list_[i].has_value()) {
      active_sequences.push_back(i);
    }
  }
  std::sort(active_sequences.begin(), active_sequences.end(),
            [this](const int &slot_a, const int &slot_b) {
              return this->seq_list_[slot_a]->scheduled_time <
                     this->seq_list_[slot_b]->scheduled_time;
            });
  int slots_to_review = active_sequences.size();
  int idx = 0;
  while (idx < slots_to_review) {
    int slot_id = active_sequences[idx];
    int tokens_count =
        seq_list_[slot_id]->past_tokens + seq_list_[slot_id]->seq_len;
    if (cache_->can_accomodate(slot_id, tokens_count)) {
      cache_->assign_blocks(slot_id, tokens_count);
      idx++;
    } else {
      slots_to_review--;
      size_t last_slot = active_sequences.back();
      auto &last_seq = seq_list_[last_slot];
      active_sequences.pop_back();
      LOG_INF("Preempting sequence seq_id=%s filled=%zu seq_len=%zu\n",
              last_seq->seq_id.c_str(), last_seq->past_tokens,
              last_seq->seq_len);
      last_seq->status = SeqStatus::PREEMPTED;
      last_seq->inp_tokens.insert(last_seq->inp_tokens.end(),
                                  last_seq->out_tokens.begin(),
                                  last_seq->out_tokens.end());
      last_seq->seq_len = 0;
      last_seq->past_tokens = 0;
      {
        std::lock_guard<std::mutex> lock(seq_lock_);
        pending_deque_.push_front(std::move(last_seq.value()));
      }
      remove_from_slot_(last_slot);
      metrics_.scheduled_sequences->Add({{"status", "preempted"}}).Increment();
      metrics_.total_preempted_sequence->Add({}).Increment();
    }
  }
  return active_seq_count_ < prev_seq_count;
}

void InferenceScheduler::prepare_sequence_() {
  if (active_seq_count_ > 0 && schedule_or_preempt_()) {
    return;
  }
  add_new_sequence_();
}

void InferenceScheduler::update_seq_len_() {
  for (auto &seq_info : seq_list_) {
    if (!seq_info.has_value()) {
      continue;
    }
    const size_t len = seq_info->inp_tokens.size();
    if (seq_info->past_tokens < len) {
      const size_t remaining = len - seq_info->past_tokens;
      const size_t chunk_size = std::min(prefill_chunk_size_, remaining);
      seq_info->seq_len = chunk_size;
    } else {
      seq_info->seq_len = 1;
    }
  }
}

void InferenceScheduler::step_() {
  update_seq_len_();
  prepare_sequence_();
  auto &dispatcher = events::EventDispatcher::get_instance();
  if (active_seq_count_ == 0) {
    return;
  }
  active_slots_.clear();
  for (int i = 0; i < max_batches_; i++) {
    if (seq_list_[i].has_value()) {
      active_slots_.push_back(i);
    }
  }
  LOG_DBG("Running sequences active_seq=%d/%d\n", active_seq_count_,
          max_batches_);
  graph_input_t input;
  size_t total_tokens = 0;
  size_t total_filled = 0;
  int prefill_count = 0;
  for (auto slot : active_slots_) {
    build_input_(slot, input);
    init_cache_info_(slot, input);
    total_tokens += seq_list_[slot]->seq_len;
    total_filled += seq_list_[slot]->past_tokens + seq_list_[slot]->seq_len;
  }
  size_t ctx_pad = 0;
  size_t batch_pad = 0;
  size_t aligned_ctx = total_filled;
  size_t aligned_batch = total_tokens;
  SeqType seq_type = SeqType::MIXED;
  if (aligned_ctx < CTX_BUCKET_RANGE.second &&
      total_tokens == active_seq_count_) {
    aligned_batch = std::bit_ceil(total_tokens);
    batch_pad = aligned_batch - total_tokens;
    aligned_ctx = std::max(std::bit_ceil(total_filled + batch_pad),
                           CTX_BUCKET_RANGE.first);
    ctx_pad = aligned_ctx - total_filled;
    LOG_DBG("Padding input ctx_pad=%zu, ctx_len=%zu, aligned_ctx=%zu, "
            "aligned_batch=%zu\n",
            ctx_pad, total_filled, aligned_ctx, aligned_batch);
    pad_input_(input, ctx_pad, batch_pad);
    seq_type = SeqType::DECODE_ONLY;
  }
  input.causal_mask.resize(aligned_batch * aligned_ctx);
  build_causal_mask_(input, total_filled, ctx_pad, batch_pad);
  LOG_DBG("step: batch=%zu tokens=%zu filled=%zu ctx_pad=%zu batch_pad=%zu\n",
          active_slots_.size(), total_tokens, total_filled, ctx_pad, batch_pad);
  for (auto slot : active_slots_) {
    const seq_info_t &info = seq_list_[slot].value();
    LOG_DBG("step slot: slot=%d seq=%s status=%s seq_len=%zu past=%zu\n", slot,
            info.seq_id.c_str(), seq_status_str(info.status), info.seq_len,
            info.past_tokens);
  }
  const auto t_start = std::chrono::steady_clock::now();
  std::pair<std::vector<float>, int64_t> res =
      runtime_->predict(input, aligned_batch, aligned_ctx, seq_type);
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - t_start;
  LOG_DBG("step compute: tokens=%zu elapsed_ms=%.2f\n", total_tokens,
          elapsed.count());
  std::vector<int> finished_slots;
  std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
  for (size_t i = 0; i < active_slots_.size(); i++) {
    int slot_id = active_slots_[i];
    auto &current_seq = seq_list_[slot_id];
    auto sample_config = seq_list_[slot_id]->sample_config;
    Sampler sampler(sample_config, &seq_list_[slot_id]->rng);
    std::span<const float> logits(res.first.data() + i * res.second,
                                  res.second);
    if (zinferlm::ConfigManager::get_config().debug_graph) {
      LOG_DBG("Dumping logits\n");
      dump_logits_binary(logits_out_path_, logits);
    }
    double sampling_duration;
    std::pair<uint64_t, float> sample;
    {
      ScopedObserver observer(&sampling_duration);
      sample = sampler.sample(logits);
    }
    LOG_DBG("logits dumped sampled_token=%zu\n", sample.first);
    LOG_DBG("Sampling completed: seq_id=%s, duration(ms)=%f\n",
            current_seq->seq_id.c_str(), sampling_duration);
    bool is_completed = update_seq_(slot_id, sample, now);
    if (is_completed) {
      finished_slots.push_back(slot_id);
    }
  }
  for (int slot_id : finished_slots) {
    complete_sequence_(slot_id);
  }
}

void InferenceScheduler::submit(seq_info_t &&seq) {
  std::optional<std::promise<std::string>> rejected;
  {
    std::lock_guard<std::mutex> lock(seq_lock_);
    if (!accepting_.load(std::memory_order_acquire)) {
      rejected = std::move(seq.promise);
    } else {
      LOG_INF("sequence queued: seq_id=%s prompt_tokens=%zu\n",
              seq.seq_id.c_str(), seq.inp_tokens.size());
      metrics_.total_input_tokens->Add({}).Increment(seq.inp_tokens.size());
      pending_deque_.push_back(std::move(seq));
      metrics_.scheduled_sequences->Add({{"status", "pending"}})
          .Set(pending_deque_.size());
    }
  }
  if (rejected.has_value()) {
    LOG_WRN("sequence rejected, engine is stopping\n");
    rejected->set_exception(
        std::make_exception_ptr(worker_stopped("engine is shutting down")));
    return;
  }

  cv_.notify_one();
}

void InferenceScheduler::init_metrics() {
  ZinferMetrics &metrics = ZinferMetrics::instance();
  prometheus::Registry &registry = metrics.get_registry();

  metrics_.total_input_tokens =
      &prometheus::BuildCounter()
           .Name("zinfer_scheduler_input_tokens_total")
           .Help("Total prompt tokens accepted from the worker")
           .Register(registry);
  metrics_.total_tokens_generated =
      &prometheus::BuildCounter()
           .Name("zinfer_scheduler_generated_tokens_total")
           .Help("Total tokens generated across all sequences")
           .Register(registry);

  metrics_.scheduled_sequences =
      &prometheus::BuildGauge()
           .Name("zinfer_scheduler_scheduled_sequences")
           .Help("Sequences currently in prefill or decode")
           .Register(registry);

  metrics_.ttft =
      &prometheus::BuildHistogram()
           .Name("zinfer_scheduler_ttft_seconds")
           .Help("Time from submission to first generated token, in "
                 "seconds")
           .Register(registry)
           .Add({}, kTtftBucketsSec);

  metrics_.itl = &prometheus::BuildHistogram()
                      .Name("zinfer_scheduler_itl_seconds")
                      .Help("Inter-token latency between consecutive decoded "
                            "tokens, in seconds")
                      .Register(registry)
                      .Add({}, kItlBucketsSec);
  metrics_.prefill_latency =
      &prometheus::BuildHistogram()
           .Name("zinfer_scheduler_prefill_latency_seconds")
           .Help("Duration for completing prefill in seconds")
           .Register(registry)
           .Add({}, kPrefillLatencyBucketsSec);
  metrics_.prefill_chunk_size =
      &prometheus::BuildGauge()
           .Name("zinfer_scheduler_prefill_chunk_size")
           .Help("Prefill chunk size")
           .Register(metrics.get_registry());
  metrics_.total_preempted_sequence =
      &prometheus::BuildCounter()
           .Name("zinfer_scheduler_preempted_sequences_total")
           .Help("Total number of preempted sequences")
           .Register(registry);
  metrics_.total_admitted_sequences =
      &prometheus::BuildCounter()
           .Name("zinfer_scheduler_admitted_sequences_total")
           .Help("Total number of sequences admitted")
           .Register(registry);
  metrics_.total_completed_sequences =
      &prometheus::BuildCounter()
           .Name("zinfer_scheduler_completed_sequences_total")
           .Help("Total number of sequences completed")
           .Register(registry);
}
} // namespace internal
} // namespace zinferlm
