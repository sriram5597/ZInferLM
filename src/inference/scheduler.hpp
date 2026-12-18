#include "inference/inference.h"
#include "kv_cache/cache.h"
#include "models/model_impl.h"
#include "sampling/samplers.h"
#include "zinferlm/tokenizer.h"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <mutex>
#include <optional>
#include <prometheus/counter.h>
#include <prometheus/family.h>
#include <prometheus/gauge.h>
#include <prometheus/histogram.h>
#include <queue>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace zinferlm {
namespace internal {

enum SeqStatus {
  PENDING,
  PREFILL,
  DECODE,
  COMPLETED,
  PREEMPTED,
};

constexpr int MAX_PENDING_SEQUENCES = 64;

struct seq_info_t {
  std::string seq_id;
  size_t past_tokens;
  size_t seq_len;
  SeqStatus status;
  size_t max_tokens;
  sampler_params_t sample_config;
  std::promise<std::string> promise;
  std::vector<int32_t> inp_tokens;
  std::vector<int32_t> out_tokens;
  std::string out_str;
  std::chrono::steady_clock::time_point creation_time;
  std::chrono::steady_clock::time_point scheduled_time;
  std::chrono::steady_clock::time_point last_token_time;
  std::vector<std::string> stop;
  std::optional<uint64_t> seed;
  std::mt19937 rng{std::random_device{}()};
  size_t generated_tokens = 0;
};

const prometheus::Histogram::BucketBoundaries kTtftBucketsSec{
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0};

const prometheus::Histogram::BucketBoundaries kItlBucketsSec{
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0};

const prometheus::Histogram::BucketBoundaries kPrefillLatencyBucketsSec{
    0.005, 0.01, 0.025, 0.05, 0.1, 0.2,  0.3,
    0.5,   0.75, 1.0,   2.0,  5.0, 10.0, 30.0};

struct scheduler_metrics_t {
  prometheus::Family<prometheus::Counter> *total_input_tokens;
  prometheus::Family<prometheus::Counter> *total_tokens_generated;
  prometheus::Histogram *ttft;
  prometheus::Histogram *itl;
  prometheus::Family<prometheus::Gauge> *scheduled_sequences;
  prometheus::Histogram *prefill_latency;
  prometheus::Family<prometheus::Gauge> *prefill_chunk_size;
  prometheus::Family<prometheus::Counter> *total_preempted_sequence;
  prometheus::Family<prometheus::Counter> *total_admitted_sequences;
  prometheus::Family<prometheus::Counter> *total_completed_sequences;
};

class InferenceScheduler {
private:
  friend class Engine;

  std::jthread sched_thread_;
  std::condition_variable_any cv_;

  std::mutex seq_lock_;
  std::deque<seq_info_t> pending_deque_;
  std::vector<std::optional<seq_info_t>> seq_list_;
  std::queue<int> free_slot_ids_;
  std::vector<int> active_slots_;
  std::queue<int> free_pending_slots_;
  int active_seq_count_;
  int prefill_count_;
  int max_batches_ = 16;
  uint64_t prefill_chunk_size_;
  float mem_util_;
  std::string logits_out_path_;
  std::atomic<bool> accepting_{true};
  size_t last_added_seq_ = -1;

  std::unique_ptr<KVCache> cache_;
  std::unique_ptr<Inference> runtime_;
  Tokenizer &tokenizer_;
  scheduler_metrics_t metrics_{};

  explicit InferenceScheduler();

  void add_new_sequence_();
  bool update_seq_(int slot_id, const std::pair<uint64_t, float> &sample,
                   std::chrono::steady_clock::time_point &computed_time);
  void step_();
  void build_causal_mask_(graph_input_t &input, size_t total_filled,
                          size_t pad_len, size_t batch_pad);
  void build_input_(int slot_id, graph_input_t &inp);
  void complete_sequence_(int slot_id);
  void init_cache_info_(int slot_id, graph_input_t &input);
  StreamStatus get_seq_status_(const std::string &token,
                               seq_info_t &current_seq, std::string &emitted);
  void init_metrics();
  void pad_input_(graph_input_t &input, size_t pad_len, size_t batch_pad);
  bool schedule_or_preempt_();
  void prepare_sequence_();
  void remove_from_slot_(int slot_id);
  void update_seq_len_();

public:
  ~InferenceScheduler();

  void run(std::stop_token tok);
  void submit(seq_info_t &&info);
  void reserve_memory();

  // Stops the scheduler thread and joins it. New submissions are rejected.
  void stop();

  // Fails every active and queued sequence, then releases all state derived
  // from the model (compute graph, KV cache buffer). Must only run after
  // stop(), never concurrently with the scheduler thread.
  void release_state();

  // True when the calling thread is the scheduler thread.
  bool on_scheduler_thread() const;
};
} // namespace internal
} // namespace zinferlm
