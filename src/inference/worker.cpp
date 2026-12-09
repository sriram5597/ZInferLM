#include <cinttypes>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <prometheus/counter.h>
#include <prometheus/gauge.h>
#include <prometheus/histogram.h>
#include <string>
#include <vector>

#include "engine/engine.h"
#include "logging/log.h"
#include "metrics/metrics.hpp"
#include "scheduler.hpp"
#include "worker.hpp"
#include "worker/worker.hpp"
#include "zinferlm/models.h"
#include "zinferlm/tokenizer.h"

namespace zinferlm {
namespace internal {

InferenceWorker::InferenceWorker()
    : zinferlm::internal::Worker<inference_task_t, std::string>(4) {
  init_metrics();
}

void InferenceWorker::init_metrics() {
  ZinferMetrics &metrics = ZinferMetrics::instance();
  metrics_.tokenizer_duration =
      &prometheus::BuildHistogram()
           .Name("zinfer_worker_tokenizer_duration_seconds")
           .Help("Duration of tokenizing input tokens in seconds")
           .Register(metrics.get_registry())
           .Add({}, prometheus::Histogram::BucketBoundaries{
                        0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5,
                        1.0, 2.5, 5.0});
  metrics_.total_requests = &prometheus::BuildCounter()
                                 .Name("zinfer_worker_requests_total")
                                 .Help("Total number of incoming requests")
                                 .Register(metrics.get_registry());
}

std::vector<int32_t> InferenceWorker::tokenize(const std::string &task_id,
                                               std::string input) {
  thread_local Tokenizer& tokenizer =
      Tokenizer::instance(zinferlm::Model::instance());

  LOG_INF("tokenizer started: task_id=%s input_chars=%zu\n", task_id.c_str(),
          input.size());
  std::vector<int32_t> tokens;
  double tokenizer_duration;
  {
    ScopedObserver observer(&tokenizer_duration);
    tokens = tokenizer.tokenize(input);
  }
  metrics_.tokenizer_duration->Observe(tokenizer_duration / 1000.0);
  LOG_INF("tokenizer completed: task_id=%s tokens=%zu duration(ms)=%.2f\n",
          task_id.c_str(), tokens.size(), tokenizer_duration);
  if (tokens.empty()) {
    LOG_WRN("tokenizer produced 0 tokens for task_id=%s\n", task_id.c_str());
  }
  if (log_get_verbosity_thold() >= LOG_LEVEL_DEBUG) {
    std::string tokens_str;
    for (auto t : tokens) {
      tokens_str += std::to_string(t) + ", ";
    }
    LOG_DBG("prompt tokens: task_id=%s [ %s]\n", task_id.c_str(),
            tokens_str.c_str());
  }
  return tokens;
}

void InferenceWorker::execute_task_() {
  std::pair<inference_task_t, std::promise<std::string>> task;
  int queue_size = 0;
  {
    std::lock_guard<std::mutex> lock(task_lock_);
    if (tasks_.empty()) {
      return;
    }
    task = std::move(tasks_.front());
    tasks_.pop();
    queue_size = tasks_.size();
  }
  LOG_INF("request received: task_id=%s input_chars=%zu max_tokens=%" PRIu64
          "\n",
          task.first.task_id.c_str(), task.first.input.size(),
          task.first.max_tokens);

  std::vector<int32_t> tokens;
  try {
    tokens = tokenize(task.first.task_id, task.first.input);
  } catch (...) {
    // Keep the failure inside the task's future: an exception escaping a
    // std::jthread would terminate the process.
    LOG_ERR("tokenization failed: task_id=%s\n", task.first.task_id.c_str());
    task.second.set_exception(std::current_exception());
    return;
  }

  seq_info_t seq_info = {.seq_id = task.first.task_id,
                         .past_tokens = 0,
                         .seq_len = 0,
                         .max_tokens = task.first.max_tokens,
                         .sample_config = task.first.sample_config,
                         .promise = std::move(task.second),
                         .inp_tokens = tokens,
                         .creation_time = task.first.creation_time,
                         .stop = std::move(task.first.stop),
                         .seed = task.first.seed};

  if (seq_info.seed.has_value()) {
    seq_info.rng.seed(static_cast<uint32_t>(*seq_info.seed));
  }

  // The promise now belongs to seq_info: if submission throws, seq_info's
  // destructor reports a broken promise to the caller instead of crashing.
  try {
    std::shared_ptr<InferenceScheduler> scheduler =
        Engine::instance().scheduler();
    scheduler->submit(std::move(seq_info));
  } catch (const std::exception &e) {
    LOG_ERR("task submission failed: task_id=%s error=%s\n",
            task.first.task_id.c_str(), e.what());
    return;
  }
  LOG_INF("task %s submitted to scheduler\n", task.first.task_id.c_str());
}

void InferenceWorker::increment_requests_count() {
  metrics_.total_requests->Add({}).Increment();
}
} // namespace internal
} // namespace zinferlm
