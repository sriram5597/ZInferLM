#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <string_view>
#include <unordered_map>
#include <variant>

#include "zinferlm/export.h"
#include "zinferlm/models.h"
#include "zinferlm/types.h"

namespace zinferlm {
namespace events {

struct tokenizer_started_event_t {
  TimePoint timestamp = Clock::now();
  size_t str_len;
};

struct tokenizer_completed_event_t {
  TimePoint timestamp = Clock::now();
  size_t num_tokens;
};

struct token_generated_event_t {
  std::string seq_id;
  std::string_view token;
  size_t pos;
  TimePoint timestamp = Clock::now();
};

struct generation_completed_event_t {
  TimePoint timestamp = Clock::now();
  zinferlm::StreamStatus status;
  // Total number of tokens occupied by the sequence (prompt + generated).
  size_t num_tokens;
  // Exact usage split, for OpenAI-compatible responses.
  size_t prompt_tokens = 0;
  size_t completion_tokens = 0;
};

struct prefill_start_event_t {
  TimePoint timestamp = Clock::now();
  int tokens_count;
};

struct prefill_end_event_t {
  TimePoint timestamp = Clock::now();
  int tokens_count;
};

using inference_event_t =
    std::variant<tokenizer_started_event_t, tokenizer_completed_event_t,
                 token_generated_event_t, generation_completed_event_t,
                 prefill_start_event_t, prefill_end_event_t>;

enum InferenceEvent {
  TOKENIZER_STARTED,
  TOKENIZER_COMPLETED,
  TOKEN_GENERATED,
  GENERATION_COMPLETED,
  PREFILL_STARTED,
  PREFILL_COMPLETED,
};

using event_callback_t =
    std::function<void(zinferlm::events::inference_event_t)>;

struct listener_t {
  std::string id;
  bool capture_all_events;
  event_callback_t callback;
  std::set<zinferlm::events::InferenceEvent> events;
};

class ZINFERLM_API EventDispatcher {
private:
  std::unordered_map<std::string, listener_t> listeners_;
  std::mutex mutex_;
  int next_id_ = 0;
  EventDispatcher() = default;

public:
  EventDispatcher(const EventDispatcher &) = delete;
  EventDispatcher(EventDispatcher &&) = delete;

  static EventDispatcher &get_instance();
  int listen(std::string listener_id, event_callback_t listener,
             std::set<zinferlm::events::InferenceEvent> events, bool capture_all_events=false);
  void unlisten(std::string listener_id);
  void dispatch(std::string source_id, zinferlm::events::InferenceEvent event_name,
                zinferlm::events::inference_event_t event);
};

} // namespace events
} // namespace zinferlm
