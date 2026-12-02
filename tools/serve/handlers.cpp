#include <algorithm>
#include <boost/beast.hpp>
#include <boost/beast/http/status.hpp>
#include <boost/json.hpp>
#include <boost/json/object.hpp>
#include <boost/json/value.hpp>
#include <cmath>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "handlers.hpp"
#include "openai_protocol.hpp"
#include "server.hpp"
#include "zinferlm/chat.h"
#include "zinferlm/config.hpp"
#include "zinferlm/events.h"
#include "zinferlm/metrics.hpp"
#include "zinferlm/models.h"

namespace json = boost::json;
namespace http = boost::beast::http;

namespace {

using zinferlm::events::EventDispatcher;
using zinferlm::events::InferenceEvent;

struct parsed_chat_request {
  std::vector<zinferlm::ChatMessage> messages;
  std::string model;
  bool stream = false;
  bool include_usage = false;
  uint32_t max_tokens = 0;
  float temperature = 1.0f;
  float top_p = 1.0f;
  uint32_t top_k = 0;
  std::vector<std::string> stop;
  std::optional<uint64_t> seed;
};

struct parsed_completion_request {
  std::string prompt;
  std::string model;
  bool stream = false;
  bool include_usage = false;
  bool echo = false;
  uint32_t max_tokens = 16;
  float temperature = 1.0f;
  float top_p = 1.0f;
  uint32_t top_k = 0;
  std::vector<std::string> stop;
  std::optional<uint64_t> seed;
};

struct completion_state {
  size_t prompt_tokens = 0;
  size_t completion_tokens = 0;
  zinferlm::StreamStatus status = zinferlm::StreamStatus::CANCELLED;
};

const json::value *field(const json::object &obj, std::string_view key) {
  auto it = obj.find(key);
  return it == obj.end() ? nullptr : &it->value();
}

bool as_bool(const json::value &v, bool &out) {
  if (!v.is_bool()) {
    return false;
  }
  out = v.get_bool();
  return true;
}

bool as_double(const json::value &v, double &out) {
  if (v.is_double()) {
    out = v.get_double();
    return true;
  }
  if (v.is_int64()) {
    out = static_cast<double>(v.get_int64());
    return true;
  }
  if (v.is_uint64()) {
    out = static_cast<double>(v.get_uint64());
    return true;
  }
  return false;
}

bool as_uint64(const json::value &v, uint64_t &out) {
  if (v.is_uint64()) {
    out = v.get_uint64();
    return true;
  }
  if (v.is_int64()) {
    const int64_t i = v.get_int64();
    if (i < 0) {
      return false;
    }
    out = static_cast<uint64_t>(i);
    return true;
  }
  if (v.is_double()) {
    const double d = v.get_double();
    if (d < 0.0 || std::floor(d) != d) {
      return false;
    }
    out = static_cast<uint64_t>(d);
    return true;
  }
  return false;
}

void reject(Session &session, std::string message, std::string param,
            std::string code = std::string()) {
  session.send_json_response(
      http::status::bad_request,
      zinferlm::serve::error_body(message, "invalid_request_error", param,
                                  code));
}

// Holds back bytes that could still turn out to be part of a stop sequence,
// and never splits a UTF-8 code point across two SSE frames.
class stream_buffer {
public:
  explicit stream_buffer(size_t hold) : hold_(hold) {}

  std::string feed(std::string_view bytes) {
    pending_.append(bytes.data(), bytes.size());
    const size_t safe = utf8_complete_prefix(pending_);
    if (safe <= hold_) {
      return {};
    }
    const size_t emit = utf8_floor(pending_, safe - hold_);
    if (emit == 0) {
      return {};
    }
    std::string out = pending_.substr(0, emit);
    pending_.erase(0, emit);
    return out;
  }

  std::string flush() {
    std::string out = std::move(pending_);
    pending_.clear();
    return out;
  }

private:
  static size_t utf8_floor(const std::string &s, size_t limit) {
    if (limit >= s.size()) {
      return s.size();
    }
    size_t i = limit;
    while (i > 0 && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) {
      --i;
    }
    return i;
  }

  static size_t utf8_complete_prefix(const std::string &s) {
    if (s.empty()) {
      return 0;
    }
    size_t i = s.size();
    size_t back = 0;
    while (i > 0 && back <= 4) {
      --i;
      const unsigned char c = static_cast<unsigned char>(s[i]);
      if ((c & 0xC0) != 0x80) {
        size_t need = 1;
        if ((c & 0xE0) == 0xC0) {
          need = 2;
        } else if ((c & 0xF0) == 0xE0) {
          need = 3;
        } else if ((c & 0xF8) == 0xF0) {
          need = 4;
        }
        const size_t have = s.size() - i;
        return have >= need ? s.size() : i;
      }
      ++back;
    }
    // No lead byte within the last few bytes: treat the whole buffer as
    // complete rather than stalling the stream forever.
    return s.size();
  }

  std::string pending_;
  size_t hold_;
};

bool parse_content(const json::value &content, const std::string &path,
                   std::string &out, Session &session) {
  if (content.is_string()) {
    out = json::value_to<std::string>(content);
    return true;
  }
  if (content.is_null()) {
    out.clear();
    return true;
  }
  if (!content.is_array()) {
    reject(session,
           "Content must be a string or an array of content parts: " + path,
           path);
    return false;
  }

  const auto &parts = content.as_array();
  for (size_t j = 0; j < parts.size(); ++j) {
    const std::string part_path = path + "[" + std::to_string(j) + "]";
    if (!parts[j].is_object()) {
      reject(session, "Content part must be an object: " + part_path,
             part_path);
      return false;
    }
    const auto &part = parts[j].as_object();
    const json::value *type = field(part, "type");
    if (type == nullptr || !type->is_string()) {
      reject(session, "Content part is missing a string 'type': " + part_path,
             part_path + ".type");
      return false;
    }
    if (json::value_to<std::string>(*type) != "text") {
      reject(session, "Only text content parts are supported: " + part_path,
             part_path + ".type", "unsupported_content_type");
      return false;
    }
    const json::value *text = field(part, "text");
    if (text == nullptr || !text->is_string()) {
      reject(session,
             "Text content part is missing a string 'text': " + part_path,
             part_path + ".text");
      return false;
    }
    out += json::value_to<std::string>(*text);
  }
  return true;
}

bool parse_messages(Session &session, const json::value &value,
                    std::vector<zinferlm::ChatMessage> &out) {
  if (!value.is_array() || value.as_array().empty()) {
    reject(session, "'messages' must be a non-empty array", "messages");
    return false;
  }

  const auto &messages = value.as_array();
  for (size_t i = 0; i < messages.size(); ++i) {
    const std::string path = "messages[" + std::to_string(i) + "]";
    if (!messages[i].is_object()) {
      reject(session, "Each message must be an object: " + path, path);
      return false;
    }
    const auto &message = messages[i].as_object();

    const json::value *role_value = field(message, "role");
    if (role_value == nullptr || !role_value->is_string()) {
      reject(session, "Message is missing a string 'role': " + path,
             path + ".role");
      return false;
    }
    std::string role = json::value_to<std::string>(*role_value);
    if (role == "developer") {
      role = "system";
    } else if (role != "system" && role != "user" && role != "assistant") {
      reject(session,
             "Unsupported message role '" + role +
                 "'; this server supports system, user and assistant",
             path + ".role", "unsupported_role");
      return false;
    }

    const json::value *content = field(message, "content");
    std::string text;
    if (content == nullptr) {
      reject(session, "Message is missing 'content': " + path,
             path + ".content");
      return false;
    }
    if (!parse_content(*content, path + ".content", text, session)) {
      return false;
    }
    out.emplace_back(role, std::move(text));
  }
  return true;
}

bool parse_request(Session &session, const json::object &payload,
                   parsed_chat_request &req) {
  const json::value *messages = field(payload, "messages");
  if (messages == nullptr) {
    reject(session, "'messages' is required", "messages");
    return false;
  }
  if (!parse_messages(session, *messages, req.messages)) {
    return false;
  }

  if (const json::value *model = field(payload, "model")) {
    if (!model->is_string()) {
      reject(session, "'model' must be a string", "model");
      return false;
    }
    req.model = json::value_to<std::string>(*model);
  }

  if (const json::value *stream = field(payload, "stream")) {
    if (!as_bool(*stream, req.stream)) {
      reject(session, "'stream' must be a boolean", "stream");
      return false;
    }
  }

  if (const json::value *options = field(payload, "stream_options")) {
    if (!options->is_object()) {
      reject(session, "'stream_options' must be an object", "stream_options");
      return false;
    }
    if (const json::value *include =
            field(options->as_object(), "include_usage")) {
      if (!as_bool(*include, req.include_usage)) {
        reject(session, "'stream_options.include_usage' must be a boolean",
               "stream_options.include_usage");
        return false;
      }
    }
  }

  const auto &config = zinferlm::ConfigManager::get_config();
  uint64_t max_tokens = static_cast<uint64_t>(config.max_tokens);

  for (const char *key : {"max_completion_tokens", "max_tokens"}) {
    if (const json::value *value = field(payload, key)) {
      uint64_t requested = 0;
      if (!as_uint64(*value, requested) || requested == 0) {
        reject(session, std::string("'") + key + "' must be a positive integer",
               key);
        return false;
      }
      max_tokens = requested;
      break;
    }
  }
  max_tokens = std::min<uint64_t>(max_tokens, config.max_tokens);
  req.max_tokens = static_cast<uint32_t>(max_tokens);

  if (const json::value *temperature = field(payload, "temperature")) {
    double value = 0.0;
    if (!as_double(*temperature, value) || value < 0.0 || value > 2.0) {
      reject(session, "'temperature' must be a number between 0 and 2",
             "temperature");
      return false;
    }
    req.temperature = static_cast<float>(value);
  }

  if (const json::value *top_p = field(payload, "top_p")) {
    double value = 0.0;
    if (!as_double(*top_p, value) || value < 0.0 || value > 1.0) {
      reject(session, "'top_p' must be a number between 0 and 1", "top_p");
      return false;
    }
    req.top_p = static_cast<float>(value);
  }

  if (const json::value *top_k = field(payload, "top_k")) {
    uint64_t value = 0;
    if (!as_uint64(*top_k, value)) {
      reject(session, "'top_k' must be a non-negative integer", "top_k");
      return false;
    }
    req.top_k = static_cast<uint32_t>(value);
  }

  if (const json::value *n = field(payload, "n")) {
    uint64_t value = 0;
    if (!as_uint64(*n, value)) {
      reject(session, "'n' must be a positive integer", "n");
      return false;
    }
    if (value != 1) {
      reject(session, "Only n=1 is supported by this server", "n",
             "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *seed = field(payload, "seed")) {
    uint64_t value = 0;
    if (!as_uint64(*seed, value)) {
      reject(session, "'seed' must be a non-negative integer", "seed");
      return false;
    }
    req.seed = value;
  }

  if (const json::value *stop = field(payload, "stop")) {
    if (stop->is_string()) {
      req.stop.push_back(json::value_to<std::string>(*stop));
    } else if (stop->is_array()) {
      for (const auto &entry : stop->as_array()) {
        if (!entry.is_string()) {
          reject(session, "'stop' must contain only strings", "stop");
          return false;
        }
        req.stop.push_back(json::value_to<std::string>(entry));
      }
    } else if (!stop->is_null()) {
      reject(session, "'stop' must be a string or an array of strings", "stop");
      return false;
    }
    if (req.stop.size() > 4) {
      reject(session, "At most 4 stop sequences are supported", "stop");
      return false;
    }
    for (const auto &sequence : req.stop) {
      if (sequence.empty()) {
        reject(session, "'stop' sequences must not be empty", "stop");
        return false;
      }
    }
  }

  // Parameters that change sampling semantics but are not implemented here.
  // Failing loudly is better than silently returning something different from
  // what the caller asked for.
  for (const char *key : {"frequency_penalty", "presence_penalty"}) {
    if (const json::value *value = field(payload, key)) {
      double penalty = 0.0;
      if (!as_double(*value, penalty)) {
        reject(session, std::string("'") + key + "' must be a number", key);
        return false;
      }
      if (penalty != 0.0) {
        reject(session,
               std::string("'") + key + "' is not supported by this server",
               key, "unsupported_parameter");
        return false;
      }
    }
  }

  if (const json::value *logprobs = field(payload, "logprobs")) {
    bool enabled = false;
    if (!as_bool(*logprobs, enabled)) {
      reject(session, "'logprobs' must be a boolean", "logprobs");
      return false;
    }
    if (enabled) {
      reject(session, "'logprobs' is not supported by this server", "logprobs",
             "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *top_logprobs = field(payload, "top_logprobs")) {
    uint64_t value = 0;
    if (!as_uint64(*top_logprobs, value)) {
      reject(session, "'top_logprobs' must be a non-negative integer",
             "top_logprobs");
      return false;
    }
    if (value != 0) {
      reject(session, "'top_logprobs' is not supported by this server",
             "top_logprobs", "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *bias = field(payload, "logit_bias")) {
    if (bias->is_object() && !bias->as_object().empty()) {
      reject(session, "'logit_bias' is not supported by this server",
             "logit_bias", "unsupported_parameter");
      return false;
    }
  }

  for (const char *key : {"tools", "functions"}) {
    if (const json::value *value = field(payload, key)) {
      if (!value->is_null()) {
        reject(session,
               std::string("'") + key +
                   "' (tool calling) is not supported by this server",
               key, "unsupported_parameter");
        return false;
      }
    }
  }

  if (const json::value *tool_choice = field(payload, "tool_choice")) {
    if (!tool_choice->is_null() &&
        !(tool_choice->is_string() &&
          json::value_to<std::string>(*tool_choice) == "none")) {
      reject(session, "'tool_choice' is not supported by this server",
             "tool_choice", "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *format = field(payload, "response_format")) {
    if (!format->is_object()) {
      reject(session, "'response_format' must be an object", "response_format");
      return false;
    }
    if (const json::value *type = field(format->as_object(), "type")) {
      if (!type->is_string()) {
        reject(session, "'response_format.type' must be a string",
               "response_format.type");
        return false;
      }
      const std::string name = json::value_to<std::string>(*type);
      if (name != "text" && name != "json_object") {
        reject(session,
               "Only response_format types 'text' and 'json_object' are "
               "supported",
               "response_format.type", "unsupported_parameter");
        return false;
      }
    }
  }

  return true;
}

bool parse_completion_request(Session &session, const json::object &payload,
                              parsed_completion_request &req) {
  const json::value *prompt = field(payload, "prompt");
  if (prompt == nullptr) {
    reject(session, "'prompt' is required", "prompt");
    return false;
  }
  if (!prompt->is_string()) {
    reject(session,
           "'prompt' must be a string; token and array prompts are not "
           "supported by this server",
           "prompt", "unsupported_parameter");
    return false;
  }
  req.prompt = json::value_to<std::string>(*prompt);
  if (req.prompt.empty()) {
    reject(session, "'prompt' must not be empty", "prompt");
    return false;
  }

  if (const json::value *model = field(payload, "model")) {
    if (!model->is_string()) {
      reject(session, "'model' must be a string", "model");
      return false;
    }
    req.model = json::value_to<std::string>(*model);
  }

  if (const json::value *stream = field(payload, "stream")) {
    if (!as_bool(*stream, req.stream)) {
      reject(session, "'stream' must be a boolean", "stream");
      return false;
    }
  }

  if (const json::value *options = field(payload, "stream_options")) {
    if (!options->is_object()) {
      reject(session, "'stream_options' must be an object", "stream_options");
      return false;
    }
    if (const json::value *include =
            field(options->as_object(), "include_usage")) {
      if (!as_bool(*include, req.include_usage)) {
        reject(session, "'stream_options.include_usage' must be a boolean",
               "stream_options.include_usage");
        return false;
      }
    }
  }

  if (const json::value *echo = field(payload, "echo")) {
    if (!as_bool(*echo, req.echo)) {
      reject(session, "'echo' must be a boolean", "echo");
      return false;
    }
  }

  const auto &config = zinferlm::ConfigManager::get_config();
  // OpenAI's legacy completions endpoint defaults max_tokens to 16, unlike
  // chat completions where the model context limit applies.
  uint64_t max_tokens = 16;
  if (const json::value *value = field(payload, "max_tokens")) {
    uint64_t requested = 0;
    if (!as_uint64(*value, requested) || requested == 0) {
      reject(session, "'max_tokens' must be a positive integer", "max_tokens");
      return false;
    }
    max_tokens = requested;
  }
  max_tokens = std::min<uint64_t>(max_tokens, config.max_tokens);
  req.max_tokens = static_cast<uint32_t>(max_tokens);

  if (const json::value *temperature = field(payload, "temperature")) {
    double value = 0.0;
    if (!as_double(*temperature, value) || value < 0.0 || value > 2.0) {
      reject(session, "'temperature' must be a number between 0 and 2",
             "temperature");
      return false;
    }
    req.temperature = static_cast<float>(value);
  }

  if (const json::value *top_p = field(payload, "top_p")) {
    double value = 0.0;
    if (!as_double(*top_p, value) || value < 0.0 || value > 1.0) {
      reject(session, "'top_p' must be a number between 0 and 1", "top_p");
      return false;
    }
    req.top_p = static_cast<float>(value);
  }

  if (const json::value *top_k = field(payload, "top_k")) {
    uint64_t value = 0;
    if (!as_uint64(*top_k, value)) {
      reject(session, "'top_k' must be a non-negative integer", "top_k");
      return false;
    }
    req.top_k = static_cast<uint32_t>(value);
  }

  if (const json::value *n = field(payload, "n")) {
    uint64_t value = 0;
    if (!as_uint64(*n, value) || value == 0) {
      reject(session, "'n' must be a positive integer", "n");
      return false;
    }
    if (value != 1) {
      reject(session, "Only n=1 is supported by this server", "n",
             "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *best_of = field(payload, "best_of")) {
    uint64_t value = 0;
    if (!as_uint64(*best_of, value) || value == 0) {
      reject(session, "'best_of' must be a positive integer", "best_of");
      return false;
    }
    if (value != 1) {
      reject(session, "Only best_of=1 is supported by this server", "best_of",
             "unsupported_parameter");
      return false;
    }
  }

  if (const json::value *seed = field(payload, "seed")) {
    uint64_t value = 0;
    if (!as_uint64(*seed, value)) {
      reject(session, "'seed' must be a non-negative integer", "seed");
      return false;
    }
    req.seed = value;
  }

  if (const json::value *stop = field(payload, "stop")) {
    if (stop->is_string()) {
      req.stop.push_back(json::value_to<std::string>(*stop));
    } else if (stop->is_array()) {
      for (const auto &entry : stop->as_array()) {
        if (!entry.is_string()) {
          reject(session, "'stop' must contain only strings", "stop");
          return false;
        }
        req.stop.push_back(json::value_to<std::string>(entry));
      }
    } else if (!stop->is_null()) {
      reject(session, "'stop' must be a string or an array of strings", "stop");
      return false;
    }
    if (req.stop.size() > 4) {
      reject(session, "At most 4 stop sequences are supported", "stop");
      return false;
    }
    for (const auto &sequence : req.stop) {
      if (sequence.empty()) {
        reject(session, "'stop' sequences must not be empty", "stop");
        return false;
      }
    }
  }

  if (const json::value *suffix = field(payload, "suffix")) {
    if (!suffix->is_null() &&
        !(suffix->is_string() &&
          json::value_to<std::string>(*suffix).empty())) {
      reject(session, "'suffix' is not supported by this server", "suffix",
             "unsupported_parameter");
      return false;
    }
  }

  // OpenAI's legacy endpoint takes an integer logprobs count, not a boolean.
  if (const json::value *logprobs = field(payload, "logprobs")) {
    if (!logprobs->is_null()) {
      uint64_t value = 0;
      if (!as_uint64(*logprobs, value)) {
        reject(session, "'logprobs' must be a non-negative integer",
               "logprobs");
        return false;
      }
      if (value != 0) {
        reject(session, "'logprobs' is not supported by this server", "logprobs",
               "unsupported_parameter");
        return false;
      }
    }
  }

  for (const char *key : {"frequency_penalty", "presence_penalty"}) {
    if (const json::value *value = field(payload, key)) {
      double penalty = 0.0;
      if (!as_double(*value, penalty)) {
        reject(session, std::string("'") + key + "' must be a number", key);
        return false;
      }
      if (penalty != 0.0) {
        reject(session,
               std::string("'") + key + "' is not supported by this server",
               key, "unsupported_parameter");
        return false;
      }
    }
  }

  if (const json::value *bias = field(payload, "logit_bias")) {
    if (bias->is_object() && !bias->as_object().empty()) {
      reject(session, "'logit_bias' is not supported by this server",
             "logit_bias", "unsupported_parameter");
      return false;
    }
  }

  return true;
}

} // namespace

void health_check(Session &session) {
  json::object obj = {{"status", "healthy"}};
  session.send_json_response(http::status::ok, obj);
}

void list_models(Session &session) {
  const auto &config = zinferlm::ConfigManager::get_config();
  session.send_json_response(
      http::status::ok,
      zinferlm::serve::models_response(
          zinferlm::serve::kServedModelId, zinferlm::serve::unix_now(),
          static_cast<uint32_t>(config.max_ctx)));
}

void retrieve_model(Session &session, std::string_view model_id) {
  const auto &config = zinferlm::ConfigManager::get_config();
  if (model_id == zinferlm::serve::kServedModelId) {
    session.send_json_response(
        http::status::ok,
        zinferlm::serve::model_object(
            zinferlm::serve::kServedModelId, zinferlm::serve::unix_now(),
            static_cast<uint32_t>(config.max_ctx)));
    return;
  }

  session.send_json_response(
      http::status::not_found,
      zinferlm::serve::error_body(
          "The model `" + std::string(model_id) + "` does not exist.",
          "NotFoundError", std::string_view(), "model_not_found"));
}

void scrape_metrics(Session &session) {
  session.send_text_response(http::status::ok, zinferlm::get_metrics());
}

void chat_completion(Session &session, json::object req_payload) {
  parsed_chat_request req;
  if (!parse_request(session, req_payload, req)) {
    return;
  }

  const std::string id = zinferlm::serve::new_completion_id();
  const int64_t created = zinferlm::serve::unix_now();

  // The served model id is fixed. Clients may send any "model" string, but the
  // response always advertises the model this server is configured for.
  const std::string model(zinferlm::serve::kServedModelId);

  const bool stream = req.stream;
  const bool include_usage = req.stream && req.include_usage;

  size_t max_stop_length = 0;
  for (const auto &sequence : req.stop) {
    max_stop_length = std::max(max_stop_length, sequence.size());
  }

  auto state = std::make_shared<completion_state>();
  auto buffer = std::make_shared<stream_buffer>(
      max_stop_length > 0 ? max_stop_length - 1 : 0);
  auto current_session = session.shared_from_this();

  zinferlm::events::event_callback_t cb =
      [current_session, state, buffer, id, model, created, stream,
       include_usage](zinferlm::events::inference_event_t event) {
        try {
          if (auto generated_event =
                  std::get_if<zinferlm::events::token_generated_event_t>(
                      &event)) {
            if (!stream) {
              return;
            }
            std::string safe = buffer->feed(generated_event->token);
            if (!safe.empty()) {
              current_session->stream_json_message(zinferlm::serve::chunk(
                  id, model, created,
                  json::object{{"content", std::move(safe)}}, nullptr));
            }
            return;
          }

          auto completed_event =
              std::get_if<zinferlm::events::generation_completed_event_t>(
                  &event);
          if (completed_event == nullptr) {
            return;
          }

          state->prompt_tokens = completed_event->prompt_tokens;
          state->completion_tokens = completed_event->completion_tokens;
          state->status = completed_event->status;

          if (stream) {
            std::string tail = buffer->flush();
            if (!tail.empty()) {
              current_session->stream_json_message(zinferlm::serve::chunk(
                  id, model, created,
                  json::object{{"content", std::move(tail)}}, nullptr));
            }
            current_session->stream_json_message(zinferlm::serve::chunk(
                id, model, created, json::object{},
                zinferlm::serve::finish_reason_value(completed_event->status)));
            if (include_usage) {
              current_session->stream_json_message(zinferlm::serve::usage_chunk(
                  id, model, created, completed_event->prompt_tokens,
                  completed_event->completion_tokens));
            }
            current_session->end_stream();
          }

          zinferlm::events::EventDispatcher::get_instance().unlisten(id);
        } catch (const std::exception &e) {
          // Never let a streaming failure escape into the scheduler thread.
          std::cerr << "chat completion event failed: " << e.what() << "\n";
          zinferlm::events::EventDispatcher::get_instance().unlisten(id);
          if (stream) {
            current_session->end_stream();
          }
        }
      };

  zinferlm::events::EventDispatcher &dispatcher =
      zinferlm::events::EventDispatcher::get_instance();

  if (stream) {
    session.initiate_streaming();
    // Announce the role before any content, matching the reference stream.
    session.stream_json_message(zinferlm::serve::chunk(
        id, model, created,
        json::object{{"role", "assistant"}, {"content", ""}}, nullptr));
  }

  std::set<zinferlm::events::InferenceEvent> events = {
      zinferlm::events::InferenceEvent::GENERATION_COMPLETED,
      zinferlm::events::InferenceEvent::TOKEN_GENERATED};
  dispatcher.listen(id, cb, events);

  zinferlm::chat_params_t params = {
      .chat_id = id,
      .max_tokens = req.max_tokens,
      .temperature = req.temperature,
      .top_k = req.top_k,
      .top_p = req.top_p,
      .stop = req.stop,
      .seed = req.seed,
  };

  zinferlm::Chat chat(zinferlm::Model::instance());
  std::future<std::string> result;

  try {
    result = chat.invoke(req.messages, params);
  } catch (const std::exception &e) {
    dispatcher.unlisten(id);
    if (stream) {
      session.stream_json_message(zinferlm::serve::error_body(
          std::string("inference failed: ") + e.what(), "server_error"));
      session.end_stream();
    } else {
      session.send_json_response(
          http::status::service_unavailable,
          zinferlm::serve::error_body(
              std::string("inference failed: ") + e.what(), "server_error"));
    }
    return;
  }

  if (stream) {
    // The request is driven entirely by the event callback.
    return;
  }

  try {
    std::string output = result.get();
    // The completion event is dispatched before the promise is fulfilled, so
    // `state` is populated by the time get() returns.
    session.send_json_response(
        http::status::ok, zinferlm::serve::completion_response(
                              id, model, created, output, state->status,
                              state->prompt_tokens, state->completion_tokens));
  } catch (const std::exception &e) {
    // The engine cancels in-flight requests during shutdown; the caller must
    // see an error response instead of a blocked handler thread.
    session.send_json_response(
        http::status::service_unavailable,
        zinferlm::serve::error_body(
            std::string("inference cancelled: ") + e.what(), "server_error"));
  }
}

void text_completion(Session &session, json::object req_payload) {
  parsed_completion_request req;
  if (!parse_completion_request(session, req_payload, req)) {
    return;
  }

  const std::string id = zinferlm::serve::new_completion_id("cmpl-");
  const int64_t created = zinferlm::serve::unix_now();

  // The served model id is fixed. Clients may send any "model" string, but the
  // response always advertises the model this server is configured for.
  const std::string model(zinferlm::serve::kServedModelId);

  const bool stream = req.stream;
  const bool include_usage = req.stream && req.include_usage;

  size_t max_stop_length = 0;
  for (const auto &sequence : req.stop) {
    max_stop_length = std::max(max_stop_length, sequence.size());
  }

  auto state = std::make_shared<completion_state>();
  auto buffer = std::make_shared<stream_buffer>(
      max_stop_length > 0 ? max_stop_length - 1 : 0);
  auto current_session = session.shared_from_this();

  zinferlm::events::event_callback_t cb =
      [current_session, state, buffer, id, model, created, stream,
       include_usage](zinferlm::events::inference_event_t event) {
        try {
          if (auto generated_event =
                  std::get_if<zinferlm::events::token_generated_event_t>(
                      &event)) {
            if (!stream) {
              return;
            }
            std::string safe = buffer->feed(generated_event->token);
            if (!safe.empty()) {
              current_session->stream_json_message(
                  zinferlm::serve::text_chunk(id, model, created,
                                              std::move(safe), nullptr));
            }
            return;
          }

          auto completed_event =
              std::get_if<zinferlm::events::generation_completed_event_t>(
                  &event);
          if (completed_event == nullptr) {
            return;
          }

          state->prompt_tokens = completed_event->prompt_tokens;
          state->completion_tokens = completed_event->completion_tokens;
          state->status = completed_event->status;

          if (stream) {
            std::string tail = buffer->flush();
            if (!tail.empty()) {
              current_session->stream_json_message(
                  zinferlm::serve::text_chunk(id, model, created,
                                              std::move(tail), nullptr));
            }
            current_session->stream_json_message(zinferlm::serve::text_chunk(
                id, model, created, std::string{},
                zinferlm::serve::finish_reason_value(completed_event->status)));
            if (include_usage) {
              current_session->stream_json_message(zinferlm::serve::usage_chunk(
                  id, model, created, completed_event->prompt_tokens,
                  completed_event->completion_tokens, "text_completion"));
            }
            current_session->end_stream();
          }

          zinferlm::events::EventDispatcher::get_instance().unlisten(id);
        } catch (const std::exception &e) {
          // Never let a streaming failure escape into the scheduler thread.
          std::cerr << "text completion event failed: " << e.what() << "\n";
          zinferlm::events::EventDispatcher::get_instance().unlisten(id);
          if (stream) {
            current_session->end_stream();
          }
        }
      };

  zinferlm::events::EventDispatcher &dispatcher =
      zinferlm::events::EventDispatcher::get_instance();

  if (stream) {
    session.initiate_streaming();
    if (req.echo) {
      session.stream_json_message(zinferlm::serve::text_chunk(
          id, model, created, req.prompt, nullptr));
    }
  }

  std::set<zinferlm::events::InferenceEvent> events = {
      zinferlm::events::InferenceEvent::GENERATION_COMPLETED,
      zinferlm::events::InferenceEvent::TOKEN_GENERATED};
  dispatcher.listen(id, cb, events);

  std::vector<zinferlm::ChatMessage> messages;
  messages.emplace_back("user", req.prompt);

  zinferlm::chat_params_t params = {
      .chat_id = id,
      .max_tokens = req.max_tokens,
      .temperature = req.temperature,
      .top_k = req.top_k,
      .top_p = req.top_p,
      .stop = req.stop,
      .seed = req.seed,
      .use_template = false,
  };

  zinferlm::Chat chat(zinferlm::Model::instance());
  std::future<std::string> result;

  try {
    result = chat.invoke(messages, params);
  } catch (const std::exception &e) {
    dispatcher.unlisten(id);
    if (stream) {
      session.stream_json_message(zinferlm::serve::error_body(
          std::string("inference failed: ") + e.what(), "server_error"));
      session.end_stream();
    } else {
      session.send_json_response(
          http::status::service_unavailable,
          zinferlm::serve::error_body(
              std::string("inference failed: ") + e.what(), "server_error"));
    }
    return;
  }

  if (stream) {
    // The request is driven entirely by the event callback.
    return;
  }

  try {
    std::string output = result.get();
    if (req.echo) {
      output = req.prompt + output;
    }
    // The completion event is dispatched before the promise is fulfilled, so
    // `state` is populated by the time get() returns.
    session.send_json_response(
        http::status::ok,
        zinferlm::serve::text_completion_response(
            id, model, created, output, state->status, state->prompt_tokens,
            state->completion_tokens));
  } catch (const std::exception &e) {
    // The engine cancels in-flight requests during shutdown; the caller must
    // see an error response instead of a blocked handler thread.
    session.send_json_response(
        http::status::service_unavailable,
        zinferlm::serve::error_body(
            std::string("inference cancelled: ") + e.what(), "server_error"));
  }
}
