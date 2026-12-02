#include "openai_protocol.hpp"

#include <ctime>
#include <random>
#include <utility>

namespace zinferlm {
namespace serve {

namespace {
constexpr const char *kSystemFingerprint = "fp_zinferlm";

json::value string_or_null(std::string_view v) {
  if (v.empty()) {
    return nullptr;
  }
  return json::value(std::string(v));
}
} // namespace

std::string new_completion_id(std::string_view prefix) {
  static constexpr char charset[] = "0123456789"
                                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                                    "abcdefghijklmnopqrstuvwxyz";

  // Thread-local generator: ids are created on request-handler threads.
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  std::uniform_int_distribution<size_t> dist(0, sizeof(charset) - 2);

  std::string suffix;
  suffix.reserve(29);
  for (size_t i = 0; i < 29; ++i) {
    suffix += charset[dist(rng)];
  }
  return std::string(prefix) + suffix;
}

int64_t unix_now() { return static_cast<int64_t>(std::time(nullptr)); }

const char *finish_reason(zinferlm::StreamStatus status) {
  switch (status) {
  case zinferlm::StreamStatus::EOS:
    return "stop";
  case zinferlm::StreamStatus::MAX_TOKENS_REACHED:
  case zinferlm::StreamStatus::MAX_CTX_REACHED:
    return "length";
  case zinferlm::StreamStatus::CANCELLED:
    return "stop";
  case zinferlm::StreamStatus::CONTINUE:
    break;
  }
  return nullptr;
}

json::value finish_reason_value(zinferlm::StreamStatus status) {
  const char *reason = finish_reason(status);
  if (reason == nullptr) {
    return nullptr;
  }
  return json::value(reason);
}

json::object usage_body(size_t prompt_tokens, size_t completion_tokens) {
  return {{"prompt_tokens", static_cast<uint64_t>(prompt_tokens)},
          {"completion_tokens", static_cast<uint64_t>(completion_tokens)},
          {"total_tokens",
           static_cast<uint64_t>(prompt_tokens + completion_tokens)},
          {"prompt_tokens_details", json::object{{"cached_tokens", 0}}},
          {"completion_tokens_details", json::object{{"reasoning_tokens", 0}}}};
}

json::object model_object(std::string_view id, int64_t created,
                          uint32_t max_model_len) {
  return {{"id", std::string(id)},
          {"object", "model"},
          {"created", created},
          {"owned_by", "vllm"},
          {"root", std::string(id)},
          {"parent", nullptr},
          {"max_model_len", static_cast<uint64_t>(max_model_len)}};
}

json::object models_response(std::string_view id, int64_t created,
                             uint32_t max_model_len) {
  json::array data;
  data.emplace_back(model_object(id, created, max_model_len));
  return {{"object", "list"}, {"data", std::move(data)}};
}

json::object chunk(std::string_view id, std::string_view model, int64_t created,
                   json::object delta, json::value finish, int index) {
  json::object choice{{"index", index},
                      {"delta", std::move(delta)},
                      {"logprobs", nullptr},
                      {"finish_reason", std::move(finish)}};
  json::array choices;
  choices.emplace_back(std::move(choice));

  return {{"id", std::string(id)},
          {"object", "chat.completion.chunk"},
          {"created", created},
          {"model", std::string(model)},
          {"system_fingerprint", kSystemFingerprint},
          {"choices", std::move(choices)}};
}

json::object usage_chunk(std::string_view id, std::string_view model,
                         int64_t created, size_t prompt_tokens,
                         size_t completion_tokens, std::string_view object) {
  return {{"id", std::string(id)},
          {"object", std::string(object)},
          {"created", created},
          {"model", std::string(model)},
          {"system_fingerprint", kSystemFingerprint},
          {"choices", json::array()},
          {"usage", usage_body(prompt_tokens, completion_tokens)}};
}

json::object completion_response(std::string_view id, std::string_view model,
                                 int64_t created, std::string_view content,
                                 zinferlm::StreamStatus status,
                                 size_t prompt_tokens,
                                 size_t completion_tokens) {
  json::object message{{"role", "assistant"},
                       {"content", std::string(content)},
                       {"refusal", nullptr}};
  json::object choice{{"index", 0},
                      {"message", std::move(message)},
                      {"logprobs", nullptr},
                      {"finish_reason", finish_reason_value(status)}};
  json::array choices;
  choices.emplace_back(std::move(choice));

  return {{"id", std::string(id)},
          {"object", "chat.completion"},
          {"created", created},
          {"model", std::string(model)},
          {"system_fingerprint", kSystemFingerprint},
          {"choices", std::move(choices)},
          {"usage", usage_body(prompt_tokens, completion_tokens)}};
}

json::object text_chunk(std::string_view id, std::string_view model,
                        int64_t created, std::string_view text,
                        json::value finish, int index) {
  json::object choice{{"text", std::string(text)},
                      {"index", index},
                      {"logprobs", nullptr},
                      {"finish_reason", std::move(finish)}};
  json::array choices;
  choices.emplace_back(std::move(choice));

  return {{"id", std::string(id)},
          {"object", "text_completion"},
          {"created", created},
          {"model", std::string(model)},
          {"system_fingerprint", kSystemFingerprint},
          {"choices", std::move(choices)}};
}

json::object text_completion_response(std::string_view id, std::string_view model,
                                      int64_t created, std::string_view text,
                                      zinferlm::StreamStatus status,
                                      size_t prompt_tokens,
                                      size_t completion_tokens) {
  json::object choice{{"text", std::string(text)},
                      {"index", 0},
                      {"logprobs", nullptr},
                      {"finish_reason", finish_reason_value(status)}};
  json::array choices;
  choices.emplace_back(std::move(choice));

  return {{"id", std::string(id)},
          {"object", "text_completion"},
          {"created", created},
          {"model", std::string(model)},
          {"system_fingerprint", kSystemFingerprint},
          {"choices", std::move(choices)},
          {"usage", usage_body(prompt_tokens, completion_tokens)}};
}

json::object error_body(std::string_view message, std::string_view type,
                        std::string_view param, std::string_view code) {
  json::object error{{"message", std::string(message)},
                     {"type", std::string(type)},
                     {"param", string_or_null(param)},
                     {"code", string_or_null(code)}};
  return json::object{{"error", std::move(error)}};
}

} // namespace serve
} // namespace zinferlm
