#pragma once

#include <boost/json.hpp>
#include <cstdint>
#include <string>
#include <string_view>

#include <zinferlm/models.h>

namespace zinferlm {
namespace serve {

namespace json = boost::json;

// The single model this server advertises. Clients may send any "model" value,
// but every response (model listing and completions) reports this id.
inline constexpr std::string_view kServedModelId = "Qwen/Qwen2.5-3B-Instruct";

// Identifier in the "<prefix>..." form expected by OpenAI clients.
// Chat uses "chatcmpl-", legacy text completions use "cmpl-".
std::string new_completion_id(std::string_view prefix = "chatcmpl-");

// Unix epoch seconds, as used by the "created" field.
int64_t unix_now();

// Maps an engine stop status onto the OpenAI finish_reason vocabulary.
// Returns nullptr while generation is still running (CONTINUE).
const char *finish_reason(zinferlm::StreamStatus status);

// finish_reason as a JSON value (nullptr -> JSON null).
json::value finish_reason_value(zinferlm::StreamStatus status);

json::object usage_body(size_t prompt_tokens, size_t completion_tokens);

// One OpenAI/vLLM `model` object.
json::object model_object(std::string_view id, int64_t created,
                          uint32_t max_model_len);

// GET /v1/models payload: {"object":"list","data":[<model_object>]}.
json::object models_response(std::string_view id, int64_t created,
                             uint32_t max_model_len);

// One SSE frame of a streaming completion.
json::object chunk(std::string_view id, std::string_view model, int64_t created,
                   json::object delta, json::value finish, int index = 0);

// Terminal usage frame, emitted only when stream_options.include_usage is set.
// `object` is "chat.completion.chunk" for chat and "text_completion" for the
// legacy completions endpoint.
json::object usage_chunk(std::string_view id, std::string_view model,
                         int64_t created, size_t prompt_tokens,
                         size_t completion_tokens,
                         std::string_view object = "chat.completion.chunk");

// Whole (non-streaming) chat.completion object.
json::object completion_response(std::string_view id, std::string_view model,
                                 int64_t created, std::string_view content,
                                 zinferlm::StreamStatus status,
                                 size_t prompt_tokens,
                                 size_t completion_tokens);

// One SSE frame of a streaming legacy text completion.
json::object text_chunk(std::string_view id, std::string_view model,
                        int64_t created, std::string_view text,
                        json::value finish, int index = 0);

// Whole (non-streaming) text_completion object.
json::object text_completion_response(std::string_view id, std::string_view model,
                                      int64_t created, std::string_view text,
                                      zinferlm::StreamStatus status,
                                      size_t prompt_tokens,
                                      size_t completion_tokens);

// OpenAI-shaped error envelope:
//   {"error":{"message":..,"type":..,"param":..,"code":..}}
json::object error_body(std::string_view message, std::string_view type,
                        std::string_view param = std::string_view(),
                        std::string_view code = std::string_view());

} // namespace serve
} // namespace zinferlm
