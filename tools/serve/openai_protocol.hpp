#pragma once

#include <boost/json.hpp>
#include <cstdint>
#include <string>
#include <string_view>

#include <zinferlm/models.h>

namespace zinferlm {
namespace serve {

namespace json = boost::json;

// Identifier in the "chatcmpl-..." form expected by OpenAI clients.
std::string new_completion_id();

// Unix epoch seconds, as used by the "created" field.
int64_t unix_now();

// Maps an engine stop status onto the OpenAI finish_reason vocabulary.
// Returns nullptr while generation is still running (CONTINUE).
const char *finish_reason(zinferlm::StreamStatus status);

// finish_reason as a JSON value (nullptr -> JSON null).
json::value finish_reason_value(zinferlm::StreamStatus status);

json::object usage_body(size_t prompt_tokens, size_t completion_tokens);

// One SSE frame of a streaming completion.
json::object chunk(std::string_view id, std::string_view model, int64_t created,
                   json::object delta, json::value finish, int index = 0);

// Terminal usage frame, emitted only when stream_options.include_usage is set.
json::object usage_chunk(std::string_view id, std::string_view model,
                         int64_t created, size_t prompt_tokens,
                         size_t completion_tokens);

// Whole (non-streaming) chat.completion object.
json::object completion_response(std::string_view id, std::string_view model,
                                 int64_t created, std::string_view content,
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
