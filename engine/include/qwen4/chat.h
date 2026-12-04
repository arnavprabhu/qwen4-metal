// Qwen4 chat template and tool-call rendering.
#pragma once

#include "qwen4/json.h"

#include <string>
#include <vector>

namespace qwen4 {

struct ChatMessage {
    std::string role;          // system, developer, user, assistant, tool
    Json content;              // string or multimodal parts array
    std::string reasoning;     // reasoning_content
    Json tool_calls;           // assistant tool_calls array
    std::string tool_call_id;  // tool result correlation
};

struct ChatOptions {
    std::string reasoning_effort = "high"; // xhigh, high, low, off
    bool enable_thinking = true;
    bool preserve_thinking = true;
    std::vector<Json> tools;
};

// Render the exact Qwen4 Jinja chat format for the text-only path.
std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & opts);

// Parse `<tool_call><function=...><parameter=...>...</parameter></function></tool_call>`
// blocks out of generated text. Returns an OpenAI-style tool_calls array.
Json parse_tool_calls(const std::string & text);

} // namespace qwen4
