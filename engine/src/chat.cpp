#include "qwen4/chat.h"
#include "qwen4/common.h"

#include <algorithm>
#include <cctype>

namespace qwen4 {

namespace {

std::string render_content(const Json & content) {
    if (content.is_null()) return "";
    if (content.is_string()) return content.as_str();
    if (content.is_array()) {
        std::string out;
        for (const auto & part : content.array()) {
            if (part.is_string()) { out += part.as_str(); continue; }
            const std::string type = part["type"].str_or("");
            if (type == "text") {
                out += part["text"].str_or("");
            } else if (type == "image" || type == "image_url") {
                out += "<|vision_start|><|image_pad|><|vision_end|>";
            } else if (type == "video" || type == "video_url") {
                out += "<|vision_start|><|video_pad|><|vision_end|>";
            } else if (type == "audio" || type == "audio_url") {
                out += "<|audio_start|><|audio_pad|><|audio_end|>";
            } else {
                out += part.dump();
            }
        }
        return out;
    }
    return content.dump();
}

std::string render_reasoning(const std::string & reasoning) { return reasoning; }

std::string render_tool_schema(const Json & tool) {
    if (!tool.is_object()) return tool.dump();
    if (tool.has("type") && tool["type"].str_or("") == "function" && tool.has("function")) {
        return tool.dump();
    }
    if (tool.has("function")) {
        Json wrap;
        wrap.set("type", "function");
        wrap.set("function", tool["function"]);
        return wrap.dump();
    }
    Json wrap;
    wrap.set("type", "function");
    wrap.set("function", tool);
    return wrap.dump();
}

std::string render_tools(const std::vector<Json> & tools) {
    std::string out;
    out += "# Tools\n\n";
    out += "You may call one or more functions to assist with the user query.\n\n";
    out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
    for (const auto & tool : tools) {
        out += render_tool_schema(tool);
        out += "\n";
    }
    out += "</tools>\n\n";
    out += "If you choose to call a function, use exactly this format:\n";
    out += "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    return out;
}

std::string render_tool_calls(const Json & calls) {
    std::string out;
    if (!calls.is_array()) return out;
    for (const auto & call : calls.array()) {
        std::string name;
        Json args;
        if (call.has("function") && call["function"].is_object()) {
            name = call["function"]["name"].str_or("");
            args = call["function"]["arguments"];
        } else {
            name = call["name"].str_or("");
            args = call["arguments"];
        }
        out += "<tool_call>\n<function=" + name + ">\n";
        if (args.is_string()) {
            // OpenAI often sends arguments as a JSON string. The template only
            // accepts a dict, so parse it when possible.
            try {
                args = Json::parse(args.as_str());
            } catch (...) {
                args = Json();
            }
        }
        if (args.is_object()) {
            for (const auto & kv : args.object()) {
                out += "<parameter=" + kv.first + ">\n";
                if (kv.second.is_string()) out += kv.second.as_str();
                else out += kv.second.dump();
                out += "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

std::string trim_copy(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace((unsigned char) s[a])) ++a;
    while (b > a && std::isspace((unsigned char) s[b - 1])) --b;
    return s.substr(a, b - a);
}

} // namespace

std::string render_chat(const std::vector<ChatMessage> & messages, const ChatOptions & opts) {
    std::string effort = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
    if (!opts.enable_thinking) effort = "off";

    std::string out;
    out += "<|im_start|>system\n";
    out += "Reasoning effort is set to " + effort + ".";
    if (!opts.tools.empty()) {
        out += "\n\n";
        out += render_tools(opts.tools);
    }
    out += "<|im_end|>\n";

    for (const auto & m : messages) {
        const std::string role = m.role == "developer" ? "system" : m.role;
        if (role == "system" || role == "user") {
            out += "<|im_start|>" + role + "\n" + render_content(m.content) + "<|im_end|>\n";
        } else if (role == "assistant") {
            std::string reasoning = m.reasoning;
            std::string content = trim_copy(render_content(m.content));
            out += "<|im_start|>assistant\n";
            out += " thinking" + render_reasoning(reasoning) + "</think>" + content;
            if (m.tool_calls.is_array() && m.tool_calls.size() > 0) {
                out += render_tool_calls(m.tool_calls);
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + render_content(m.content) + "\n<|im_end|>\n";
        } else {
            fail("unsupported chat role: " + m.role);
        }
    }
    out += "<|im_start|>assistant\n";
    out += " thinking";
    if (effort == "off") out += "</think>";
    return out;
}

Json parse_tool_calls(const std::string & text) {
    std::vector<Json> calls;
    size_t pos = 0;
    while (true) {
        const size_t a = text.find("<tool_call>", pos);
        if (a == std::string::npos) break;
        const size_t b = text.find("</tool_call>", a);
        if (b == std::string::npos) break;
        const std::string body = text.substr(a + 11, b - (a + 11));
        Json call;
        const size_t fa = body.find("<function=");
        if (fa == std::string::npos) { pos = b + 12; continue; }
        const size_t fb = body.find('>', fa);
        const std::string name = body.substr(fa + 10, fb - (fa + 10));
        Json args;
        size_t p = fb + 1;
        while (true) {
            const size_t pa = body.find("<parameter=", p);
            if (pa == std::string::npos) break;
            const size_t pb = body.find('>', pa);
            if (pb == std::string::npos) break;
            const std::string key = body.substr(pa + 11, pb - (pa + 11));
            const size_t pe = body.find("</parameter>", pb + 1);
            if (pe == std::string::npos) break;
            std::string val = body.substr(pb + 1, pe - (pb + 1));
            if (!val.empty() && val.front() == '\n') val.erase(val.begin());
            if (!val.empty() && val.back() == '\n') val.pop_back();
            args.set(key, val);
            p = pe + 12;
        }
        call.set("id", "call_" + std::to_string(calls.size()));
        call.set("type", "function");
        Json fn;
        fn.set("name", name);
        fn.set("arguments", args.dump());
        call.set("function", fn);
        calls.push_back(std::move(call));
        pos = b + 12;
    }
    return Json(calls);
}

} // namespace qwen4
