#include "qwen4/server.h"
#include "qwen4/common.h"
#include "qwen4/chat.h"
#include "qwen4/json.h"
#include "qwen4/sampler.h"

#include <arpa/inet.h>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sstream>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace qwen4 {

namespace {

std::mutex g_gen_mu;

struct HttpRequest {
    std::string method;
    std::string path;
    std::string version;
    std::map<std::string, std::string> headers;
    std::string body;
};

bool write_all(int fd, const char * data, size_t n) {
    while (n > 0) {
        const ssize_t w = ::send(fd, data, n, 0);
        if (w <= 0) return false;
        data += w;
        n -= (size_t) w;
    }
    return true;
}

bool write_str(int fd, const std::string & s) { return write_all(fd, s.data(), s.size()); }

std::string lower(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

bool read_request(int fd, HttpRequest & req) {
    std::string buf;
    char tmp[8192];
    size_t header_end = std::string::npos;
    while (buf.size() < 1024 * 1024) {
        const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t) n);
        header_end = buf.find("\r\n\r\n");
        if (header_end != std::string::npos) break;
    }
    if (header_end == std::string::npos) return false;
    std::istringstream hs(buf.substr(0, header_end));
    std::string line;
    if (!std::getline(hs, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        if (!(ls >> req.method >> req.path >> req.version)) return false;
    }
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const auto p = line.find(':');
        if (p == std::string::npos) continue;
        std::string k = lower(line.substr(0, p));
        size_t v = p + 1;
        while (v < line.size() && (line[v] == ' ' || line[v] == '\t')) ++v;
        req.headers[k] = line.substr(v);
    }
    size_t content_len = 0;
    auto it = req.headers.find("content-length");
    if (it != req.headers.end()) content_len = (size_t) std::strtoull(it->second.c_str(), nullptr, 10);
    if (content_len > 16 * 1024 * 1024) return false;
    req.body = buf.substr(header_end + 4);
    while (req.body.size() < content_len) {
        const ssize_t n = ::recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
        if (n <= 0) return false;
        req.body.append(tmp, (size_t) n);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

void send_json(int fd, int status, const Json & body) {
    const std::string s = body.dump();
    std::string head = "HTTP/1.1 " + std::to_string(status) + (status == 200 ? " OK" : " Error") + "\r\n";
    head += "Content-Type: application/json\r\n";
    head += "Content-Length: " + std::to_string(s.size()) + "\r\n";
    head += "Access-Control-Allow-Origin: *\r\n";
    head += "Connection: close\r\n\r\n";
    write_str(fd, head);
    write_str(fd, s);
}

void send_error(int fd, int status, const std::string & msg, const std::string & type = "invalid_request_error") {
    Json e;
    Json err;
    err.set("message", msg);
    err.set("type", type);
    e.set("error", err);
    send_json(fd, status, e);
}

std::string now_id(const char * prefix) {
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    return std::string(prefix) + std::to_string(ms);
}

int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::vector<std::string> parse_stop(const Json & v) {
    std::vector<std::string> out;
    if (v.is_string()) out.push_back(v.as_str());
    else if (v.is_array()) {
        for (const auto & x : v.array()) if (x.is_string()) out.push_back(x.as_str());
    }
    return out;
}

struct RequestParams {
    std::vector<ChatMessage> messages;
    ChatOptions chat;
    SamplingParams sp;
    std::string model;
};

RequestParams parse_chat_request(const Json & req, const ServerOptions & opts) {
    RequestParams rp;
    rp.model = req["model"].str_or(opts.model_alias);
    if (!req["messages"].is_array()) fail("messages must be an array");
    for (const auto & m : req["messages"].array()) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        cm.role = m["role"].str_or("user");
        cm.content = m["content"];
        if (m.has("reasoning_content")) cm.reasoning = m["reasoning_content"].str_or("");
        else if (m.has("reasoning")) cm.reasoning = m["reasoning"].str_or("");
        if (m.has("tool_calls")) cm.tool_calls = m["tool_calls"];
        if (m.has("tool_call_id")) cm.tool_call_id = m["tool_call_id"].str_or("");
        rp.messages.push_back(std::move(cm));
    }
    if (req.has("tools")) rp.chat.tools = req["tools"].array();
    rp.chat.reasoning_effort = req["reasoning_effort"].str_or("high");
    if (req.has("enable_thinking")) rp.chat.enable_thinking = req["enable_thinking"].as_bool(true);
    if (rp.chat.reasoning_effort == "off") rp.chat.enable_thinking = false;

    rp.sp.temperature = (float) req["temperature"].as_num(0.7);
    rp.sp.top_p = (float) req["top_p"].as_num(0.95);
    rp.sp.top_k = (int) req["top_k"].as_int(20);
    rp.sp.min_p = (float) req["min_p"].as_num(0.0);
    rp.sp.repeat_penalty = (float) req["repeat_penalty"].as_num(1.0);
    rp.sp.repeat_last_n = (int) req["repeat_last_n"].as_int(64);
    rp.sp.max_tokens = (int) req["max_tokens"].as_int(req["max_completion_tokens"].as_int(opts.default_max_tokens));
    if (rp.sp.max_tokens <= 0) rp.sp.max_tokens = opts.default_max_tokens;
    if (req.has("seed")) rp.sp.seed = (uint64_t) req["seed"].as_int(0);
    else rp.sp.seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count();
    rp.sp.stop = parse_stop(req["stop"]);
    return rp;
}

std::string sse_event(const Json & j) { return "data: " + j.dump() + "\n\n"; }

} // namespace

Server::~Server() { stop(); }

void Server::stop() {
    stopping_.store(true);
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void Server::run(Engine & engine, Model & model, const ServerOptions & opts) {
    engine_ = &engine;
    model_ = &model;
    opts_ = opts;
    stopping_.store(false);

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) fail(fmt("socket: %s", strerror(errno)));
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) opts.port);
    if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        fail("invalid host: " + opts.host);
    }
    if (::bind(listen_fd_, (sockaddr *) &addr, sizeof(addr)) != 0) {
        fail(fmt("bind %s:%d: %s", opts.host.c_str(), opts.port, strerror(errno)));
    }
    if (::listen(listen_fd_, 64) != 0) fail(fmt("listen: %s", strerror(errno)));
    std::fprintf(stdout, "qwen4-server listening on http://%s:%d (model=%s)\n",
                 opts.host.c_str(), opts.port, opts.model_alias.c_str());
    std::fflush(stdout);

    while (!stopping_.load()) {
        sockaddr_in peer{};
        socklen_t plen = sizeof(peer);
        const int fd = ::accept(listen_fd_, (sockaddr *) &peer, &plen);
        if (fd < 0) {
            if (stopping_.load()) break;
            continue;
        }
        int one2 = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one2, sizeof(one2));
        active_.fetch_add(1);
        std::thread([this, fd] {
            handle_client(fd);
            ::close(fd);
            active_.fetch_sub(1);
        }).detach();
    }
}

void Server::handle_client(int fd) {
    HttpRequest req;
    if (!read_request(fd, req)) return;
    std::string path = req.path;
    const auto q = path.find('?');
    if (q != std::string::npos) path.resize(q);

    try {
        if (req.method == "GET" && path == "/health") {
            Json j;
            j.set("status", "ok");
            j.set("model", opts_.model_alias);
            j.set("backend", engine_->backend_name());
            send_json(fd, 200, j);
            return;
        }
        if (req.method == "GET" && path == "/metrics") {
            Json j;
            j.set("active_requests", active_.load());
            j.set("model", opts_.model_alias);
            j.set("backend", engine_->backend_name());
            j.set("threads", engine_->n_threads());
            send_json(fd, 200, j);
            return;
        }
        if (req.method == "GET" && path == "/v1/models") {
            Json m;
            m.set("id", opts_.model_alias);
            m.set("object", "model");
            m.set("created", unix_now());
            m.set("owned_by", "local");
            Json arr;
            arr.push(m);
            Json j;
            j.set("object", "list");
            j.set("data", arr);
            send_json(fd, 200, j);
            return;
        }

        if (req.method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
            Json body;
            try {
                body = Json::parse(req.body);
            } catch (const std::exception & e) {
                send_error(fd, 400, std::string("bad JSON: ") + e.what());
                return;
            }
            const bool chat = path == "/v1/chat/completions";
            RequestParams rp;
            std::vector<int32_t> prompt_ids;
            std::string prompt_text;
            if (chat) {
                rp = parse_chat_request(body, opts_);
                prompt_text = render_chat(rp.messages, rp.chat);
                prompt_ids = model_->tokenizer().encode(prompt_text, true);
            } else {
                rp.model = body["model"].str_or(opts_.model_alias);
                if (body["prompt"].is_string()) prompt_text = body["prompt"].as_str();
                else if (body["prompt"].is_array() && body["prompt"].size() > 0) prompt_text = body["prompt"].at(0).as_str();
                else fail("prompt must be a string");
                prompt_ids = model_->tokenizer().encode(prompt_text, true);
                rp.sp.temperature = (float) body["temperature"].as_num(1.0);
                rp.sp.top_p = (float) body["top_p"].as_num(1.0);
                rp.sp.top_k = (int) body["top_k"].as_int(20);
                rp.sp.max_tokens = (int) body["max_tokens"].as_int(opts_.default_max_tokens);
                if (body.has("seed")) rp.sp.seed = (uint64_t) body["seed"].as_int(0);
                rp.sp.stop = parse_stop(body["stop"]);
            }

            if (prompt_ids.empty()) { send_error(fd, 400, "empty prompt"); return; }
            if ((int) prompt_ids.size() + rp.sp.max_tokens > engine_->options().ctx + 1) {
                send_error(fd, 400, fmt("prompt (%zu) + max_tokens (%d) exceeds context %d",
                                        prompt_ids.size(), rp.sp.max_tokens, engine_->options().ctx));
                return;
            }

            const bool stream = body["stream"].as_bool(false);
            const std::string id = now_id(chat ? "chatcmpl-" : "cmpl-");
            const int64_t created = unix_now();
            const bool thinking = chat && rp.chat.enable_thinking;

            std::mutex mu;
            std::lock_guard<std::mutex> lock(g_gen_mu);
            SeqState st = engine_->make_state(0);
            std::atomic<bool> cancelled{false};
            std::string full;
            bool in_think = thinking;
            bool sent_role = false;
            bool stream_ok = true;

            auto send_stream = [&](const Json & delta, const char * finish) {
                if (!stream || !stream_ok) return;
                Json choice;
                choice.set("index", 0);
                choice.set("delta", delta.is_null() ? Json(std::map<std::string, Json>{}) : delta);
                if (finish) choice.set("finish_reason", finish);
                else choice.set("finish_reason", Json());
                Json chunk;
                chunk.set("id", id);
                chunk.set("object", chat ? "chat.completion.chunk" : "text_completion");
                chunk.set("created", created);
                chunk.set("model", rp.model);
                Json arr;
                arr.push(choice);
                chunk.set("choices", arr);
                if (!write_str(fd, sse_event(chunk))) { stream_ok = false; cancelled.store(true); }
            };

            auto emit_delta = [&](const std::string & text, bool reasoning) {
                if (!stream) return;
                Json d;
                if (reasoning) d.set("reasoning_content", text);
                else d.set("content", text);
                send_stream(d, nullptr);
            };

            auto cb = [&](const TokenEvent & ev) {
                if (ev.final) return;
                if (!stream) { full += ev.text; return; }
                if (!sent_role) {
                    Json d;
                    d.set("role", "assistant");
                    send_stream(d, nullptr);
                    sent_role = true;
                }
                std::string text = ev.text;
                if (in_think) {
                    const auto p = text.find("</think>");
                    if (p != std::string::npos) {
                        const std::string r = text.substr(0, p);
                        if (!r.empty()) emit_delta(r, true);
                        const std::string c = text.substr(p + 8);
                        if (!c.empty()) emit_delta(c, false);
                        in_think = false;
                    } else {
                        emit_delta(text, true);
                    }
                } else {
                    emit_delta(text, false);
                }
                full += text;
            };

            if (stream) {
                std::string head = "HTTP/1.1 200 OK\r\n";
                head += "Content-Type: text/event-stream\r\n";
                head += "Cache-Control: no-cache\r\n";
                head += "Access-Control-Allow-Origin: *\r\n";
                head += "Connection: close\r\n\r\n";
                write_str(fd, head);
            }

            GenerateResult gr = generate(*engine_, st, prompt_ids, rp.sp, model_->tokenizer(), cb, &cancelled);
            engine_->free_state(st);

            std::string text = full;
            if (!stream && chat) text = full;
            Json tool_calls = parse_tool_calls(text);
            bool has_tools = tool_calls.is_array() && tool_calls.size() > 0;
            std::string finish = has_tools ? "tool_calls" : gr.finish_reason;
            if (stream) {
                if (has_tools) {
                    Json d;
                    d.set("tool_calls", tool_calls);
                    send_stream(d, nullptr);
                }
                send_stream(Json(), finish.c_str());
                write_str(fd, "data: [DONE]\n\n");
                return;
            }

            // Non-stream response. Split the (template-opened) think block.
            std::string reasoning, content;
            if (chat) {
                if (thinking) {
                    const auto p = text.find("</think>");
                    if (p == std::string::npos) {
                        reasoning = text;
                    } else {
                        reasoning = text.substr(0, p);
                        content = text.substr(p + 8);
                    }
                } else {
                    content = text;
                }
                // trim a leading whitespace-only content edge
                while (!content.empty() && (content.front() == '\n' || content.front() == ' ')) content.erase(content.begin());
            } else {
                content = text;
            }

            Json msg;
            msg.set("role", "assistant");
            if (has_tools) {
                // Keep any prose before the first tool call.
                const auto p = content.find("<tool_call>");
                if (p != std::string::npos) content = content.substr(0, p);
                msg.set("tool_calls", tool_calls);
            }
            msg.set("content", content);
            if (!reasoning.empty()) msg.set("reasoning_content", reasoning);

            Json choice;
            choice.set("index", 0);
            choice.set("message", msg);
            choice.set("finish_reason", finish);
            Json choices;
            choices.push(choice);
            Json usage;
            usage.set("prompt_tokens", (int64_t) prompt_ids.size());
            usage.set("completion_tokens", (int64_t) gr.tokens.size());
            usage.set("total_tokens", (int64_t) (prompt_ids.size() + gr.tokens.size()));
            Json resp;
            resp.set("id", id);
            resp.set("object", chat ? "chat.completion" : "text_completion");
            resp.set("created", created);
            resp.set("model", rp.model);
            resp.set("choices", choices);
            resp.set("usage", usage);
            if (!chat) {
                // completions schema uses `text`, not `message`
                Json c2;
                c2.set("text", content);
                c2.set("index", 0);
                c2.set("finish_reason", finish);
                Json ch2;
                ch2.push(c2);
                resp.set("choices", ch2);
            }
            send_json(fd, 200, resp);
            return;
        }

        send_error(fd, 404, "not found");
    } catch (const std::exception & e) {
        send_error(fd, 500, e.what(), "server_error");
    }
}

} // namespace qwen4
