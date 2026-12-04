#pragma once

#include "qwen4/engine.h"
#include "qwen4/model.h"

#include <atomic>
#include <string>

namespace qwen4 {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8080;
    std::string model_alias = "qwen4-35b-a3b";
    int default_max_tokens = 512;
    bool verbose = false;
};

class Server {
public:
    Server() = default;
    ~Server();

    // Blocks until stop() is called.
    void run(Engine & engine, Model & model, const ServerOptions & opts);
    void stop();

private:
    Engine * engine_ = nullptr;
    Model * model_ = nullptr;
    ServerOptions opts_;
    int listen_fd_ = -1;
    std::atomic<bool> stopping_{false};
    std::atomic<int> active_{0};

    void handle_client(int fd);
};

} // namespace qwen4
