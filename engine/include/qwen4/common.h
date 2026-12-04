// Qwen4 engine - common utilities.
#pragma once

#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwen4 {

[[noreturn]] inline void fail(const std::string & msg) {
    throw std::runtime_error(msg);
}

inline std::string fmt(const char * f, ...) {
    va_list ap;
    va_start(ap, f);
    va_list ap2;
    va_copy(ap2, ap);
    const int n = std::vsnprintf(nullptr, 0, f, ap);
    va_end(ap);
    std::string s;
    if (n > 0) {
        s.resize((size_t) n);
        std::vsnprintf(s.data(), s.size() + 1, f, ap2);
    }
    va_end(ap2);
    return s;
}

inline uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1) / a * a;
}

// A tiny persistent thread pool used by the CPU reference kernels. GPU/Metal
// kernels are expected to own their own queues; this pool is only for fallback.
class ThreadPool {
public:
    explicit ThreadPool(int n_threads = 0);
    ~ThreadPool();

    ThreadPool(const ThreadPool &) = delete;
    ThreadPool & operator=(const ThreadPool &) = delete;

    int size() const { return (int) threads_.size(); }

    // Run fn(i) for i in [0, n). Blocks until all work is complete. The caller
    // must not call parallel_for recursively from a worker.
    void parallel_for(int64_t n, const std::function<void(int64_t)> & fn);

private:
    struct Impl;
    Impl * impl_ = nullptr;
    std::vector<std::thread> threads_;
};

std::string read_text_file(const std::string & path);
bool file_exists(const std::string & path);
int64_t file_size(const std::string & path);
std::string dirname_of(const std::string & path);
std::string basename_of(const std::string & path);
std::string join_path(const std::string & a, const std::string & b);
std::string getenv_str(const char * name, const std::string & fallback = "");

// Simple wall-clock timer.
class Stopwatch {
public:
    Stopwatch();
    double seconds() const;
    void reset();
private:
    uint64_t t0_ = 0;
};

} // namespace qwen4
