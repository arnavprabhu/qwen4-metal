#include "qwen4/common.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <fstream>

#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

namespace qwen4 {

struct ThreadPool::Impl {
    std::mutex submit;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    const std::function<void(int64_t)> * fn = nullptr;
    int64_t n = 0;
    int64_t next = 0;
    int64_t grain = 1;
    int64_t remaining = 0;
    uint64_t generation = 0;
    bool stop = false;

    void run(uint64_t job) {
        for (;;) {
            const std::function<void(int64_t)> * work;
            int64_t begin;
            int64_t end;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (generation != job || next >= n) return;
                work = fn;
                begin = next;
                end = begin + std::min(grain, n - begin);
                next = end;
            }
            for (int64_t i = begin; i < end; ++i) (*work)(i);
            {
                std::unique_lock<std::mutex> lk(mu);
                if (--remaining == 0) cv_done.notify_one();
            }
        }
    }
};

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads <= 0) {
        long hc = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (int) (hc > 1 ? hc - 1 : 1);
        // Leave capacity for the HTTP/scheduler thread.
        if (n_threads > 16) n_threads = 16;
    }
    impl_ = new Impl();
    threads_.reserve((size_t) n_threads);
    for (int i = 0; i < n_threads; ++i) {
        threads_.emplace_back([this, i] {
            (void) i;
            uint64_t seen = 0;
            for (;;) {
                {
                    std::unique_lock<std::mutex> lk(impl_->mu);
                    impl_->cv_work.wait(lk, [&] {
                        return impl_->stop || impl_->generation != seen;
                    });
                    if (impl_->stop) return;
                    seen = impl_->generation;
                }
                impl_->run(seen);
            }
        });
    }
}

ThreadPool::~ThreadPool() {
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->stop = true;
    }
    impl_->cv_work.notify_all();
    for (auto & t : threads_) t.join();
    delete impl_;
}

void ThreadPool::parallel_for(int64_t n, const std::function<void(int64_t)> & fn) {
    if (n <= 0) return;
    if (threads_.empty() || n == 1) {
        for (int64_t i = 0; i < n; ++i) fn(i);
        return;
    }
    // Keep the active callback and counters owned by one submitter at a time.
    std::lock_guard<std::mutex> submission(impl_->submit);
    uint64_t job;
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->fn = &fn;
        impl_->n = n;
        impl_->next = 0;
        // Keep several ranges available per worker while amortizing queue locks
        // over contiguous rows for matrix projections.
        const int64_t participants = int64_t(threads_.size()) + 1;
        impl_->grain = std::clamp(n / participants / 8, int64_t(1), int64_t(64));
        impl_->remaining = 1 + (n - 1) / impl_->grain;
        job = ++impl_->generation;
    }
    impl_->cv_work.notify_all();
    // The calling thread participates; that keeps latency low for small n.
    impl_->run(job);
    std::unique_lock<std::mutex> lk(impl_->mu);
    impl_->cv_done.wait(lk, [&] { return impl_->remaining == 0; });
    impl_->fn = nullptr;
}

std::string read_text_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open " + path);
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return s;
}

bool file_exists(const std::string & path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0;
}

int64_t file_size(const std::string & path) {
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return -1;
    return (int64_t) st.st_size;
}

std::string dirname_of(const std::string & path) {
    const auto p = path.find_last_of('/');
    return p == std::string::npos ? "." : path.substr(0, p);
}

std::string basename_of(const std::string & path) {
    const auto p = path.find_last_of('/');
    return p == std::string::npos ? path : path.substr(p + 1);
}

std::string join_path(const std::string & a, const std::string & b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    if (a.back() == '/') return a + b;
    return a + "/" + b;
}

std::string getenv_str(const char * name, const std::string & fallback) {
    const char * p = std::getenv(name);
    return p ? std::string(p) : fallback;
}

Stopwatch::Stopwatch() { reset(); }

void Stopwatch::reset() {
    t0_ = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count();
}

double Stopwatch::seconds() const {
    const uint64_t t1 = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count();
    return (double) (t1 - t0_) * 1e-9;
}

} // namespace qwen4
