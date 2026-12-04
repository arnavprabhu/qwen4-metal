#include "qwen4/common.h"

#include <atomic>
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
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    const std::function<void(int64_t)> * fn = nullptr;
    int64_t n = 0;
    int64_t next = 0;
    int64_t remaining = 0;
    uint64_t generation = 0;
    bool stop = false;
};

ThreadPool::ThreadPool(int n_threads) {
    if (n_threads <= 0) {
        long hc = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (int) (hc > 1 ? hc - 1 : 1);
        // The M5 Pro is 6P+12E. Leaving one core for the HTTP/scheduler thread
        // is usually better than oversubscribing.
        if (n_threads > 16) n_threads = 16;
    }
    impl_ = new Impl();
    threads_.reserve((size_t) n_threads);
    for (int i = 0; i < n_threads; ++i) {
        threads_.emplace_back([this, i] {
            (void) i;
            uint64_t seen = 0;
            for (;;) {
                const std::function<void(int64_t)> * fn = nullptr;
                int64_t idx = -1;
                {
                    std::unique_lock<std::mutex> lk(impl_->mu);
                    impl_->cv_work.wait(lk, [&] {
                        return impl_->stop || impl_->generation != seen;
                    });
                    if (impl_->stop) return;
                    seen = impl_->generation;
                    fn = impl_->fn;
                }
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(impl_->mu);
                        if (impl_->generation != seen) break;
                        if (impl_->next >= impl_->n) break;
                        idx = impl_->next++;
                    }
                    (*fn)(idx);
                    {
                        std::unique_lock<std::mutex> lk(impl_->mu);
                        if (--impl_->remaining == 0) impl_->cv_done.notify_one();
                    }
                }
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
    {
        std::unique_lock<std::mutex> lk(impl_->mu);
        impl_->fn = &fn;
        impl_->n = n;
        impl_->next = 0;
        impl_->remaining = n;
        impl_->generation++;
    }
    impl_->cv_work.notify_all();
    // The calling thread participates; that keeps latency low for small n.
    for (;;) {
        int64_t idx = -1;
        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            if (impl_->next >= impl_->n) break;
            idx = impl_->next++;
        }
        fn(idx);
        {
            std::unique_lock<std::mutex> lk(impl_->mu);
            if (--impl_->remaining == 0) impl_->cv_done.notify_one();
        }
    }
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
