#include "qwen4/common.h"

#include <array>
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>

bool check_pool(qwen4::ThreadPool & pool) {
    constexpr std::array counts{0, 1, 2, 79, 145, 511, 8191, 248320};
    for (int cycle = 0; cycle < 12; ++cycle) {
        for (const int count : counts) {
            std::vector<std::atomic<int>> seen(count);
            std::atomic<bool> bad_index = false;
            pool.parallel_for(count, [&](int64_t i) {
                if (i < 0 || i >= count) {
                    bad_index = true;
                    return;
                }
                seen[i].fetch_add(1, std::memory_order_relaxed);
            });
            if (bad_index) return false;
            for (int i = 0; i < count; ++i) {
                if (seen[i].load(std::memory_order_relaxed) != 1) {
                    std::fprintf(stderr, "Iteration %d of %d was skipped or repeated\n", i, count);
                    return false;
                }
            }
        }
    }
    return true;
}

int main() {
    qwen4::ThreadPool pool(8);
    bool worker_ok = false;
    std::thread submitter([&] { worker_ok = check_pool(pool); });
    const bool caller_ok = check_pool(pool);
    submitter.join();
    return worker_ok && caller_ok ? 0 : 1;
}
