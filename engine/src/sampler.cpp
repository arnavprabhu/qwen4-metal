#include "qwen4/sampler.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace qwen4 {

int32_t sample_token(std::vector<float> & logits, const SamplingParams & sp,
                     const std::vector<int32_t> & recent, std::mt19937_64 & rng) {
    const int n = (int) logits.size();
    if (n <= 0) fail("empty logits");

    // repetition penalty
    if (sp.repeat_penalty > 1.0f && !recent.empty()) {
        const int start = std::max(0, (int) recent.size() - std::max(1, sp.repeat_last_n));
        for (int i = start; i < (int) recent.size(); ++i) {
            const int32_t t = recent[(size_t) i];
            if (t < 0 || t >= n) continue;
            if (logits[(size_t) t] > 0) logits[(size_t) t] /= sp.repeat_penalty;
            else logits[(size_t) t] *= sp.repeat_penalty;
        }
    }

    if (sp.temperature <= 0.0f) {
        return (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    const float inv_t = 1.0f / sp.temperature;
    int k = sp.top_k > 0 ? std::min(sp.top_k, n) : n;
    std::vector<int32_t> idx((size_t) n);
    std::iota(idx.begin(), idx.end(), 0);
    if (k < n) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });
        idx.resize((size_t) k);
    }
    std::sort(idx.begin(), idx.end(),
              [&](int32_t a, int32_t b) { return logits[(size_t) a] > logits[(size_t) b]; });

    float maxl = logits[(size_t) idx[0]];
    double sum = 0.0;
    std::vector<float> probs((size_t) k);
    for (int i = 0; i < k; ++i) {
        probs[(size_t) i] = std::expf((logits[(size_t) idx[(size_t) i]] - maxl) * inv_t);
        sum += probs[(size_t) i];
    }
    for (int i = 0; i < k; ++i) probs[(size_t) i] = (float) (probs[(size_t) i] / sum);

    // min-p
    if (sp.min_p > 0.0f) {
        const float thresh = sp.min_p * probs[0];
        int keep = 0;
        while (keep < k && probs[(size_t) keep] >= thresh) ++keep;
        k = std::max(1, keep);
        probs.resize((size_t) k);
        double s = 0.0;
        for (float p : probs) s += p;
        for (float & p : probs) p = (float) (p / s);
    }

    // top-p
    if (sp.top_p < 1.0f) {
        double cum = 0.0;
        int keep = 0;
        while (keep < k && cum < sp.top_p) { cum += probs[(size_t) keep]; ++keep; }
        k = std::max(1, keep);
        probs.resize((size_t) k);
        double s = 0.0;
        for (float p : probs) s += p;
        for (float & p : probs) p = (float) (p / s);
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    const double r = dist(rng);
    double cum = 0.0;
    for (int i = 0; i < k; ++i) {
        cum += probs[(size_t) i];
        if (r <= cum) return idx[(size_t) i];
    }
    return idx[(size_t) (k - 1)];
}

} // namespace qwen4
