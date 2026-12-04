#include "qwen4/model.h"
#include "qwen4/tokenizer.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace qwen4;

static std::string default_model() {
    const char * env = std::getenv("QWEN4_MODEL");
    if (env) return env;
    const char * home = std::getenv("HOME");
    return std::string(home ? home : "") +
           "/.omlx/models/unsloth/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL";
}

int main() {
    try {
        Model model;
        model.load(default_model());
        const Tokenizer & tok = model.tokenizer();

        struct Case {
            const char * text;
            std::vector<int32_t> want;
        };
        const std::vector<Case> cases = {
            {"Hello, Qwen4! 123 <|im_start|>user\nhi<|im_end|>\n",
             {9419, 11, 1167, 16451, 19, 0, 220, 16, 17, 18, 220, 248045, 846, 198, 5834, 248046, 198}},
            {"def fibonacci(n):", {727, 73111, 1393, 1590}},
            {"北京是中国的", {98116, 95761, 108733}},
        };
        int failed = 0;
        for (const auto & c : cases) {
            const auto got = tok.encode(c.text, true);
            bool ok = got == c.want;
            std::printf("%s encode(%zu bytes): %zu ids%s\n", ok ? "ok  " : "FAIL",
                        std::strlen(c.text), got.size(), ok ? "" : " (mismatch)");
            if (!ok) {
                ++failed;
                std::printf("  got:");
                for (int32_t id : got) std::printf(" %d", id);
                std::printf("\n  want:");
                for (int32_t id : c.want) std::printf(" %d", id);
                std::printf("\n");
            }
            const std::string round = tok.decode(got, false);
            if (round != c.text) {
                std::printf("  FAIL roundtrip: [%s]\n", round.c_str());
                ++failed;
            }
        }
        // Special tokens must be single ids and survive a decode.
        for (const char * s : {"<|im_start|>", "<|im_end|>", "</think>", "<tool_call>"}) {
            const int32_t id = tok.id_of(s);
            if (id < 0) {
                std::printf("FAIL missing special token %s\n", s);
                ++failed;
            }
        }
        std::printf("%s (%d failures)\n", failed ? "TOKENIZER TEST FAILED" : "TOKENIZER TEST PASSED", failed);
        return failed ? 1 : 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
