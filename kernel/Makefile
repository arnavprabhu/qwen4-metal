# Standalone build for the Qwen4 MoE decode kernels.
#   make            -> build/moe_decode.metallib
#   make test       -> build/test_moe_decode (run `make run-test`)
#   make run-test   -> synthetic numerical test (Metal init only, one tiny dispatch)
#   make bench      -> build/bench_moe_decode
#   make clean

METAL    = xcrun -sdk macosx metal
METALLIB = xcrun -sdk macosx metallib
CXX      = clang++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter -Isrc
MMFLAGS  = -std=c++17 -O2 -fno-objc-arc -Wall -Wextra -Wno-unused-parameter -Isrc
FRAMEWORKS = -framework Metal -framework Foundation

BUILD = build

all: $(BUILD)/moe_decode.metallib

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/moe_decode.air: src/moe_decode.metal | $(BUILD)
	$(METAL) -c $< -o $@

$(BUILD)/moe_decode.metallib: $(BUILD)/moe_decode.air
	$(METALLIB) $< -o $@

$(BUILD)/cpu_reference.o: src/cpu_reference.cpp src/cpu_reference.h | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/moe_decode.o: src/moe_decode.mm src/moe_decode.h | $(BUILD)
	$(CXX) $(MMFLAGS) -c $< -o $@

$(BUILD)/test_moe_decode: tests/test_moe_decode.mm $(BUILD)/moe_decode.o $(BUILD)/cpu_reference.o $(BUILD)/moe_decode.metallib
	$(CXX) $(MMFLAGS) $< $(BUILD)/moe_decode.o $(BUILD)/cpu_reference.o $(FRAMEWORKS) -o $@

$(BUILD)/bench_moe_decode: tests/bench_moe_decode.mm $(BUILD)/moe_decode.o $(BUILD)/moe_decode.metallib
	$(CXX) $(MMFLAGS) $< $(BUILD)/moe_decode.o $(FRAMEWORKS) -o $@

# Requires a llama.cpp checkout with integration/llama-moe-decode.patch applied.
#   make test-ggml-op LLAMA_SRC=/path/to/llama.cpp LLAMA_BUILD=/path/to/llama.cpp/build
LLAMA_SRC   ?=
LLAMA_BUILD ?= $(LLAMA_SRC)/build
$(BUILD)/test_ggml_op: tests/test_ggml_op.cpp $(BUILD)/cpu_reference.o
	@test -n "$(LLAMA_SRC)" || (echo "set LLAMA_SRC=/path/to/patched/llama.cpp"; exit 1)
	$(CXX) $(CXXFLAGS) -I$(LLAMA_SRC)/ggml/include $< $(BUILD)/cpu_reference.o \
	    -L$(LLAMA_BUILD)/bin -lggml -lggml-cpu -lggml-base \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin -o $@

test-ggml-op: $(BUILD)/test_ggml_op
	./$(BUILD)/test_ggml_op --data testdata

$(BUILD)/simulate_lanes: tests/simulate_lanes.cpp $(BUILD)/cpu_reference.o
	$(CXX) $(CXXFLAGS) $< $(BUILD)/cpu_reference.o -o $@

test: $(BUILD)/test_moe_decode

sim-test: $(BUILD)/simulate_lanes
	./$(BUILD)/simulate_lanes

bench: $(BUILD)/bench_moe_decode

run-test: $(BUILD)/test_moe_decode
	./$(BUILD)/test_moe_decode

clean:
	rm -rf $(BUILD)

.PHONY: all test bench run-test test-ggml-op clean
