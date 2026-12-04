BUILD ?= build
CXX = xcrun clang++

all: $(BUILD)/libqwen4-kernels.dylib $(BUILD)/matvec.metallib

$(BUILD):
	mkdir -p "$@"

$(BUILD)/libqwen4-kernels.dylib: plugin.mm ../../engine/include/qwen4/kernel_api.h | $(BUILD)
	$(CXX) -std=c++17 -O3 -fobjc-arc -dynamiclib -I../../engine/include plugin.mm -framework Foundation -framework Metal -o "$@"

$(BUILD)/matvec.air: matvec.metal | $(BUILD)
	xcrun -sdk macosx metal -c "$<" -o "$@"

$(BUILD)/matvec.metallib: $(BUILD)/matvec.air
	xcrun -sdk macosx metallib "$<" -o "$@"

.PHONY: all
