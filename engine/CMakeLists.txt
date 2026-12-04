cmake_minimum_required(VERSION 3.20)
project(qwen4_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_BUILD_TYPE Release CACHE STRING "")
set(CMAKE_OSX_DEPLOYMENT_TARGET "14.0" CACHE STRING "")

if(CMAKE_CXX_COMPILER_ID MATCHES "AppleClang|Clang")
  add_compile_options(-O3 -fno-math-errno -fno-trapping-math -Wall -Wextra -Wno-unused-parameter)
endif()

add_library(qwen4core STATIC
  src/common.cpp
  src/gguf.cpp
  src/quant.cpp
  src/tokenizer.cpp
  src/chat.cpp
  src/sampler.cpp
  src/model.cpp
  src/engine.cpp
  src/server.cpp
  src/json.cpp
  src/metal_plugin.cpp
  src/ggml_cpu_plugin.cpp
)

target_include_directories(qwen4core PUBLIC include)
target_link_libraries(qwen4core PUBLIC "-framework Accelerate" "-framework Foundation" "-licucore")

add_executable(qwen4-server src/main.cpp)
target_link_libraries(qwen4-server PRIVATE qwen4core)

add_executable(qwen4-inspect tools/inspect.cpp)
target_link_libraries(qwen4-inspect PRIVATE qwen4core)

add_executable(qwen4-forward-test tools/forward_test.cpp)
target_link_libraries(qwen4-forward-test PRIVATE qwen4core)

add_executable(qwen4-bench-matmul tools/bench_matmul.cpp)
target_link_libraries(qwen4-bench-matmul PRIVATE qwen4core)

option(QWEN4_BUILD_REF_TOOL "Build the libllama reference-logits oracle" OFF)
if(QWEN4_BUILD_REF_TOOL)
  add_executable(qwen4-ref-logits tools/ref_logits.cpp)
  target_include_directories(qwen4-ref-logits PRIVATE /opt/homebrew/opt/llama.cpp/include /opt/homebrew/opt/ggml/include)
  target_link_directories(qwen4-ref-logits PRIVATE /opt/homebrew/lib)
  target_link_libraries(qwen4-ref-logits PRIVATE llama ggml ggml-base)
  set_target_properties(qwen4-ref-logits PROPERTIES BUILD_RPATH "/opt/homebrew/lib")
endif()

if(APPLE)
  target_link_libraries(qwen4core PUBLIC "-framework Metal" "-framework MetalPerformanceShaders" "-ldl")
endif()

enable_testing()
add_executable(test_tokenizer tests/test_tokenizer.cpp)
target_link_libraries(test_tokenizer PRIVATE qwen4core)
add_test(NAME tokenizer COMMAND test_tokenizer)

add_executable(test_thread_pool tests/test_thread_pool.cpp)
target_link_libraries(test_thread_pool PRIVATE qwen4core)
add_test(NAME thread_pool COMMAND test_thread_pool)
