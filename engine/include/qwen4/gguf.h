// Minimal, strict GGUF v3 reader used by the Qwen4 engine.
//
// We deliberately do not use libllama's loader: the engine owns split-shard
// mapping, mmap lifetime and tensor addressing. Only the on-disk format is
// shared with the GGUF ecosystem.
#pragma once

#include "qwen4/common.h"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

enum class GgufType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GgufValue {
    GgufType type = GgufType::UINT32;
    bool b = false;
    int64_t i = 0;
    double f = 0.0;
    std::string s;
    std::vector<GgufValue> arr;

    bool is_array() const { return type == GgufType::ARRAY; }
    size_t size() const { return arr.size(); }
    int64_t as_i64() const;
    double as_f64() const;
    bool as_bool() const;
    const std::string & as_str() const;
    std::vector<int64_t> as_i64_vec() const;
    std::vector<std::string> as_str_vec() const;
};

struct TensorInfo {
    std::string name;
    uint32_t type = 0;      // ggml_type
    uint32_t n_dims = 0;
    uint64_t ne[4] = {1, 1, 1, 1};
    uint64_t offset = 0;    // relative to the shard's data section
    int shard = -1;
    const uint8_t * data = nullptr; // resolved base + data_start + offset
};

class GgufShard {
public:
    GgufShard() = default;
    ~GgufShard();
    GgufShard(const GgufShard &) = delete;
    GgufShard & operator=(const GgufShard &) = delete;

    void open(const std::string & path);
    void close();

    const std::string & path() const { return path_; }
    uint64_t data_start() const { return data_start_; }
    const std::map<std::string, GgufValue> & metadata() const { return meta_; }
    const std::vector<TensorInfo> & tensors() const { return tensors_; }
    std::vector<TensorInfo> & tensors_mut() { return tensors_; }

private:
    std::string path_;
    int fd_ = -1;
    uint8_t * map_ = nullptr;
    size_t map_size_ = 0;
    uint64_t data_start_ = 0;
    std::map<std::string, GgufValue> meta_;
    std::vector<TensorInfo> tensors_;
};

// A split GGUF model. TensorInfo::data is resolved into mmap'd memory.
class GgufModel {
public:
    GgufModel() = default;
    ~GgufModel() = default;

    void open(const std::vector<std::string> & shard_paths);
    void close();

    const std::map<std::string, GgufValue> & metadata() const;
    const GgufValue * get(const std::string & key) const;
    const TensorInfo * find(const std::string & name) const;
    const TensorInfo & require(const std::string & name) const;

    const std::vector<std::unique_ptr<GgufShard>> & shards() const { return shards_; }
    const std::vector<TensorInfo *> & tensors() const { return tensors_; }
    size_t n_tensors() const { return tensors_.size(); }
    const std::string & primary_path() const { return primary_path_; }

    void print_summary(FILE * out = stdout) const;

private:
    std::vector<std::unique_ptr<GgufShard>> shards_;
    std::vector<TensorInfo *> tensors_;
    std::map<std::string, TensorInfo *> by_name_;
    std::string primary_path_;
};

// Resolve a user-supplied path (directory, first shard, or a .gguf) to the set
// of model shards, excluding mmproj / MTP side files.
std::vector<std::string> resolve_model_shards(const std::string & path);

const char * ggml_type_name(uint32_t type);
uint64_t ggml_type_block_size(uint32_t type);
uint64_t ggml_type_block_bytes(uint32_t type);
uint64_t tensor_row_bytes(uint32_t type, uint64_t n);
uint64_t tensor_nbytes(const TensorInfo & t);

} // namespace qwen4
