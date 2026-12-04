#include "qwen4/gguf.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

namespace qwen4 {

int64_t GgufValue::as_i64() const {
    switch (type) {
        case GgufType::UINT8:
        case GgufType::INT8:
        case GgufType::UINT16:
        case GgufType::INT16:
        case GgufType::UINT32:
        case GgufType::INT32:
        case GgufType::UINT64:
        case GgufType::INT64:
        case GgufType::BOOL: return i;
        case GgufType::FLOAT32:
        case GgufType::FLOAT64: return (int64_t) f;
        default: fail("GGUF value is not an integer");
    }
}

double GgufValue::as_f64() const {
    switch (type) {
        case GgufType::FLOAT32:
        case GgufType::FLOAT64: return f;
        case GgufType::UINT8:
        case GgufType::INT8:
        case GgufType::UINT16:
        case GgufType::INT16:
        case GgufType::UINT32:
        case GgufType::INT32:
        case GgufType::UINT64:
        case GgufType::INT64: return (double) i;
        default: fail("GGUF value is not numeric");
    }
}

bool GgufValue::as_bool() const {
    if (type == GgufType::BOOL) return b;
    return as_i64() != 0;
}

const std::string & GgufValue::as_str() const {
    if (type != GgufType::STRING) fail("GGUF value is not a string");
    return s;
}

std::vector<int64_t> GgufValue::as_i64_vec() const {
    if (type != GgufType::ARRAY) fail("GGUF value is not an array");
    std::vector<int64_t> out;
    out.reserve(arr.size());
    for (const auto & v : arr) out.push_back(v.as_i64());
    return out;
}

std::vector<std::string> GgufValue::as_str_vec() const {
    if (type != GgufType::ARRAY) fail("GGUF value is not an array");
    std::vector<std::string> out;
    out.reserve(arr.size());
    for (const auto & v : arr) out.push_back(v.as_str());
    return out;
}

const char * ggml_type_name(uint32_t type) {
    switch (type) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 9:  return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        case 31: return "Q4_0_4_4";
        case 32: return "Q4_0_4_8";
        case 33: return "Q4_0_8_8";
        case 34: return "TQ1_0";
        case 35: return "TQ2_0";
        default: return "?";
    }
}

uint64_t ggml_type_block_size(uint32_t type) {
    switch (type) {
        case 0: case 1: case 30: return 1;
        case 2: case 3: case 6: case 7: case 8: case 9: case 20: return 32;
        case 10: case 11: case 12: case 13: case 14: case 15: return 256;
        case 16: case 17: case 18: case 19: case 21: case 22: case 23: case 29: return 256;
        default: fail(fmt("unsupported ggml type %u (%s)", type, ggml_type_name(type)));
    }
}

uint64_t ggml_type_block_bytes(uint32_t type) {
    switch (type) {
        case 0:  return 4;   // F32
        case 1:  return 2;   // F16
        case 30: return 2;   // BF16
        case 8:  return 34;  // Q8_0: f16 d + 32 q
        case 12: return 144; // Q4_K: d,dmin,12 scales,128 qs
        case 13: return 176; // Q5_K: d,dmin,12 scales,32 qh,128 qs
        case 14: return 210; // Q6_K: 128 ql,64 qh,16 scales,f16 d
        case 20: return 18;  // IQ4_NL: f16 d + 16 qs
        default: fail(fmt("unsupported ggml type %u (%s)", type, ggml_type_name(type)));
    }
}

uint64_t tensor_row_bytes(uint32_t type, uint64_t n) {
    const uint64_t bs = ggml_type_block_size(type);
    if (n % bs != 0) fail(fmt("row of %" PRIu64 " is not a multiple of block size %" PRIu64, n, bs));
    return (n / bs) * ggml_type_block_bytes(type);
}

uint64_t tensor_nbytes(const TensorInfo & t) {
    uint64_t n = 1;
    for (uint32_t i = 0; i < t.n_dims; ++i) n *= t.ne[i];
    return n / ggml_type_block_size(t.type) * ggml_type_block_bytes(t.type);
}

namespace {

struct Reader {
    const uint8_t * p = nullptr;
    const uint8_t * end = nullptr;

    void need(size_t n) const {
        if (p + n > end) fail("truncated GGUF header");
    }
    template <typename T>
    T rd() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string rstr() {
        const uint64_t n = rd<uint64_t>();
        need((size_t) n);
        std::string s((const char *) p, (size_t) n);
        p += n;
        return s;
    }
};

GgufValue read_value(Reader & r, GgufType type, int depth = 0) {
    if (depth > 8) fail("GGUF metadata nesting too deep");
    GgufValue v;
    v.type = type;
    switch (type) {
        case GgufType::UINT8:  v.i = r.rd<uint8_t>(); break;
        case GgufType::INT8:   v.i = r.rd<int8_t>(); break;
        case GgufType::UINT16: v.i = r.rd<uint16_t>(); break;
        case GgufType::INT16:  v.i = r.rd<int16_t>(); break;
        case GgufType::UINT32: v.i = r.rd<uint32_t>(); break;
        case GgufType::INT32:  v.i = r.rd<int32_t>(); break;
        case GgufType::UINT64: v.i = (int64_t) r.rd<uint64_t>(); break;
        case GgufType::INT64:  v.i = r.rd<int64_t>(); break;
        case GgufType::FLOAT32: v.f = r.rd<float>(); break;
        case GgufType::FLOAT64: v.f = r.rd<double>(); break;
        case GgufType::BOOL:   v.b = r.rd<uint8_t>() != 0; v.i = v.b; break;
        case GgufType::STRING: v.s = r.rstr(); break;
        case GgufType::ARRAY: {
            const GgufType at = (GgufType) r.rd<uint32_t>();
            const uint64_t n = r.rd<uint64_t>();
            if (n > 100000000ull) fail("implausible GGUF array length");
            v.arr.reserve((size_t) n);
            for (uint64_t i = 0; i < n; ++i) v.arr.push_back(read_value(r, at, depth + 1));
            break;
        }
        default: fail(fmt("unknown GGUF value type %u", (unsigned) type));
    }
    return v;
}

} // namespace

void GgufShard::open(const std::string & path) {
    close();
    path_ = path;
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) fail(fmt("open %s: %s", path.c_str(), strerror(errno)));
    struct stat st;
    if (fstat(fd_, &st) != 0) fail(fmt("stat %s: %s", path.c_str(), strerror(errno)));
    map_size_ = (size_t) st.st_size;
    map_ = (uint8_t *) ::mmap(nullptr, map_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (map_ == MAP_FAILED) fail(fmt("mmap %s: %s", path.c_str(), strerror(errno)));
    // Split GGUFs benefit from readahead only at load; the PLE table is random
    // access, so keep the default for now and let the OS decide.

    Reader r{map_, map_ + map_size_};
    const uint32_t magic = r.rd<uint32_t>();
    if (magic != 0x46554747u) fail("not a GGUF file: " + path);
    const uint32_t version = r.rd<uint32_t>();
    if (version != 3) fail(fmt("unsupported GGUF version %u (need 3)", version));
    const uint64_t n_tensors = r.rd<uint64_t>();
    const uint64_t n_kv = r.rd<uint64_t>();
    if (n_tensors > 1000000 || n_kv > 1000000) fail("implausible GGUF header counts");

    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = r.rstr();
        const GgufType t = (GgufType) r.rd<uint32_t>();
        meta_.emplace(key, read_value(r, t));
    }

    uint32_t alignment = 32;
    auto it = meta_.find("general.alignment");
    if (it != meta_.end()) alignment = (uint32_t) it->second.as_i64();

    tensors_.reserve((size_t) n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        t.name = r.rstr();
        t.n_dims = r.rd<uint32_t>();
        if (t.n_dims < 1 || t.n_dims > 4) fail("bad tensor n_dims for " + t.name);
        for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = r.rd<uint64_t>();
        t.type = r.rd<uint32_t>();
        t.offset = r.rd<uint64_t>();
        t.shard = -1;
        tensors_.push_back(std::move(t));
    }

    const uint64_t header_end = (uint64_t) (r.p - map_);
    data_start_ = align_up(header_end, alignment);
    if (data_start_ > map_size_) fail("GGUF data section past end of file");
    for (auto & t : tensors_) {
        if (t.offset + tensor_nbytes(t) > map_size_ - data_start_) {
            fail(fmt("tensor %s size/offset exceeds shard %s (%" PRIu64 " + %" PRIu64 " > %" PRIu64 ")",
                     t.name.c_str(), path.c_str(), t.offset, tensor_nbytes(t), map_size_ - data_start_));
        }
        t.data = map_ + data_start_ + t.offset;
    }
}

void GgufShard::close() {
    if (map_) { ::munmap(map_, map_size_); map_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
    map_size_ = 0;
    data_start_ = 0;
    tensors_.clear();
    meta_.clear();
}

GgufShard::~GgufShard() { close(); }

void GgufModel::open(const std::vector<std::string> & shard_paths) {
    if (shard_paths.empty()) fail("no GGUF shards supplied");
    shards_.clear();
    tensors_.clear();
    by_name_.clear();
    for (const auto & p : shard_paths) {
        auto s = std::make_unique<GgufShard>();
        s->open(p);
        shards_.push_back(std::move(s));
    }
    primary_path_ = shard_paths.front();
    for (size_t si = 0; si < shards_.size(); ++si) {
        for (auto & t : shards_[si]->tensors_mut()) {
            t.shard = (int) si;
            auto it = by_name_.find(t.name);
            if (it != by_name_.end()) fail("duplicate tensor across shards: " + t.name);
            TensorInfo * ptr = &t;
            by_name_.emplace(t.name, ptr);
            tensors_.push_back(ptr);
        }
    }
}

void GgufModel::close() {
    shards_.clear();
    tensors_.clear();
    by_name_.clear();
    primary_path_.clear();
}

const std::map<std::string, GgufValue> & GgufModel::metadata() const {
    return shards_.front()->metadata();
}

const GgufValue * GgufModel::get(const std::string & key) const {
    for (const auto & s : shards_) {
        auto it = s->metadata().find(key);
        if (it != s->metadata().end()) return &it->second;
    }
    return nullptr;
}

const TensorInfo * GgufModel::find(const std::string & name) const {
    auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
}

const TensorInfo & GgufModel::require(const std::string & name) const {
    const auto * t = find(name);
    if (!t) fail("missing tensor: " + name);
    return *t;
}

void GgufModel::print_summary(FILE * out) const {
    std::fprintf(out, "GGUF: %s\n", primary_path_.c_str());
    std::fprintf(out, "  shards: %zu, tensors: %zu\n", shards_.size(), tensors_.size());
    for (const auto & s : shards_) {
        std::fprintf(out, "  - %s (%" PRIu64 " tensors, %.2f GiB)\n",
                     basename_of(s->path()).c_str(), (uint64_t) s->tensors().size(),
                     (double) file_size(s->path()) / (1024.0 * 1024.0 * 1024.0));
    }
    for (const char * key : {"general.architecture", "general.name", "general.size_label",
                             "qwen4exp.block_count", "qwen4exp.context_length",
                             "qwen4exp.embedding_length", "qwen4exp.expert_count",
                             "qwen4exp.expert_used_count"}) {
        if (const auto * v = get(key)) {
            if (v->type == GgufType::STRING) std::fprintf(out, "  %s = %s\n", key, v->s.c_str());
            else std::fprintf(out, "  %s = %" PRId64 "\n", key, v->as_i64());
        }
    }
}

std::vector<std::string> resolve_model_shards(const std::string & path) {
    std::vector<std::string> out;
    struct stat st;
    if (stat(path.c_str(), &st) != 0) fail("model path does not exist: " + path);
    if (S_ISDIR(st.st_mode)) {
        DIR * d = opendir(path.c_str());
        if (!d) fail("opendir " + path);
        std::vector<std::string> names;
        struct dirent * e;
        while ((e = readdir(d)) != nullptr) {
            std::string n = e->d_name;
            if (n.size() < 5 || n.substr(n.size() - 5) != ".gguf") continue;
            if (n.find("mmproj") != std::string::npos) continue;
            if (n.find("-mtp-") != std::string::npos) continue;
            if (n.find("MTP/") != std::string::npos) continue;
            names.push_back(n);
        }
        closedir(d);
        std::sort(names.begin(), names.end());
        if (names.empty()) fail("no .gguf model files in " + path);
        for (const auto & n : names) out.push_back(join_path(path, n));
        return out;
    }
    // A single shard: derive the split siblings from `-0000X-of-0000N`.
    const std::string base = basename_of(path);
    const std::string dir = dirname_of(path);
    auto pos = base.find("-of-");
    if (pos == std::string::npos) {
        out.push_back(path);
        return out;
    }
    // Find the numeric prefix immediately before "-of-".
    size_t a = pos;
    while (a > 0 && std::isdigit((unsigned char) base[a - 1])) --a;
    const std::string digits = base.substr(a, pos - a);
    const int width = (int) digits.size();
    // suffix after the count, e.g. ".gguf"
    size_t b = pos + 4;
    while (b < base.size() && std::isdigit((unsigned char) base[b])) ++b;
    const std::string tail = base.substr(b);
    const std::string prefix = base.substr(0, a);
    const int count = std::atoi(base.substr(pos + 4, b - pos - 4).c_str());
    for (int i = 1; i <= count; ++i) {
        char num[32];
        std::snprintf(num, sizeof(num), "%0*d", width, i);
        out.push_back(join_path(dir, prefix + num + "-of-" + base.substr(pos + 4, b - pos - 4) + tail));
    }
    return out;
}

} // namespace qwen4
