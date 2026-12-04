// Qwen4 (GPT-2 byte-level BPE) tokenizer, implemented from the GGUF vocab
// and the `qwen4` pre-tokenizer rules. No llama.cpp tokenizer code is used.
#pragma once

#include "qwen4/gguf.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

class Tokenizer {
public:
    Tokenizer() = default;

    void load(const GgufModel & model);

    // Encode raw UTF-8 text. If parse_special, known control/user-defined
    // tokens embedded in the text become their exact ids (chat markers).
    std::vector<int32_t> encode(const std::string & text, bool parse_special = true) const;

    // Decode ids back to UTF-8. Special tokens are emitted verbatim.
    std::string decode(const std::vector<int32_t> & ids, bool skip_special = false) const;

    int32_t id_of(const std::string & piece) const;
    bool has_piece(const std::string & piece) const;
    const std::string & piece(int32_t id) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t pad_id() const { return pad_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t n_vocab() const { return (int32_t) tokens_.size(); }
    const std::string & chat_template() const { return chat_template_; }
    const std::string & pre_type() const { return pre_type_; }

    // Diagnostics: number of special tokens and a short description.
    size_t n_special() const { return specials_.size(); }
    std::string describe() const;

private:
    struct Special {
        std::string text;
        int32_t id;
    };

    std::vector<std::string> tokens_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<Special> specials_; // sorted longest-first
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
    int32_t eos_id_ = -1;
    int32_t pad_id_ = -1;
    int32_t bos_id_ = -1;
    std::string chat_template_;
    std::string pre_type_;
    uint32_t byte_to_cp_[256] = {};

    void build_byte_maps();
    std::string bytes_to_unicode(const std::string & raw) const;
    std::string unicode_to_bytes(const std::string & mapped) const;
    void pre_tokenize(const std::string & text, std::vector<std::string> & out) const;
    std::vector<int32_t> bpe(const std::string & pretoken) const;
};

} // namespace qwen4
