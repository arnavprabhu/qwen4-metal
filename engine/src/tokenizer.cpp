#include "qwen4/tokenizer.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cctype>
#include <unordered_set>
#include <unicode/uchar.h>

namespace qwen4 {

namespace {

struct Utf8Cp {
    uint32_t cp;
    int len;
};

Utf8Cp decode_utf8(const std::string & s, size_t i) {
    const unsigned char c = (unsigned char) s[i];
    if (c < 0x80) return {c, 1};
    if ((c & 0xe0) == 0xc0 && i + 1 < s.size()) {
        return {((uint32_t) (c & 0x1f) << 6) | ((unsigned char) s[i + 1] & 0x3f), 2};
    }
    if ((c & 0xf0) == 0xe0 && i + 2 < s.size()) {
        return {((uint32_t) (c & 0x0f) << 12) | (((unsigned char) s[i + 1] & 0x3f) << 6) |
                    ((unsigned char) s[i + 2] & 0x3f), 3};
    }
    if ((c & 0xf8) == 0xf0 && i + 3 < s.size()) {
        return {((uint32_t) (c & 0x07) << 18) | (((unsigned char) s[i + 1] & 0x3f) << 12) |
                    (((unsigned char) s[i + 2] & 0x3f) << 6) | ((unsigned char) s[i + 3] & 0x3f), 4};
    }
    return {c, 1}; // invalid byte: treat as Latin-1
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back((char) cp);
    } else if (cp < 0x800) {
        out.push_back((char) (0xc0 | (cp >> 6)));
        out.push_back((char) (0x80 | (cp & 0x3f)));
    } else if (cp < 0x10000) {
        out.push_back((char) (0xe0 | (cp >> 12)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
        out.push_back((char) (0x80 | (cp & 0x3f)));
    } else {
        out.push_back((char) (0xf0 | (cp >> 18)));
        out.push_back((char) (0x80 | ((cp >> 12) & 0x3f)));
        out.push_back((char) (0x80 | ((cp >> 6) & 0x3f)));
        out.push_back((char) (0x80 | (cp & 0x3f)));
    }
}

bool cp_is_letter(uint32_t cp) {
    switch (u_charType((UChar32) cp)) {
        case U_UPPERCASE_LETTER:
        case U_LOWERCASE_LETTER:
        case U_TITLECASE_LETTER:
        case U_MODIFIER_LETTER:
        case U_OTHER_LETTER: return true;
        default: return false;
    }
}

bool cp_is_mark(uint32_t cp) {
    switch (u_charType((UChar32) cp)) {
        case U_NON_SPACING_MARK:
        case U_ENCLOSING_MARK:
        case U_COMBINING_SPACING_MARK: return true;
        default: return false;
    }
}

bool cp_is_number(uint32_t cp) {
    switch (u_charType((UChar32) cp)) {
        case U_DECIMAL_DIGIT_NUMBER:
        case U_LETTER_NUMBER:
        case U_OTHER_NUMBER: return true;
        default: return false;
    }
}

bool cp_is_space(uint32_t cp) {
    if (cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\f' || cp == '\v') return true;
    switch (u_charType((UChar32) cp)) {
        case U_SPACE_SEPARATOR:
        case U_LINE_SEPARATOR:
        case U_PARAGRAPH_SEPARATOR: return true;
        default: return false;
    }
}

bool cp_is_newline(uint32_t cp) { return cp == '\r' || cp == '\n'; }

int ascii_lower(int c) { return (c >= 'A' && c <= 'Z') ? c + 32 : c; }

bool contraction_at(const std::string & s, size_t i, int & len) {
    if (i >= s.size() || s[i] != '\'') return false;
    auto at = [&](size_t k) -> int {
        return k < s.size() ? ascii_lower((unsigned char) s[k]) : -1;
    };
    const int a = at(i + 1);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') { len = 2; return true; }
    if (a == 'r' && at(i + 2) == 'e') { len = 3; return true; }
    if (a == 'v' && at(i + 2) == 'e') { len = 3; return true; }
    if (a == 'l' && at(i + 2) == 'l') { len = 3; return true; }
    return false;
}

} // namespace

void Tokenizer::build_byte_maps() {
    std::array<bool, 256> bs{};
    for (int b = 33; b <= 126; ++b) bs[b] = true;
    for (int b = 161; b <= 172; ++b) bs[b] = true;
    for (int b = 174; b <= 255; ++b) bs[b] = true;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp;
        if (bs[b]) {
            cp = (uint32_t) b;
        } else {
            cp = 256 + (uint32_t) n++;
        }
        unicode_to_byte_[cp] = (uint8_t) b;
        byte_to_cp_[b] = cp;
    }
}

void Tokenizer::load(const GgufModel & model) {
    const auto & md = model.metadata();
    auto req = [&](const char * key) -> const GgufValue & {
        auto it = md.find(key);
        if (it == md.end()) fail(std::string("tokenizer metadata missing: ") + key);
        return it->second;
    };

    tokens_ = req("tokenizer.ggml.tokens").as_str_vec();
    const auto type_vals = req("tokenizer.ggml.token_type").as_i64_vec();
    types_.resize(type_vals.size());
    for (size_t i = 0; i < type_vals.size(); ++i) types_[i] = (int32_t) type_vals[i];
    if (types_.size() != tokens_.size()) fail("token_type/tokens length mismatch");
    auto mit = md.find("tokenizer.ggml.merges");
    if (mit != md.end()) {
        const auto merges = mit->second.as_str_vec();
        merge_rank_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            const std::string & m = merges[i];
            const auto sp = m.find(' ');
            if (sp == std::string::npos) continue;
            std::string key = m.substr(0, sp);
            key.push_back('\x01');
            key += m.substr(sp + 1);
            merge_rank_.emplace(std::move(key), (int32_t) i);
        }
    }
    pre_type_ = md.count("tokenizer.ggml.pre") ? md.at("tokenizer.ggml.pre").as_str() : "qwen4";
    if (md.count("tokenizer.chat_template")) chat_template_ = md.at("tokenizer.chat_template").as_str();

    token_to_id_.reserve(tokens_.size() * 2);
    for (size_t i = 0; i < tokens_.size(); ++i) {
        token_to_id_.emplace(tokens_[i], (int32_t) i);
    }

    auto get_id = [&](const char * key, int32_t fallback) -> int32_t {
        auto it = md.find(key);
        return it == md.end() ? fallback : (int32_t) it->second.as_i64();
    };
    eos_id_ = get_id("tokenizer.ggml.eos_token_id", -1);
    pad_id_ = get_id("tokenizer.ggml.padding_token_id", -1);
    bos_id_ = get_id("tokenizer.ggml.bos_token_id", -1);

    // SPECIAL: control tokens (3) and user-defined (4). Sort longest first so
    // `<|im_start|>` wins over a shorter prefix.
    for (size_t i = 0; i < tokens_.size(); ++i) {
        if (types_[i] == 3 || types_[i] == 4) {
            specials_.push_back({tokens_[i], (int32_t) i});
        }
    }
    std::sort(specials_.begin(), specials_.end(), [](const Special & a, const Special & b) {
        if (a.text.size() != b.text.size()) return a.text.size() > b.text.size();
        return a.id < b.id;
    });

    build_byte_maps();
}

std::string Tokenizer::bytes_to_unicode(const std::string & raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char b : raw) {
        append_utf8(out, byte_to_cp_[b]);
    }
    return out;
}

std::string Tokenizer::unicode_to_bytes(const std::string & mapped) const {
    std::string out;
    out.reserve(mapped.size());
    size_t i = 0;
    while (i < mapped.size()) {
        const auto cp = decode_utf8(mapped, i);
        auto it = unicode_to_byte_.find(cp.cp);
        if (it != unicode_to_byte_.end()) {
            out.push_back((char) it->second);
        } else {
            append_utf8(out, cp.cp);
        }
        i += cp.len;
    }
    return out;
}

void Tokenizer::pre_tokenize(const std::string & text, std::vector<std::string> & out) const {
    // Qwen3.5/Qwen4 pre-tokenizer:
    //   (?i:'s|'t|'re|'ve|'m|'ll|'d)
    //   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    //   |\p{N}
    //   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    //   |\s*[\r\n]+
    //   |\s+(?!\S)
    //   |\s+
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        int clen = 0;
        if (contraction_at(text, i, clen)) {
            out.push_back(bytes_to_unicode(text.substr(i, (size_t) clen)));
            i += (size_t) clen;
            continue;
        }
        const auto c0 = decode_utf8(text, i);
        const bool c0_letter = cp_is_letter(c0.cp);
        const bool c0_num = cp_is_number(c0.cp);
        const bool c0_nl = cp_is_newline(c0.cp);
        const bool c0_space = cp_is_space(c0.cp);

        // 2: optional prefix (not CR/LF/letter/number) + letters/marks
        {
            size_t j = i;
            bool have_prefix = false;
            if (!c0_letter && !c0_num && !c0_nl) {
                // The optional prefix must be followed by a letter/mark.
                if (c0.cp != '\r' && c0.cp != '\n') {
                    const auto c1 = j + (size_t) c0.len < n ? decode_utf8(text, j + (size_t) c0.len) : Utf8Cp{0, 0};
                    if (c1.len > 0 && (cp_is_letter(c1.cp) || cp_is_mark(c1.cp))) {
                        j += (size_t) c0.len;
                        have_prefix = true;
                    }
                }
            } else if (c0_letter) {
                have_prefix = true;
            }
            if (have_prefix || c0_letter) {
                // consume the run of letters/marks starting at j
                size_t k = j;
                while (k < n) {
                    const auto c = decode_utf8(text, k);
                    if (!(cp_is_letter(c.cp) || cp_is_mark(c.cp))) break;
                    k += (size_t) c.len;
                }
                if (k > j) {
                    out.push_back(bytes_to_unicode(text.substr(i, k - i)));
                    i = k;
                    continue;
                }
            }
        }

        // 3: single number
        if (c0_num) {
            out.push_back(bytes_to_unicode(text.substr(i, (size_t) c0.len)));
            i += (size_t) c0.len;
            continue;
        }

        // 4: optional space + non-space/non-letter/non-mark/non-number run + trailing newlines
        {
            size_t j = i;
            if (c0.cp == ' ' && i + 1 < n) {
                const auto c1 = decode_utf8(text, i + 1);
                if (!cp_is_space(c1.cp) && !cp_is_letter(c1.cp) && !cp_is_mark(c1.cp) && !cp_is_number(c1.cp)) {
                    j += (size_t) c0.len;
                }
            }
            size_t k = j;
            bool any = false;
            while (k < n) {
                const auto c = decode_utf8(text, k);
                if (cp_is_space(c.cp) || cp_is_letter(c.cp) || cp_is_mark(c.cp) || cp_is_number(c.cp)) break;
                k += (size_t) c.len;
                any = true;
            }
            if (any) {
                while (k < n) {
                    const auto c = decode_utf8(text, k);
                    if (!cp_is_newline(c.cp)) break;
                    k += (size_t) c.len;
                }
                out.push_back(bytes_to_unicode(text.substr(i, k - i)));
                i = k;
                continue;
            }
        }

        // 5: whitespace run ending in newline
        if (c0_space) {
            size_t k = i;
            size_t last_nl = std::string::npos;
            while (k < n) {
                const auto c = decode_utf8(text, k);
                if (!cp_is_space(c.cp)) break;
                if (cp_is_newline(c.cp)) last_nl = k + (size_t) c.len;
                k += (size_t) c.len;
            }
            if (last_nl != std::string::npos) {
                out.push_back(bytes_to_unicode(text.substr(i, last_nl - i)));
                i = last_nl;
                continue;
            }
            // 6: \s+(?!\S) -- greedy, but back off one character when the run
            // is followed by a non-space, leaving it for the next pre-token.
            if (k < n && k - i > 1) {
                out.push_back(bytes_to_unicode(text.substr(i, k - i - 1)));
                i = k - 1;
                continue;
            }
            // 7: \s+
            out.push_back(bytes_to_unicode(text.substr(i, k - i)));
            i = k;
            continue;
        }

        // Fallback: one codepoint.
        out.push_back(bytes_to_unicode(text.substr(i, (size_t) c0.len)));
        i += (size_t) c0.len;
    }
}

std::vector<int32_t> Tokenizer::bpe(const std::string & pretoken) const {
    // Split the mapped string into codepoints (symbols are unicode chars).
    std::vector<std::string> parts;
    parts.reserve(pretoken.size());
    size_t i = 0;
    while (i < pretoken.size()) {
        const auto cp = decode_utf8(pretoken, i);
        parts.push_back(pretoken.substr(i, (size_t) cp.len));
        i += (size_t) cp.len;
    }
    if (parts.empty()) return {};

    while (parts.size() > 1) {
        int best_rank = INT32_MAX;
        for (size_t k = 0; k + 1 < parts.size(); ++k) {
            std::string key = parts[k];
            key.push_back('\x01');
            key += parts[k + 1];
            auto it = merge_rank_.find(key);
            if (it != merge_rank_.end() && it->second < best_rank) {
                best_rank = it->second;

            }
        }
        if (best_rank == INT32_MAX) break;
        // Merge all non-overlapping occurrences of the best pair, left to right.
        std::vector<std::string> next;
        next.reserve(parts.size());
        for (size_t k = 0; k < parts.size();) {
            if (k + 1 < parts.size()) {
                std::string key = parts[k];
                key.push_back('\x01');
                key += parts[k + 1];
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end() && it->second == best_rank) {
                    next.push_back(parts[k] + parts[k + 1]);
                    k += 2;
                    continue;
                }
            }
            next.push_back(parts[k]);
            ++k;
        }
        parts.swap(next);
    }

    std::vector<int32_t> ids;
    ids.reserve(parts.size());
    for (const auto & p : parts) {
        auto it = token_to_id_.find(p);
        if (it != token_to_id_.end()) {
            ids.push_back(it->second);
        } else {
            // Byte fallback.
            for (unsigned char b : unicode_to_bytes(p)) {
                char buf[2] = {(char) b, 0};
                std::string mapped = bytes_to_unicode(std::string(buf, 1));
                auto jt = token_to_id_.find(mapped);
                if (jt != token_to_id_.end()) ids.push_back(jt->second);
            }
        }
    }
    return ids;
}

std::vector<int32_t> Tokenizer::encode(const std::string & text, bool parse_special) const {
    std::vector<int32_t> out;
    if (!parse_special) {
        std::vector<std::string> pieces;
        pre_tokenize(text, pieces);
        for (const auto & p : pieces) {
            auto ids = bpe(p);
            out.insert(out.end(), ids.begin(), ids.end());
        }
        return out;
    }

    size_t i = 0;
    size_t text_start = 0;
    while (i < text.size()) {
        const Special * found = nullptr;
        for (const auto & sp : specials_) {
            if (sp.text.empty()) continue;
            if (i + sp.text.size() <= text.size() && text.compare(i, sp.text.size(), sp.text) == 0) {
                found = &sp;
                break;
            }
        }
        if (found) {
            if (i > text_start) {
                std::vector<std::string> pieces;
                pre_tokenize(text.substr(text_start, i - text_start), pieces);
                for (const auto & p : pieces) {
                    auto ids = bpe(p);
                    out.insert(out.end(), ids.begin(), ids.end());
                }
            }
            out.push_back(found->id);
            i += found->text.size();
            text_start = i;
        } else {
            // Advance one UTF-8 codepoint.
            i += (size_t) decode_utf8(text, i).len;
        }
    }
    if (text_start < text.size()) {
        std::vector<std::string> pieces;
        pre_tokenize(text.substr(text_start), pieces);
        for (const auto & p : pieces) {
            auto ids = bpe(p);
            out.insert(out.end(), ids.begin(), ids.end());
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> & ids, bool skip_special) const {
    std::string out;
    for (int32_t id : ids) {
        if (id < 0 || id >= (int32_t) tokens_.size()) continue;
        const bool special = types_[id] == 3 || types_[id] == 4;
        if (special) {
            if (!skip_special) out += tokens_[id];
        } else {
            out += unicode_to_bytes(tokens_[id]);
        }
    }
    return out;
}

int32_t Tokenizer::id_of(const std::string & piece) const {
    auto it = token_to_id_.find(piece);
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::has_piece(const std::string & piece) const { return id_of(piece) >= 0; }

const std::string & Tokenizer::piece(int32_t id) const {
    if (id < 0 || id >= (int32_t) tokens_.size()) fail("token id out of range");
    return tokens_[id];
}

std::string Tokenizer::describe() const {
    return fmt("tokenizer: %d vocab, %zu specials, %zu merges, pre=%s, eos=%d, pad=%d",
               n_vocab(), specials_.size(), merge_rank_.size(), pre_type_.c_str(), eos_id_, pad_id_);
}

} // namespace qwen4
