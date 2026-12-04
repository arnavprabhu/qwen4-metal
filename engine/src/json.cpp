#include "qwen4/json.h"
#include "qwen4/common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>

namespace qwen4 {

namespace {

struct Parser {
    const std::string & s;
    size_t i = 0;
    explicit Parser(const std::string & text) : s(text) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    char peek() { ws(); return i < s.size() ? s[i] : '\0'; }
    char get() { ws(); return i < s.size() ? s[i++] : '\0'; }
    void expect(char c) {
        const char g = get();
        if (g != c) fail(fmt("JSON: expected '%c' at %zu, got '%c'", c, i - 1, g));
    }

    static void utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char) cp);
        else if (cp < 0x800) {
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

    std::string string() {
        expect('"');
        std::string out;
        while (i < s.size()) {
            const char c = s[i++];
            if (c == '"') return out;
            if (c != '\\') { out.push_back(c); continue; }
            if (i >= s.size()) break;
            const char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    auto hex4 = [&]() -> uint32_t {
                        uint32_t v = 0;
                        for (int k = 0; k < 4; ++k) {
                            if (i >= s.size()) fail("JSON: truncated \\u");
                            const char h = s[i++];
                            v <<= 4;
                            if (h >= '0' && h <= '9') v |= (uint32_t) (h - '0');
                            else if (h >= 'a' && h <= 'f') v |= (uint32_t) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') v |= (uint32_t) (h - 'A' + 10);
                            else fail("JSON: bad \\u hex");
                        }
                        return v;
                    };
                    uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                        i += 2;
                        const uint32_t lo = hex4();
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: fail("JSON: bad escape");
            }
        }
        fail("JSON: unterminated string");
    }

    Json value(int depth = 0) {
        if (depth > 64) fail("JSON: nesting too deep");
        const char c = peek();
        if (c == '{') {
            get();
            std::map<std::string, Json> obj;
            if (peek() == '}') { get(); return Json(std::move(obj)); }
            for (;;) {
                const std::string key = string();
                expect(':');
                obj[key] = value(depth + 1);
                const char d = get();
                if (d == '}') break;
                if (d != ',') fail("JSON: expected ',' or '}'");
            }
            return Json(std::move(obj));
        }
        if (c == '[') {
            get();
            std::vector<Json> arr;
            if (peek() == ']') { get(); return Json(std::move(arr)); }
            for (;;) {
                arr.push_back(value(depth + 1));
                const char d = get();
                if (d == ']') break;
                if (d != ',') fail("JSON: expected ',' or ']'");
            }
            return Json(std::move(arr));
        }
        if (c == '"') return Json(string());
        if (!std::strncmp(s.c_str() + i, "true", 4)) { i += 4; return Json(true); }
        if (!std::strncmp(s.c_str() + i, "false", 5)) { i += 5; return Json(false); }
        if (!std::strncmp(s.c_str() + i, "null", 4)) { i += 4; return Json(); }
        // number
        char * end = nullptr;
        const double v = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) fail("JSON: unexpected token");
        i = (size_t) (end - s.c_str());
        return Json(v);
    }
};

void escape(std::string & out, const std::string & s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
        }
    }
    out.push_back('"');
}

} // namespace

Json Json::parse(const std::string & text) {
    Parser p(text);
    Json v = p.value();
    p.ws();
    if (p.i != text.size()) fail("JSON: trailing characters");
    return v;
}

std::string Json::dump() const {
    std::string out;
    switch (type_) {
        case Type::Null: out = "null"; break;
        case Type::Bool: out = bool_ ? "true" : "false"; break;
        case Type::Number: {
            if (std::isfinite(num_) && num_ == std::floor(num_) && std::fabs(num_) < 1e15) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%lld", (long long) num_);
                out = buf;
            } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", num_);
                out = buf;
            }
            break;
        }
        case Type::String: escape(out, str_); break;
        case Type::Array: {
            out.push_back('[');
            for (size_t i = 0; i < arr_.size(); ++i) {
                if (i) out.push_back(',');
                out += arr_[i].dump();
            }
            out.push_back(']');
            break;
        }
        case Type::Object: {
            out.push_back('{');
            bool first = true;
            for (const auto & kv : obj_) {
                if (!first) out.push_back(',');
                first = false;
                escape(out, kv.first);
                out.push_back(':');
                out += kv.second.dump();
            }
            out.push_back('}');
            break;
        }
    }
    return out;
}

const Json & Json::at(size_t i) const {
    if (!is_array() || i >= arr_.size()) fail("JSON: array index out of range");
    return arr_[i];
}

const Json & Json::operator[](const std::string & key) const {
    static const Json null;
    if (!is_object()) return null;
    auto it = obj_.find(key);
    return it == obj_.end() ? null : it->second;
}

bool Json::has(const std::string & key) const {
    return is_object() && obj_.count(key) > 0;
}

} // namespace qwen4
