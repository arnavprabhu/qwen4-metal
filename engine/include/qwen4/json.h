// Small dependency-free JSON DOM for the loopback OpenAI API.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace qwen4 {

class Json {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool v) : type_(Type::Bool), bool_(v) {}
    Json(int v) : type_(Type::Number), num_((double) v) {}
    Json(int64_t v) : type_(Type::Number), num_((double) v) {}
    Json(double v) : type_(Type::Number), num_(v) {}
    Json(const char * v) : type_(Type::String), str_(v) {}
    Json(std::string v) : type_(Type::String), str_(std::move(v)) {}
    Json(std::vector<Json> v) : type_(Type::Array), arr_(std::move(v)) {}
    Json(std::map<std::string, Json> v) : type_(Type::Object), obj_(std::move(v)) {}

    static Json parse(const std::string & text);
    std::string dump() const;

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_bool() const { return type_ == Type::Bool; }
    bool is_number() const { return type_ == Type::Number; }
    bool is_string() const { return type_ == Type::String; }
    bool is_array() const { return type_ == Type::Array; }
    bool is_object() const { return type_ == Type::Object; }

    bool as_bool(bool fallback = false) const { return is_bool() ? bool_ : fallback; }
    double as_num(double fallback = 0) const { return is_number() ? num_ : fallback; }
    int64_t as_int(int64_t fallback = 0) const { return is_number() ? (int64_t) num_ : fallback; }
    const std::string & as_str() const { return str_; }
    const std::string & str_or(const std::string & fallback) const { return is_string() ? str_ : fallback; }

    size_t size() const { return is_array() ? arr_.size() : obj_.size(); }
    const Json & at(size_t i) const;
    const Json & operator[](const std::string & key) const;
    bool has(const std::string & key) const;
    const std::vector<Json> & array() const { return arr_; }
    const std::map<std::string, Json> & object() const { return obj_; }

    void set(const std::string & key, Json v) { type_ = Type::Object; obj_[key] = std::move(v); }
    void push(Json v) { type_ = Type::Array; arr_.push_back(std::move(v)); }

private:
    Type type_ = Type::Null;
    bool bool_ = false;
    double num_ = 0.0;
    std::string str_;
    std::vector<Json> arr_;
    std::map<std::string, Json> obj_;
};

} // namespace qwen4
