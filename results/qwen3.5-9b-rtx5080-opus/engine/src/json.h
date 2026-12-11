// Minimal JSON parser for the engine's request lines (objects, arrays, numbers, strings, literals).
#pragma once
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <stdexcept>
#include <cstdlib>

struct JVal {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    double num = 0;
    bool b = false;
    std::string str;   // string value (unescaped)
    std::string raw;   // raw source text of this value (used to echo ids back verbatim)
    std::vector<JVal> arr;
    std::map<std::string, JVal> obj;
    const JVal* get(const std::string& k) const {
        auto it = obj.find(k);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JParser {
    const std::string& s;
    size_t p = 0;
    explicit JParser(const std::string& src) : s(src) {}
    void ws() { while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++; }
    [[noreturn]] void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
    JVal parse() { ws(); JVal v = value(); ws(); if (p != s.size()) fail("trailing data"); return v; }
    JVal value() {
        ws();
        if (p >= s.size()) fail("unexpected end");
        size_t start = p;
        JVal v;
        char c = s[p];
        if (c == '{') {
            v.kind = JVal::OBJ; p++; ws();
            if (p < s.size() && s[p] == '}') { p++; }
            else for (;;) {
                ws(); if (p >= s.size() || s[p] != '"') fail("expected key");
                std::string k = string();
                ws(); if (p >= s.size() || s[p] != ':') fail("expected ':'"); p++;
                v.obj[k] = value();
                ws(); if (p >= s.size()) fail("unterminated object");
                if (s[p] == ',') { p++; continue; }
                if (s[p] == '}') { p++; break; }
                fail("expected ',' or '}'");
            }
        } else if (c == '[') {
            v.kind = JVal::ARR; p++; ws();
            if (p < s.size() && s[p] == ']') { p++; }
            else for (;;) {
                v.arr.push_back(value());
                ws(); if (p >= s.size()) fail("unterminated array");
                if (s[p] == ',') { p++; continue; }
                if (s[p] == ']') { p++; break; }
                fail("expected ',' or ']'");
            }
        } else if (c == '"') {
            v.kind = JVal::STR; v.str = string();
        } else if (s.compare(p, 4, "true") == 0) { v.kind = JVal::BOOL; v.b = true; p += 4; }
        else if (s.compare(p, 5, "false") == 0) { v.kind = JVal::BOOL; v.b = false; p += 5; }
        else if (s.compare(p, 4, "null") == 0) { v.kind = JVal::NUL; p += 4; }
        else {
            char* end = nullptr;
            v.num = strtod(s.c_str() + p, &end);
            if (end == s.c_str() + p) fail("bad value");
            v.kind = JVal::NUM; p = end - s.c_str();
        }
        v.raw = s.substr(start, p - start);
        return v;
    }
    std::string string() {
        std::string out; p++;  // opening quote
        while (p < s.size() && s[p] != '"') {
            if (s[p] == '\\') {
                p++; if (p >= s.size()) fail("bad escape");
                char e = s[p];
                switch (e) {
                    case 'n': out += '\n'; break; case 't': out += '\t'; break;
                    case 'r': out += '\r'; break; case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': { if (p + 4 >= s.size()) fail("bad \\u"); out += '?'; p += 4; break; }
                    default: out += e;
                }
                p++;
            } else out += s[p++];
        }
        if (p >= s.size()) fail("unterminated string");
        p++;
        return out;
    }
};
