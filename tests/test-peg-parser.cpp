#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <regex>
#include <string>
#include <iostream>

#include "peg-parser/tests.h"
#include "common.h"
#include "unicode.h"

static void test_utf8_sanitization(testing & t) {
    std::string output = "stale output";
    t.assert_true("empty input clears output", !common_utf8_sanitize("", output) && output.empty());
    t.assert_true("ASCII with a NUL is unchanged", !common_utf8_sanitize(std::string("a\0b", 3), output) && output.empty());
    t.assert_true("valid Unicode is unchanged", !common_utf8_sanitize("\xE2\x9C\x93\xF0\x9F\x98\x80", output) && output.empty());
    t.assert_true("incomplete tail alone is unchanged", !common_utf8_sanitize("abc\xF0\x9F", output) && output.empty());

    const std::string replacement = "\xEF\xBF\xBD";
    for (size_t offset = 0; offset <= 16; ++offset) {
        const std::string prefix(offset, 'x');
        const std::string tail("z\0\xF0\x9F", 4);
        t.assert_true("repair across ASCII word boundary at " + std::to_string(offset),
                common_utf8_sanitize(prefix + "\xE4\xB8" + tail, output) &&
                output == prefix + replacement + tail);
    }
    t.assert_true("lone continuation does not consume the next valid codepoint",
            common_utf8_sanitize("a\x80\xC3\xA9", output) && output == "a" + replacement + "\xC3\xA9");
}

static int bench_utf8_sanitization() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, const std::string & text, const std::string & repaired, size_t repeats) {
        const bool changed = !repaired.empty();
        std::string output;
        if (common_utf8_sanitize(text, output) != changed || output != repaired) return false;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                std::string result;
                if (common_utf8_sanitize(text, result) == changed) observed += result.size() + 1;
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * (repaired.size() + 1)) return false;
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, text.size(), timings[samples / 2]);
        return true;
    };

    const std::string line(127, 'x');
    std::string mixed;
    std::string repaired;
    std::string unicode;
    std::string dense;
    std::string dense_repaired;
    for (size_t i = 0; i < 64; ++i) {
        mixed += line + "\xE4\xB8!";
        repaired += line + "\xEF\xBF\xBD!";
    }
    for (size_t i = 0; i < 512; ++i) {
        unicode += "\xE4\xBD\xA0\xE5\xA5\xBD\xF0\x9F\x98\x80";
        dense += "x\x80";
        dense_repaired += "x\xEF\xBF\xBD";
    }
    return !(measure("short-ascii", "short reply", "", 2048) &&
             measure("long-ascii", std::string(8192, 'x'), "", 128) &&
             measure("sparse-repairs", mixed, repaired, 128) &&
             measure("unicode", unicode, "", 128) &&
             measure("dense-repairs", dense, dense_repaired, 128));
}

static void test_text_helpers(testing & t) {
    const std::string meta = R"(.^$|()*+?[]{}\)";
    std::string bytes;
    std::string escaped;
    for (int i = 0; i < 256; ++i) {
        const auto c = static_cast<char>(i);
        bytes += c;
        if (meta.find(c) != std::string::npos) escaped += '\\';
        escaped += c;
    }
    t.assert_equal("escape exactly the regex metacharacters", escaped, regex_escape(bytes));
    t.assert_equal("empty regex literal", std::string(), regex_escape(""));
    const std::string trigger = std::string("tool.v2(lookup)\0", 16) + "[id]{2}+?^|$\\\xE2\x9C\x93";
    const std::regex pattern(regex_escape(trigger));
    t.assert_true("compiled trigger matches literal bytes", std::regex_match(trigger, pattern));
    auto different = trigger;
    different[4] = '_';
    t.assert_true("compiled trigger rejects a wildcard near miss", !std::regex_match(different, pattern));

    t.assert_equal("no values", std::string(), string_join({}, "unused"));
    t.assert_equal("one value", std::string("one"), string_join({"one"}, "|"));
    t.assert_equal("preserve empty fields", std::string("/abc//def/"), string_join({"", "abc", "", "def", ""}, "/"));
    t.assert_equal("empty separator", std::string("abcd"), string_join({"ab", "", "cd"}, ""));
    t.assert_equal("embedded NUL bytes", std::string("a\0b\0|c", 6),
            string_join({std::string("a\0b", 3), "c"}, std::string("\0|", 2)));
}

static int bench_text_helpers() {
    constexpr size_t samples = 9;
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, size_t count, const auto & run, const std::string & expected, size_t repeats) {
        if (run() != expected) return false;
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                observed += run().size();
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * expected.size()) return false;
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, count, timings[samples / 2]);
        return true;
    };

    const std::string trigger = "[tool.end]";
    const std::string plain(4096, 'x');
    const std::string dense(1024, '(');
    std::string escaped;
    for (size_t i = 0; i < dense.size(); ++i) escaped += "\\(";
    const std::vector<std::string> pair = {"left", "right"};
    std::vector<std::string> alternatives;
    std::string joined;
    for (size_t i = 0; i < 512; ++i) {
        alternatives.push_back("tool-rule-" + std::to_string(i));
        if (i > 0) joined += " | ";
        joined += alternatives.back();
    }
    return !(measure("regex-trigger", trigger.size(), [&] { return regex_escape(trigger); }, "\\[tool\\.end\\]", 2048) &&
             measure("regex-plain", plain.size(), [&] { return regex_escape(plain); }, plain, 128) &&
             measure("regex-dense", dense.size(), [&] { return regex_escape(dense); }, escaped, 128) &&
             measure("join-pair", pair.size(), [&] { return string_join(pair, " | "); }, "left | right", 2048) &&
             measure("join-alternatives", alternatives.size(), [&] { return string_join(alternatives, " | "); }, joined, 128));
}

static void test_until_delimiter_scan(testing & t) {
    const auto parser = build_peg_parser([](common_peg_parser_builder & p) {
        return p.until_one_of({"</tool>", "\xE2\x9C\x93" "done", std::string("\0end", 4)});
    });
    const auto check = [&](const char * name, const std::string & text, common_peg_parse_flags flags,
                           common_peg_parse_result_type type, size_t end, size_t start = 0) {
        common_peg_parse_context ctx(text, flags);
        const auto result = parser.parse(ctx, start);
        t.assert_true(name, result.type == type && result.start == start && result.end == end);
        return result.invalid_utf8;
    };
    check("shared prefix miss before a Unicode delimiter", "abc</tooX\xE2\x9C\x93" "done",
            COMMON_PEG_PARSE_FLAG_COMPLETE, COMMON_PEG_PARSE_RESULT_SUCCESS, 9);
    check("NUL delimiter", std::string("abc\0end-tail", 12),
            COMMON_PEG_PARSE_FLAG_COMPLETE, COMMON_PEG_PARSE_RESULT_SUCCESS, 3);
    check("nonzero start", "ignore</tool>prefix</tool>",
            COMMON_PEG_PARSE_FLAG_COMPLETE, COMMON_PEG_PARSE_RESULT_SUCCESS, 19, 13);
    check("hold a partial delimiter in streaming input", "ascii\xE2\x9C\x93" "do",
            COMMON_PEG_PARSE_FLAG_LENIENT, COMMON_PEG_PARSE_RESULT_SUCCESS, 5);
    check("consume a partial delimiter in complete input", "ascii\xE2\x9C\x93" "do",
            COMMON_PEG_PARSE_FLAG_COMPLETE, COMMON_PEG_PARSE_RESULT_SUCCESS, 10);
    check("hold an incomplete codepoint after ASCII text", "ascii\xE2\x9C",
            COMMON_PEG_PARSE_FLAG_LENIENT, COMMON_PEG_PARSE_RESULT_NEED_MORE_INPUT, 5);
    const auto invalid = check("continue after a malformed UTF-8 prefix", "prefix\xE4\xB8/</tool>",
            COMMON_PEG_PARSE_FLAG_COMPLETE, COMMON_PEG_PARSE_RESULT_SUCCESS, 9);
    t.assert_true("report the malformed byte span", invalid.size() == 1 && invalid[0].pos == 6 && invalid[0].len == 2);
}

static int bench_until_delimiter_scan() {
    constexpr size_t samples = 9;
    const auto parser = build_peg_parser([](common_peg_parser_builder & p) {
        return p.until_one_of({"</tool_result>", "</tool_call>", "\xE2\x9C\x93" "done"});
    });
    std::puts("workload,elements,median_us");
    const auto measure = [&](const char * name, std::string text, const char * delimiter, size_t repeats) {
        const size_t end = text.size();
        text += delimiter;
        common_peg_parse_context ctx(text, COMMON_PEG_PARSE_FLAG_COMPLETE);
        double timings[samples];
        for (double & timing : timings) {
            size_t observed = 0;
            const auto start = std::clock();
            for (size_t i = 0; i < repeats; ++i) {
                const auto result = parser.parse(ctx);
                if (result.success() && result.invalid_utf8.empty()) observed += result.end;
            }
            timing = double(std::clock() - start) * 1e6 / CLOCKS_PER_SEC / repeats;
            if (observed != repeats * end) return false;
        }
        std::sort(timings, timings + samples);
        std::printf("%s,%zu,%.3f\n", name, end, timings[samples / 2]);
        return true;
    };

    std::string prefix_misses;
    std::string unicode;
    for (size_t i = 0; i < 512; ++i) {
        prefix_misses += "text </tool_resX ";
        unicode += "\xE4\xBD\xA0\xE5\xA5\xBD\xF0\x9F\x98\x80";
    }
    return !(measure("short", "Hello, world!", "</tool_call>", 512) &&
             measure("ascii", std::string(8192, 'x'), "</tool_result>", 64) &&
             measure("prefix-misses", std::move(prefix_misses), "</tool_call>", 64) &&
             measure("unicode", std::move(unicode), "\xE2\x9C\x93" "done", 64));
}

int main(int argc, char *argv[]) {
    if (argc == 2 && std::string(argv[1]) == "--bench-until-delimiter-scan") {
        return bench_until_delimiter_scan();
    }
    if (argc == 2 && std::string(argv[1]) == "--bench-text-helpers") {
        return bench_text_helpers();
    }
    if (argc == 2 && std::string(argv[1]) == "--bench-utf8-sanitization") {
        return bench_utf8_sanitization();
    }
    testing t(std::cout);
    if (argc >= 2) {
        t.set_filter(argv[1]);
    }

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    t.test("basic", test_basic);
    t.test("unicode", test_unicode);
    t.test("until delimiter scan", test_until_delimiter_scan);
    t.test("text helpers", test_text_helpers);
    t.test("UTF-8 sanitization", test_utf8_sanitization);
    t.test("json", test_json_parser);
    t.test("gbnf", test_gbnf_generation);
    t.test("python-dict", test_python_dict_parser);

    return t.summary();
}
