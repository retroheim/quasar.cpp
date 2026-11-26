// asserts must stay active in Release builds
#undef NDEBUG

#include "suffix-tree.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

static std::string write_corpus(const char * name, const std::vector<int32_t> & ids) {
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char *) ids.data(), ids.size() * sizeof(int32_t));
    return path.string();
}

// a repeated pattern is drafted from its history
static void test_speculate(void) {
    common_suffix_tree tree(16);
    const std::vector<llama_token> hist = { 1, 2, 3, 4, 5, 9, 1, 2, 3, 4, 5, 9, 1, 2, 3 };
    tree.extend(hist.data(), (int) hist.size());

    const std::vector<llama_token> ctx = { 1, 2, 3 };
    const auto draft = tree.speculate(ctx.data(), (int) ctx.size(), 3, 0.1f, 1, 2);
    assert(draft.size() == 3);
    assert(draft[0] == 4 && draft[1] == 5 && draft[2] == 9);
}

// extending in pieces gives the same tree as one insert
static void test_extend_pieces(void) {
    const std::vector<llama_token> hist = { 7, 8, 7, 8, 7, 9, 7, 8, 7, 8 };

    common_suffix_tree whole(4);
    whole.extend(hist.data(), (int) hist.size());

    common_suffix_tree pieces(4);
    for (size_t i = 0; i < hist.size(); i += 3) {
        pieces.extend(hist.data() + i, (int) std::min<size_t>(3, hist.size() - i));
    }

    const std::vector<llama_token> ctx = { 7, 8, 7 };
    assert(whole.speculate(ctx.data(), 3, 4, 0.0f, 1, 1) == pieces.speculate(ctx.data(), 3, 4, 0.0f, 1, 1));
}

// a binary corpus with an id outside the vocab is refused, a valid one loads
static void test_corpus_vocab(void) {
    const std::string bad  = write_corpus("test-suffix-tree-bad.bin",  { 1, 2, 3, 50000, 4 });
    const std::string neg  = write_corpus("test-suffix-tree-neg.bin",  { 1, 2, -1, 4 });
    const std::string good = write_corpus("test-suffix-tree-good.bin", { 1, 2, 3, 4, 1, 2, 3, 4 });

    {
        common_suffix_tree tree(8);
        assert(!tree.load_corpus(bad, {}, 1000));
        assert(tree.token_count() == 0);
    }
    {
        common_suffix_tree tree(8);
        assert(!tree.load_corpus(neg, {}, 1000));
        assert(tree.token_count() == 0);
    }
    {
        // no vocab bound: loaded as before
        common_suffix_tree tree(8);
        assert(tree.load_corpus(bad, {}, 0));
        assert(tree.token_count() == 5);
    }
    {
        common_suffix_tree tree(8);
        assert(tree.load_corpus(good, {}, 1000));
        assert(tree.token_count() == 8);
        const std::vector<llama_token> ctx = { 1, 2 };
        const auto draft = tree.speculate(ctx.data(), 2, 2, 0.1f, 1, 1);
        assert(draft.size() == 2 && draft[0] == 3 && draft[1] == 4);
    }

    std::filesystem::remove(bad);
    std::filesystem::remove(neg);
    std::filesystem::remove(good);
}

int main(void) {
    test_speculate();
    test_extend_pieces();
    test_corpus_vocab();

    printf("test-suffix-tree: all tests OK\n");

    return 0;
}
