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

// high-degree internal hub promotes from edge list to map and preserves argmax across clear/reuse
static void test_hub_promotion_and_clear(void) {
    common_suffix_tree tree(8);
    std::vector<llama_token> hist;
    for (int branch = 10; branch < 26; ++branch) {
        hist.push_back(1);
        hist.push_back(2);
        hist.push_back(branch);
        hist.push_back(100 + branch);
    }
    // make branch 21 the unique argmax continuation after (1, 2)
    for (int rep = 0; rep < 3; ++rep) {
        hist.push_back(1);
        hist.push_back(2);
        hist.push_back(21);
        hist.push_back(121);
    }
    tree.extend(hist.data(), (int) hist.size());

    const std::vector<llama_token> ctx = { 1, 2 };
    const auto draft = tree.speculate(ctx.data(), 2, 2, 0.05f, 1, 2);
    assert(draft.size() == 2 && draft[0] == 21 && draft[1] == 121);

    // verify every promoted branch is still searchable
    for (int branch = 10; branch < 26; ++branch) {
        const std::vector<llama_token> bctx = { 1, 2, branch };
        const auto bdraft = tree.speculate(bctx.data(), 3, 1, 0.05f, 1, 3);
        assert(bdraft.size() == 1 && bdraft[0] == 100 + branch);
    }

    tree.clear();
    assert(tree.token_count() == 0);
    assert(tree.speculate(ctx.data(), 2, 2, 0.05f, 1, 2).empty());

    const std::vector<llama_token> hist2 = { 4, 5, 6, 7, 4, 5, 6, 7 };
    tree.extend(hist2.data(), (int) hist2.size());
    const std::vector<llama_token> ctx2 = { 4, 5 };
    const auto draft2 = tree.speculate(ctx2.data(), 2, 2, 0.1f, 1, 2);
    assert(draft2.size() == 2 && draft2[0] == 6 && draft2[1] == 7);
}

int main(void) {
    test_speculate();
    test_extend_pieces();
    test_corpus_vocab();
    test_hub_promotion_and_clear();

    printf("test-suffix-tree: all tests OK\n");

    return 0;
}
