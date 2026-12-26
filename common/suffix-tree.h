#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

// A trie-based suffix tree for suffix-decoding speculative decoding.
//
// Stores all suffixes (up to max_depth) of the token history.
// Used to find matching patterns in context and generate draft tokens
// by following the most frequent continuation path.
//
// Reference: "Suffix Decoding" (Saxena et al., 2024) - arXiv:2411.04975

class common_suffix_tree {
public:
    explicit common_suffix_tree(int max_depth = 64);
    ~common_suffix_tree();

    // Append tokens to the history and insert new suffixes into the trie.
    // Incremental: only processes suffixes that haven't been inserted yet.
    void extend(const llama_token * tokens, int n_tokens);

    void clear();

    // Generate draft tokens by matching the context in the trie.
    // Tries multiple context lengths and returns the draft with the best score.
    std::vector<llama_token> speculate(
            const llama_token * context, int n_context,
            int max_spec_tokens,
            float min_token_prob  = 0.1f,
            int   min_match_count = 1,
            int   min_match_len   = 5) const;

    // Load an offline corpus to pre-warm the tree before any request.
    // Supported formats (.json or .bin)
    // n_vocab > 0: a .bin corpus with a token id outside [0, n_vocab) is refused (its drafts would fail the
    // target batch); 0 skips the check
    bool load_corpus(
            const std::string & path,
            std::function<std::vector<llama_token>(const std::string &)> tokenize_fn = {},
            int32_t n_vocab = 0);

    int  max_depth()   const { return _max_depth; }
    int  token_count() const { return (int)_tokens.size(); }

private:
    // Flat arena node: inline first child covers single-branch paths without extra edges,
    // small multi-branch nodes chain through _edges, and high-degree hubs promote into _maps.
    struct node {
        int64_t     count       = 0;
        llama_token first_tok   = -1;
        int32_t     first_child = -1;
        int32_t     extra_head  = -1; // -1: none, >= 0: _edges head, <= -2: _maps[-(extra_head + 2)]
        llama_token best_tok    = -1;
        int32_t     best_child  = -1;
    };

    struct edge {
        llama_token tok   = -1;
        int32_t     child = -1;
        int32_t     next  = -1;
    };

    int _max_depth;
    std::vector<node> _nodes;
    std::vector<edge> _edges;
    std::vector<std::unordered_map<llama_token, int32_t>> _maps;
    std::vector<int32_t> _frontier;
    std::vector<llama_token> _tokens;
    int _n_inserted = 0;

    int32_t _find_child(int32_t parent_idx, llama_token tok) const;
    int32_t _get_or_add_child(int32_t parent_idx, llama_token tok);
};
