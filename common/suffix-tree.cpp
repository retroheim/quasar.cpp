#include "suffix-tree.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

using json = nlohmann::json;

common_suffix_tree::common_suffix_tree(int max_depth)
    : _max_depth(max_depth) {
    clear();
}

common_suffix_tree::~common_suffix_tree() = default;

void common_suffix_tree::clear() {
    if (_nodes.capacity() > (1u << 20)) {
        std::vector<node>().swap(_nodes);
        std::vector<edge>().swap(_edges);
    }
    _nodes.assign(1, node{});
    _edges.clear();
    _maps.resize(1);
    _maps[0].clear();
    _nodes[0].extra_head = -2;
    _frontier.assign((size_t) std::max(0, _max_depth) + 1, -1);
    _frontier[0] = 0;
    _tokens.clear();
    _n_inserted = 0;
}

int32_t common_suffix_tree::_find_child(int32_t parent_idx, llama_token tok) const {
    const node & n = _nodes[parent_idx];
    if (n.first_child >= 0 && n.first_tok == tok) {
        return n.first_child;
    }
    if (n.extra_head == -1) {
        return -1;
    }
    if (n.extra_head <= -2) {
        const auto & mp = _maps[-(n.extra_head + 2)];
        const auto it = mp.find(tok);
        return it == mp.end() ? -1 : it->second;
    }
    for (int32_t e = n.extra_head; e >= 0; e = _edges[e].next) {
        if (_edges[e].tok == tok) {
            return _edges[e].child;
        }
    }
    return -1;
}

int32_t common_suffix_tree::_get_or_add_child(int32_t parent_idx, llama_token tok) {
    int32_t child_idx = _find_child(parent_idx, tok);
    if (child_idx >= 0) {
        _nodes[child_idx].count++;
    } else {
        if (_nodes.size() >= (size_t) std::numeric_limits<int32_t>::max()) {
            return -1;
        }
        child_idx = (int32_t) _nodes.size();
        node child_node;
        child_node.count = 1;
        _nodes.push_back(child_node);

        const int32_t extra = _nodes[parent_idx].extra_head;
        if (extra <= -2) {
            _maps[-(extra + 2)].emplace(tok, child_idx);
        } else if (_nodes[parent_idx].first_child < 0) {
            _nodes[parent_idx].first_tok   = tok;
            _nodes[parent_idx].first_child = child_idx;
        } else {
            int n_extra = 0;
            for (int32_t e = extra; e >= 0; e = _edges[e].next) {
                n_extra++;
            }
            if (n_extra < 8 && _edges.size() < (size_t) std::numeric_limits<int32_t>::max() &&
                    _maps.size() < (size_t) std::numeric_limits<int32_t>::max() - 2) {
                const int32_t edge_idx = (int32_t) _edges.size();
                _edges.push_back({ tok, child_idx, extra });
                _nodes[parent_idx].extra_head = edge_idx;
            } else {
                if (_maps.size() >= (size_t) std::numeric_limits<int32_t>::max() - 2) {
                    return -1;
                }
                const int32_t map_idx = (int32_t) _maps.size();
                auto & mp = _maps.emplace_back();
                mp.reserve((size_t) n_extra + 4);
                mp.emplace(_nodes[parent_idx].first_tok, _nodes[parent_idx].first_child);
                for (int32_t e = extra; e >= 0; e = _edges[e].next) {
                    mp.emplace(_edges[e].tok, _edges[e].child);
                }
                mp.emplace(tok, child_idx);
                _nodes[parent_idx].first_tok   = -1;
                _nodes[parent_idx].first_child = -1;
                _nodes[parent_idx].extra_head  = -(map_idx + 2);
            }
        }
    }

    const int64_t child_count = _nodes[child_idx].count;
    const int32_t cur_best    = _nodes[parent_idx].best_child;
    if (cur_best < 0 || child_count > _nodes[cur_best].count) {
        _nodes[parent_idx].best_tok   = tok;
        _nodes[parent_idx].best_child = child_idx;
    }
    return child_idx;
}

void common_suffix_tree::extend(const llama_token * tokens, int n_tokens) {
    if (n_tokens <= 0) return;

    const int old_size = (int)_tokens.size();
    _tokens.insert(_tokens.end(), tokens, tokens + n_tokens);
    const int new_size = (int)_tokens.size();

    if (_max_depth <= 0) {
        _n_inserted = new_size;
        return;
    }

    const size_t est_nodes = _nodes.size() + (size_t) n_tokens * (size_t) std::min(_max_depth, 32);
    if (est_nodes > _nodes.capacity() && est_nodes <= (1u << 22)) {
        _nodes.reserve(est_nodes);
    }

    // Advance the active suffix frontier in O(max_depth) per token instead of re-walking from root.
    for (int t = 0; t < n_tokens; ++t) {
        const llama_token tok = tokens[t];
        const int cur_size    = old_size + t;
        const int max_k       = std::min(cur_size, _max_depth - 1);
        for (int k = max_k; k >= 0; --k) {
            const int32_t parent = _frontier[k];
            _frontier[k + 1]     = parent >= 0 ? _get_or_add_child(parent, tok) : -1;
        }
    }

    _n_inserted = new_size;
}

std::vector<llama_token> common_suffix_tree::speculate(
        const llama_token * context, int n_context,
        int max_spec_tokens,
        float min_token_prob,
        int   min_match_count,
        int   min_match_len) const {

    std::vector<llama_token> best_draft;

    if (_nodes.empty() || _max_depth <= 0 || n_context <= 0 || max_spec_tokens <= 0) return best_draft;

    if (n_context > _max_depth) {
        context += (n_context - _max_depth);
        n_context = _max_depth;
    }

    const bool is_history_tail = (size_t) n_context <= _tokens.size() &&
        std::memcmp(context, _tokens.data() + (_tokens.size() - (size_t) n_context),
                    (size_t) n_context * sizeof(llama_token)) == 0;

    float best_score = 0.0f;
    std::vector<llama_token> draft;
    draft.reserve((size_t) max_spec_tokens);

    for (int match_len = std::max(1, min_match_len); match_len <= n_context; ++match_len) {
        int32_t node_idx = -1;
        if (is_history_tail) {
            node_idx = _frontier[match_len];
        } else {
            const llama_token * ctx = context + (n_context - match_len);
            node_idx = 0;
            for (int i = 0; i < match_len; ++i) {
                node_idx = _find_child(node_idx, ctx[i]);
                if (node_idx < 0) {
                    break;
                }
            }
        }

        if (node_idx < 0) break;
        if (_nodes[node_idx].count < min_match_count) continue;
        if (_nodes[node_idx].best_child < 0) continue;

        // Speculate: greedily follow highest-count child
        // Probability decays multiplicatively: prob *= child_count / parent_count
        const int draft_limit = std::min(max_spec_tokens, match_len + 8);

        draft.clear();
        float score = 0.0f;
        float prob  = 1.0f;
        int32_t cur = node_idx;

        for (int i = 0; i < draft_limit; ++i) {
            const int32_t best_child = _nodes[cur].best_child;
            if (best_child < 0) break;

            prob *= (float) _nodes[best_child].count / (float) _nodes[cur].count;
            if (prob < min_token_prob) break;

            score += prob;
            draft.push_back(_nodes[cur].best_tok);
            cur = best_child;
        }

        if (score > best_score && !draft.empty()) {
            best_score = score;
            best_draft = draft;
        }
    }

    return best_draft;
}

static void _extract_texts(const json & node, std::vector<std::string> & out) {
    if (node.is_string()) {
        const std::string s = node.get<std::string>();
        if (!s.empty()) out.push_back(s);
    } else if (node.is_array()) {
        for (const auto & item : node) {
            _extract_texts(item, out);
        }
    } else if (node.is_object()) {
        if (node.contains("content") && node["content"].is_string()) {
            const std::string s = node["content"].get<std::string>();
            if (!s.empty()) out.push_back(s);
        } else if (node.contains("messages")) {
            _extract_texts(node["messages"], out);
        }
    }
}

namespace {

constexpr size_t SUFFIX_CORPUS_BINARY_CHUNK_TOKENS = 1u << 15;
constexpr uint64_t SUFFIX_CORPUS_MAX_INSERT_WORK   = 256ull * 1024ull * 1024ull;

static uint64_t suffix_estimated_insert_work(size_t n_tokens, int max_depth) {
    return (uint64_t) n_tokens * (uint64_t) std::max(max_depth, 1);
}

static bool suffix_corpus_check_limit(const std::string & path, size_t n_tokens, int max_depth) {
    const uint64_t estimated_work = suffix_estimated_insert_work(n_tokens, max_depth);
    if (estimated_work <= SUFFIX_CORPUS_MAX_INSERT_WORK) {
        return true;
    }

    LOG_ERR("load_corpus: refusing suffix corpus '%s' - estimated insert work %llu exceeds limit %llu (tokens=%zu, depth=%d); reduce corpus size or --suffix-max-depth\n",
            path.c_str(),
            (unsigned long long) estimated_work,
            (unsigned long long) SUFFIX_CORPUS_MAX_INSERT_WORK,
            n_tokens,
            max_depth);
    return false;
}

static double suffix_elapsed_ms(const std::chrono::steady_clock::time_point & started) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
}

} // namespace

bool common_suffix_tree::load_corpus(
        const std::string & path,
        std::function<std::vector<llama_token>(const std::string &)> tokenize_fn,
        int32_t n_vocab) {

    const auto load_started = std::chrono::steady_clock::now();

    bool is_json = path.size() >= 5 &&
                   path.compare(path.size() - 5, 5, ".json") == 0;

    if (is_json) {
        if (!tokenize_fn) {
            LOG_ERR("%s: JSON corpus requires a tokenizer but none was provided (path: '%s')\n",
                    __func__, path.c_str());
            return false;
        }
        std::ifstream f(path);
        if (!f.is_open()) {
            LOG_ERR("%s: failed to open corpus file '%s'\n", __func__, path.c_str());
            return false;
        }
        json root;
        try {
            f >> root;
        } catch (const json::exception & e) {
            LOG_ERR("%s: JSON parse error in '%s': %s\n", __func__, path.c_str(), e.what());
            return false;
        }
        std::vector<std::string> texts;
        _extract_texts(root, texts);
        if (texts.empty()) {
            LOG_WRN("%s: no text content found in corpus '%s'\n", __func__, path.c_str());
            return false;
        }

        LOG_INF("load_corpus: loading suffix JSON corpus '%s' (%zu texts, depth=%d)\n",
            path.c_str(), texts.size(), _max_depth);

        size_t total_tokens = 0;

        for (size_t i = 0; i < texts.size(); ++i) {
            const auto & text = texts[i];
            auto tokens = tokenize_fn(text);
            if (!tokens.empty()) {
                const size_t projected_tokens = total_tokens + tokens.size();
                if (!suffix_corpus_check_limit(path, projected_tokens, _max_depth)) {
                    clear();
                    return false;
                }

                extend(tokens.data(), (int) tokens.size());
                total_tokens = projected_tokens;
            }
        }

        if (total_tokens == 0) {
            LOG_WRN("%s: no tokens were extracted from suffix corpus '%s'\n",
                    __func__, path.c_str());
            clear();
            return false;
        }

        LOG_INF("load_corpus: done loading suffix JSON corpus '%s' - %zu texts, %zu tokens in %.1f ms\n",
            path.c_str(), texts.size(), total_tokens, suffix_elapsed_ms(load_started));
        return true;
    }

    // Binary format: raw int32 token IDs
    FILE * fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LOG_ERR("%s: failed to open corpus file '%s'\n", __func__, path.c_str());
        return false;
    }

    size_t total_tokens_est = 0;
    if (std::fseek(fp, 0, SEEK_END) == 0) {
        const long file_size = std::ftell(fp);
        if (file_size >= 0) {
            total_tokens_est = (size_t) file_size / sizeof(int32_t);
            if ((size_t) file_size % sizeof(int32_t) != 0) {
                LOG_WRN("%s: suffix corpus '%s' has %zu trailing bytes; ignoring the remainder\n",
                        __func__, path.c_str(), (size_t) file_size % sizeof(int32_t));
            }
        }
        std::rewind(fp);
    }

    if (total_tokens_est > 0 && !suffix_corpus_check_limit(path, total_tokens_est, _max_depth)) {
        std::fclose(fp);
        return false;
    }

    LOG_INF("load_corpus: loading suffix binary corpus '%s' (%zu tokens, depth=%d)\n",
            path.c_str(), total_tokens_est, _max_depth);

    std::vector<int32_t> raw_tokens(SUFFIX_CORPUS_BINARY_CHUNK_TOKENS);
    std::vector<llama_token> tokens(SUFFIX_CORPUS_BINARY_CHUNK_TOKENS);

    size_t total_tokens = 0;

    while (true) {
        const size_t n_read = std::fread(raw_tokens.data(), sizeof(int32_t), raw_tokens.size(), fp);
        if (n_read == 0) {
            break;
        }

        const size_t projected_tokens = total_tokens + n_read;
        if (!suffix_corpus_check_limit(path, projected_tokens, _max_depth)) {
            std::fclose(fp);
            clear();
            return false;
        }

        for (size_t i = 0; i < n_read; ++i) {
            // a corpus made with another vocab: its drafts would be rejected by the target decode, which fails
            // every slot of that batch, so refuse it here
            if (n_vocab > 0 && (raw_tokens[i] < 0 || raw_tokens[i] >= n_vocab)) {
                LOG_ERR("%s: suffix corpus '%s' has token id %d at position %zu, outside the vocab (n_vocab = %d)\n",
                        __func__, path.c_str(), (int) raw_tokens[i], total_tokens + i, (int) n_vocab);
                std::fclose(fp);
                clear();
                return false;
            }
            tokens[i] = raw_tokens[i];
        }

        extend(tokens.data(), (int) n_read);
        total_tokens = projected_tokens;
    }

    const bool read_error = std::ferror(fp) != 0;
    std::fclose(fp);

    if (read_error) {
        LOG_ERR("%s: read error while loading suffix corpus '%s'\n", __func__, path.c_str());
        clear();
        return false;
    }

    if (total_tokens == 0) {
        LOG_WRN("%s: suffix corpus file '%s' is empty\n", __func__, path.c_str());
        return false;
    }

    LOG_INF("load_corpus: done loading suffix binary corpus '%s' - %zu tokens in %.1f ms\n",
            path.c_str(), total_tokens, suffix_elapsed_ms(load_started));
    return true;
}
