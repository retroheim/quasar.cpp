#include "server-quasar-cache.h"

#include "server-task.h"

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>

bool server_reasoning_strip::init(const llama_vocab * vocab, const std::string & spec, std::string & err) {
    beg = LLAMA_TOKEN_NULL;
    end = LLAMA_TOKEN_NULL;
    ws_after_end.clear();

    if (spec.empty() || spec == "none") {
        return true;
    }

    std::string s_beg = "<think>";
    std::string s_end = "</think>";

    if (spec != "auto") {
        const auto parts = string_split<std::string>(spec, ',');
        if (parts.size() != 2 || parts[0].empty() || parts[1].empty()) {
            err = "expected none, auto or BEGIN,END";
            return false;
        }
        s_beg = parts[0];
        s_end = parts[1];
    }

    const auto t_beg = common_tokenize(vocab, s_beg, false, true);
    const auto t_end = common_tokenize(vocab, s_end, false, true);
    if (t_beg.size() != 1 || t_end.size() != 1) {
        err = "'" + s_beg + "' and '" + s_end + "' must each be a single token in this vocab";
        return false;
    }

    beg = t_beg[0];
    end = t_end[0];

    for (const char * ws : { "\n", "\n\n", " ", " \n", "\n\n\n" }) {
        const auto t = common_tokenize(vocab, ws, false, false);
        if (t.size() == 1) {
            ws_after_end.insert(t[0]);
        }
    }

    return true;
}

llama_tokens server_reasoning_strip::strip(const llama_tokens & tokens) const {
    if (!enabled()) {
        return tokens;
    }

    llama_tokens res;
    res.reserve(tokens.size());

    bool in_span   = false;
    bool after_end = false;

    for (const llama_token t : tokens) {
        if (in_span) {
            if (t == end) {
                in_span   = false;
                after_end = true;
            }
            continue;
        }
        if (t == beg) {
            in_span = true;
            continue;
        }
        if (after_end && ws_after_end.count(t)) {
            continue;
        }
        after_end = false;
        res.push_back(t);
    }

    return res;
}

static size_t tokens_common_prefix(const llama_tokens & a, const llama_tokens & b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (a[i] != b[i]) {
            return i;
        }
    }
    return n;
}

server_prompt_match server_prompt_match_tokens(const server_reasoning_strip * rs, const server_tokens & a, const server_tokens & b) {
    if (rs == nullptr || !rs->enabled() || a.has_mtmd || b.has_mtmd) {
        return { a.get_common_prefix(b), a.size(), b.size() };
    }

    const llama_tokens sa = rs->strip(a.get_tokens());
    const llama_tokens sb = rs->strip(b.get_tokens());

    return { tokens_common_prefix(sa, sb), sa.size(), sb.size() };
}

size_t server_prompt_checkpoints_pick_drop(const std::list<common_prompt_checkpoint> & ckpts, size_t n_over, bool keep_end, std::vector<bool> & drop) {
    drop.assign(ckpts.size(), false);

    if (ckpts.empty() || n_over == 0) {
        return 0;
    }

    const auto it_end = std::max_element(ckpts.begin(), ckpts.end(),
            [](const common_prompt_checkpoint & a, const common_prompt_checkpoint & b) { return a.n_tokens < b.n_tokens; });
    const size_t i_end = std::distance(ckpts.begin(), it_end);

    size_t freed = 0;
    size_t i = 0;
    for (auto it = ckpts.begin(); it != ckpts.end() && freed < n_over; ++it, ++i) {
        if (i == i_end) {
            continue;
        }
        drop[i] = true;
        freed  += it->size();
    }

    if (freed < n_over && !keep_end) {
        drop[i_end] = true;
        freed += it_end->size();
    }

    return freed;
}

std::list<common_prompt_checkpoint> server_prompt_checkpoints_copy_kept(const std::list<common_prompt_checkpoint> & ckpts, const std::vector<bool> & drop) {
    std::list<common_prompt_checkpoint> res;

    size_t i = 0;
    for (auto it = ckpts.begin(); it != ckpts.end(); ++it, ++i) {
        if (i < drop.size() && drop[i]) {
            SRV_WRN(" - cache size limit reached, not caching context checkpoint (n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    it->n_tokens, it->size() / (1024.0 * 1024.0));
            continue;
        }
        res.push_back(*it);
    }

    return res;
}

void server_prompt_cache_trim_checkpoints(server_prompt_cache & cache, size_t size_reserve) {
    if (cache.limit_size == 0) {
        return;
    }

    size_t size = cache.size();

    std::vector<bool> drop;
    for (auto & state : cache.states) {
        if (size + size_reserve <= cache.limit_size) {
            break;
        }

        auto & ckpts = state.prompt.checkpoints;

        size -= server_prompt_checkpoints_pick_drop(ckpts, size + size_reserve - cache.limit_size, true, drop);

        size_t i = 0;
        for (auto it = ckpts.begin(); it != ckpts.end(); ++i) {
            if (!drop[i]) {
                ++it;
                continue;
            }
            SRV_WRN(" - cache size limit reached, dropping context checkpoint (n_tokens = %" PRId64 ", size = %.3f MiB) of cached prompt with %d tokens\n",
                    it->n_tokens, it->size() / (1024.0 * 1024.0), state.prompt.n_tokens());
            it = ckpts.erase(it);
        }
    }
}
