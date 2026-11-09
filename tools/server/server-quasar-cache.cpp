#include "server-quasar-cache.h"

#include "server-task.h"

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>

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
