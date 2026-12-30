#include "server-quasar-cache.h"

#include "server-task.h"
#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"

#include <algorithm>
#include <cinttypes>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>

#ifdef _WIN32
#include <process.h>
#else
#include <cerrno>
#include <csignal>
#include <unistd.h>
#endif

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

    const auto open = std::find(tokens.begin(), tokens.end(), beg);
    if (open == tokens.end()) {
        return tokens;
    }

    llama_tokens res;
    res.reserve(tokens.size());
    res.insert(res.end(), tokens.begin(), open);

    bool in_span = false;
    bool after_end = false;
    for (auto it = open; it != tokens.end(); ++it) {
        const llama_token token = *it;
        if (in_span) {
            if (token == end) {
                in_span = false;
                after_end = true;
            }
            continue;
        }
        if (token == beg) {
            in_span = true;
            continue;
        }
        if (after_end && ws_after_end.count(token)) {
            continue;
        }
        after_end = false;
        res.push_back(token);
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

server_prompt_matcher::server_prompt_matcher(const server_reasoning_strip * strip, const server_tokens & input)
    : input(input), strip(strip && strip->enabled() && !input.has_mtmd ? strip : nullptr) {
}

server_prompt_match server_prompt_matcher::match(const server_tokens & candidate) {
    if (!strip || candidate.has_mtmd) {
        return { candidate.get_common_prefix(input), candidate.size(), input.size() };
    }

    if (!stripped_input) {
        stripped_input = strip->strip(input.get_tokens());
    }
    const llama_tokens stripped_candidate = strip->strip(candidate.get_tokens());

    return {
        tokens_common_prefix(stripped_candidate, *stripped_input),
        stripped_candidate.size(),
        stripped_input->size(),
    };
}

static server_ckpt_list::const_iterator server_prompt_checkpoint_end(const server_ckpt_list & ckpts) {
    return std::max_element(ckpts.begin(), ckpts.end(),
            [](const auto & a, const auto & b) { return a->n_tokens < b->n_tokens; });
}

size_t server_prompt_checkpoints_pick_drop(const server_ckpt_list & ckpts, size_t n_over, bool keep_end, std::vector<bool> & drop) {
    drop.assign(ckpts.size(), false);

    if (ckpts.empty() || n_over == 0) {
        return 0;
    }

    const size_t i_end = std::distance(ckpts.begin(), server_prompt_checkpoint_end(ckpts));
    size_t freed = 0;
    const auto take = [&](size_t i) {
        if (freed < n_over) {
            drop[i] = true;
            freed  += (*std::next(ckpts.begin(), i))->size();
        }
    };

    for (size_t i = 1; i < ckpts.size(); ++i) {
        if (i != i_end) {
            take(i);
        }
    }
    // the first checkpoint is the restore point of new chats with the same system prompt
    if (i_end != 0) {
        take(0);
    }
    if (!keep_end) {
        take(i_end);
    }

    return freed;
}

server_ckpt_list server_prompt_checkpoints_copy_kept(const server_ckpt_list & ckpts, const std::vector<bool> & drop,
        const server_tokens * tokens, server_ckpt_spill * spill) {
    server_ckpt_list res;

    size_t i = 0;
    for (auto it = ckpts.begin(); it != ckpts.end(); ++it, ++i) {
        if (i < drop.size() && drop[i]) {
            SRV_WRN(" - cache size limit reached, not caching context checkpoint (n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    (*it)->n_tokens, (*it)->size() / (1024.0 * 1024.0));
            if (spill && tokens && !tokens->has_mtmd) {
                spill->put(tokens->get_tokens(), **it);
            }
            continue;
        }
        res.push_back(*it);
    }

    return res;
}

size_t server_prompt_cache_trim_checkpoints(server_prompt_cache & cache, size_t size_reserve) {
    size_t size = cache.size();
    if (cache.limit_size == 0) {
        return size;
    }

    for (auto & state : cache.states) {
        if (size + size_reserve <= cache.limit_size) {
            break;
        }

        auto & ckpts = state.prompt.checkpoints;
        std::vector<bool> drop;
        size -= server_prompt_checkpoints_pick_drop(ckpts, size + size_reserve - cache.limit_size, true, drop);

        size_t i = 0;
        for (auto it = ckpts.begin(); it != ckpts.end(); ++i) {
            if (!drop[i]) {
                ++it;
                continue;
            }
            SRV_WRN(" - cache size limit reached, dropping context checkpoint (n_tokens = %" PRId64 ", size = %.3f MiB) of cached prompt with %d tokens\n",
                    (*it)->n_tokens, (*it)->size() / (1024.0 * 1024.0), state.prompt.n_tokens());
            if (cache.spill && !state.prompt.tokens.has_mtmd) {
                cache.spill->put(state.prompt.tokens.get_tokens(), **it);
            }
            it = ckpts.erase(it);
        }
    }
    return size;
}

//
// server_ckpt_spill [TAG_QUASAR_CKPT_SPILL]
//

namespace {

constexpr uint32_t SPILL_MAGIC   = 0x534b4351; // "QCKS"
constexpr uint32_t SPILL_VERSION = 1;
constexpr const char * SPILL_PREFIX = "qckpt-";

struct spill_header {
    uint32_t magic;
    uint32_t version;
    uint64_t ident;
    uint64_t key;
    int64_t  n_tokens;
    int32_t  pos_min;
    int32_t  pos_max;
    uint64_t n_tgt;
    uint64_t n_dft;
    uint64_t n_spec;
    uint64_t checksum; // hash_bytes of the header (with checksum = 0), the tokens and the payloads
};

static_assert(sizeof(spill_header) == 72, "spill_header layout");

bool spill_sizes_fit(const spill_header & hdr, size_t n_file) {
    if (n_file < sizeof(hdr) || hdr.n_tokens <= 0 || hdr.n_tgt == 0) {
        return false;
    }
    size_t remaining = n_file - sizeof(hdr);
    if (uint64_t(hdr.n_tokens) > remaining / sizeof(llama_token)) {
        return false;
    }
    remaining -= size_t(hdr.n_tokens) * sizeof(llama_token);
    for (uint64_t size : {hdr.n_tgt, hdr.n_dft, hdr.n_spec}) {
        if (size > remaining || size > uint64_t(std::numeric_limits<std::streamsize>::max())) {
            return false;
        }
        remaining -= size_t(size);
    }
    return remaining == 0;
}

const char * spill_compare_prefix(std::istream & in, const llama_token * tokens, size_t count) {
    std::array<llama_token, 1024> chunk;
    while (count > 0) {
        const size_t n = std::min(count, chunk.size());
        const size_t bytes = n * sizeof(llama_token);
        if (!in.read(reinterpret_cast<char *>(chunk.data()), bytes)) {
            return "short read";
        }
        if (std::memcmp(chunk.data(), tokens, bytes) != 0) {
            return "token prefix mismatch";
        }
        tokens += n;
        count -= n;
    }
    return nullptr;
}

int64_t spill_pid() {
#ifdef _WIN32
    return (int64_t) _getpid();
#else
    return (int64_t) getpid();
#endif
}

// the files of a process that is still running are never touched
bool spill_pid_alive(int64_t pid) {
    if (pid == spill_pid()) {
        return true;
    }
#ifdef _WIN32
    return true; // no portable check: leave the files of other processes alone
#else
    return pid > 0 && (kill((pid_t) pid, 0) == 0 || errno != ESRCH);
#endif
}

uint64_t spill_checksum(const spill_header & hdr, const llama_token * tokens, const common_prompt_checkpoint & c) {
    spill_header h = hdr;
    h.checksum = 0;
    uint64_t res = server_ckpt_spill::hash_bytes(0, &h, sizeof(h));
    res = server_ckpt_spill::hash_bytes(res, tokens, sizeof(llama_token) * h.n_tokens);
    res = server_ckpt_spill::hash_bytes(res, c.data_tgt.data(),  c.data_tgt.size());
    res = server_ckpt_spill::hash_bytes(res, c.data_dft.data(),  c.data_dft.size());
    res = server_ckpt_spill::hash_bytes(res, c.data_spec.data(), c.data_spec.size());
    return res;
}

} // namespace

uint64_t server_ckpt_spill::hash_tokens(const llama_token * tokens, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull ^ (uint64_t) n;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint32_t) tokens[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

uint64_t server_ckpt_spill::hash_bytes(uint64_t h, const void * data, size_t size) {
    const auto * p = (const uint8_t *) data;
    const uint64_t k1 = 0x9e3779b97f4a7c15ull;
    const uint64_t k2 = 0xc2b2ae3d27d4eb4full;
    h ^= size * k1;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h ^= w * k2;
        h  = ((h << 31) | (h >> 33)) * k1;
    }
    uint64_t w = 0;
    if (size > i) {
        memcpy(&w, p + i, size - i);
    }
    h ^= w * k2;
    h ^= h >> 29;
    h *= k1;
    h ^= h >> 32;
    return h;
}

server_ckpt_spill::~server_ckpt_spill() {
    clear();
}

bool server_ckpt_spill::init(const std::string & dir_new, size_t max_size_new, uint64_t ident_new, std::string & err) {
    clear();

    dir      = "";
    max_size = max_size_new;
    ident    = ident_new;

    if (dir_new.empty()) {
        return true;
    }

    namespace fs = std::filesystem;

    std::error_code ec;
    const fs::path p = fs::u8path(dir_new);
    fs::create_directories(p, ec);
    if (!fs::is_directory(p, ec)) {
        err = "cannot create directory '" + dir_new + "'";
        return false;
    }

    // files left by processes that are gone: qckpt-<pid>-<n>.bin[.tmp]
    int n_stale = 0;
    for (const auto & de : fs::directory_iterator(p, ec)) {
        const std::string name = de.path().filename().string();
        if (name.rfind(SPILL_PREFIX, 0) != 0) {
            continue;
        }
        const int64_t pid = std::strtoll(name.c_str() + strlen(SPILL_PREFIX), nullptr, 10);
        if (pid == spill_pid() || !spill_pid_alive(pid)) {
            std::error_code ec_rm;
            n_stale += fs::remove(de.path(), ec_rm) ? 1 : 0;
        }
    }

    dir = dir_new;

    SRV_INF("spilling context checkpoints to '%s' (limit %.0f MiB, 0 = none; %d stale files removed)\n",
            dir.c_str(), max_size / (1024.0 * 1024.0), n_stale);

    return true;
}

size_t server_ckpt_spill::size() const {
    return disk_bytes;
}

void server_ckpt_spill::remove_file(const entry & e) {
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(e.path), ec);
}

void server_ckpt_spill::erase(size_t i) {
    remove_file(list[i]);
    disk_bytes -= list[i].size;
    list.erase(list.begin() + i);
}

void server_ckpt_spill::make_room(size_t size_limit) {
    if (disk_bytes <= size_limit) {
        return;
    }

    const auto evict = [&](const entry & e) {
        SRV_INF("spill limit reached, removing spilled context checkpoint (n_tokens = %" PRId64 ", %.3f MiB)\n",
                e.n_tokens, e.size / (1024.0 * 1024.0));
        remove_file(e);
    };
    const auto oldest = std::min_element(list.begin(), list.end(), [](const entry & a, const entry & b) { return a.used < b.used; });
    if (disk_bytes - oldest->size <= size_limit) {
        evict(*oldest);
        disk_bytes -= oldest->size;
        list.erase(oldest);
        return;
    }

    std::vector<size_t> order(list.size());
    std::iota(order.begin(), order.end(), 0);
    const auto more_recent = [&](size_t a, size_t b) {
        return list[a].used == list[b].used ? a > b : list[a].used > list[b].used;
    };
    std::make_heap(order.begin(), order.end(), more_recent);
    std::vector<bool> removed(list.size(), false);
    size_t remaining = disk_bytes;
    while (remaining > size_limit) {
        std::pop_heap(order.begin(), order.end(), more_recent);
        const size_t index = order.back();
        order.pop_back();
        evict(list[index]);
        remaining -= list[index].size;
        removed[index] = true;
    }

    // Keep insertion order for equal-length lookup candidates.
    size_t kept = 0;
    for (size_t i = 0; i < list.size(); ++i) {
        if (!removed[i]) {
            if (kept != i) {
                list[kept] = std::move(list[i]);
            }
            ++kept;
        }
    }
    list.resize(kept);
    disk_bytes = remaining;
}

void server_ckpt_spill::clear() {
    while (!list.empty()) {
        erase(list.size() - 1);
    }
}

bool server_ckpt_spill::put(const llama_tokens & tokens, const common_prompt_checkpoint & ckpt) {
    if (!enabled() || ckpt.n_tokens <= 0 || ckpt.n_tokens > (int64_t) tokens.size() || ckpt.data_tgt.empty()) {
        return false;
    }

    const uint64_t key = hash_tokens(tokens.data(), ckpt.n_tokens);

    for (auto & e : list) {
        if (e.key == key && e.n_tokens == ckpt.n_tokens && e.pos_min == ckpt.pos_min && e.pos_max == ckpt.pos_max) {
            e.used = ++n_used;
            return true;
        }
    }

    spill_header hdr = {};
    hdr.magic    = SPILL_MAGIC;
    hdr.version  = SPILL_VERSION;
    hdr.ident    = ident;
    hdr.key      = key;
    hdr.n_tokens = ckpt.n_tokens;
    hdr.pos_min  = ckpt.pos_min;
    hdr.pos_max  = ckpt.pos_max;
    hdr.n_tgt    = ckpt.data_tgt.size();
    hdr.n_dft    = ckpt.data_dft.size();
    hdr.n_spec   = ckpt.data_spec.size();

    const size_t n_file = sizeof(hdr) + sizeof(llama_token) * ckpt.n_tokens + hdr.n_tgt + hdr.n_dft + hdr.n_spec;

    if (max_size > 0 && n_file > max_size) {
        SRV_WRN("context checkpoint (n_tokens = %" PRId64 ", %.3f MiB) is larger than the spill limit, dropped\n",
                ckpt.n_tokens, n_file / (1024.0 * 1024.0));
        return false;
    }

    if (max_size > 0) {
        make_room(max_size - n_file);
    }

    const int64_t t_start = ggml_time_us();

    hdr.checksum = spill_checksum(hdr, tokens.data(), ckpt);

    char name[64];
    snprintf(name, sizeof(name), "%s%" PRId64 "-%" PRIu64 ".bin", SPILL_PREFIX, spill_pid(), n_files++);

    const std::filesystem::path path     = std::filesystem::u8path(dir) / name;
    const std::filesystem::path path_tmp = std::filesystem::u8path(dir) / (std::string(name) + ".tmp");

    bool ok;
    {
        std::ofstream ofs(path_tmp, std::ios::binary | std::ios::trunc);
        ofs.write((const char *) &hdr, sizeof(hdr));
        ofs.write((const char *) tokens.data(), sizeof(llama_token) * ckpt.n_tokens);
        ofs.write((const char *) ckpt.data_tgt.data(),  hdr.n_tgt);
        ofs.write((const char *) ckpt.data_dft.data(),  hdr.n_dft);
        ofs.write((const char *) ckpt.data_spec.data(), hdr.n_spec);
        ofs.flush();
        ok = (bool) ofs;
    }

    std::error_code ec;
    if (ok) {
        std::filesystem::rename(path_tmp, path, ec);
        ok = !ec;
    }
    if (!ok) {
        std::filesystem::remove(path_tmp, ec);
        SRV_WRN("failed to spill context checkpoint to '%s'\n", path.string().c_str());
        return false;
    }

    entry e;
    e.key      = key;
    e.n_tokens = ckpt.n_tokens;
    e.pos_min  = ckpt.pos_min;
    e.pos_max  = ckpt.pos_max;
    e.size     = n_file;
    e.used     = ++n_used;
    e.path     = path.string();
    list.push_back(std::move(e));
    disk_bytes += n_file;

    SRV_INF("spilled context checkpoint (n_tokens = %" PRId64 ", pos_min = %d, pos_max = %d, %.3f MiB, %.2f ms), %zu on disk, %.3f MiB\n",
            ckpt.n_tokens, ckpt.pos_min, ckpt.pos_max, n_file / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
            list.size(), size() / (1024.0 * 1024.0));

    return true;
}

bool server_ckpt_spill::load(const entry & e, const llama_tokens & tokens, common_prompt_checkpoint & out) {
    GGML_ASSERT(&e >= list.data() && &e < list.data() + list.size());
    const size_t i = &e - list.data();

    const int64_t t_start = ggml_time_us();

    const char * why = nullptr;

    spill_header hdr = {};
    common_prompt_checkpoint c;

    std::ifstream ifs(std::filesystem::u8path(e.path), std::ios::binary | std::ios::ate);
    const size_t n_file = ifs ? (size_t) ifs.tellg() : 0;

    if (!ifs || n_file != e.size || !ifs.seekg(0)) {
        why = "missing or wrong size";
    } else if (!ifs.read((char *) &hdr, sizeof(hdr))) {
        why = "short header";
    } else if (hdr.magic != SPILL_MAGIC || hdr.version != SPILL_VERSION) {
        why = "bad magic or version";
    } else if (hdr.ident != ident) {
        why = "model or context mismatch";
    } else if (hdr.key != e.key || hdr.n_tokens != e.n_tokens || hdr.pos_min != e.pos_min || hdr.pos_max != e.pos_max ||
               (int64_t) tokens.size() < hdr.n_tokens) {
        why = "entry mismatch";
    } else if (!spill_sizes_fit(hdr, n_file)) {
        why = "payload size mismatch";
    } else if ((why = spill_compare_prefix(ifs, tokens.data(), hdr.n_tokens)) == nullptr) {
        c.data_tgt.resize(hdr.n_tgt);
        c.data_dft.resize(hdr.n_dft);
        c.data_spec.resize(hdr.n_spec);
        if (!ifs.read((char *) c.data_tgt.data(),  hdr.n_tgt) ||
            !ifs.read((char *) c.data_dft.data(),  hdr.n_dft) ||
            !ifs.read((char *) c.data_spec.data(), hdr.n_spec)) {
            why = "short read";
        } else if (spill_checksum(hdr, tokens.data(), c) != hdr.checksum) {
            why = "checksum mismatch";
        }
    }

    if (why) {
        SRV_WRN("rejected spilled context checkpoint '%s' (n_tokens = %" PRId64 "): %s - removed\n", e.path.c_str(), e.n_tokens, why);
        if (ifs.is_open()) {
            ifs.close();
        }
        erase(i);
        return false;
    }

    c.n_tokens = hdr.n_tokens;
    c.pos_min  = hdr.pos_min;
    c.pos_max  = hdr.pos_max;
    c.id_task  = -1; // not created by a task: a failed restore falls back to re-processing

    out = std::move(c);

    list[i].used = ++n_used;

    SRV_INF("read spilled context checkpoint (n_tokens = %" PRId64 ", %.3f MiB) in %.2f ms\n",
            out.n_tokens, n_file / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0);

    return true;
}

uint64_t server_ckpt_spill_ident(const llama_context * ctx_tgt, const llama_context * ctx_dft) {
    uint64_t h = server_ckpt_spill::hash_bytes(0, "quasar-ckpt-spill", 17);

    const uint32_t state_version = LLAMA_STATE_SEQ_VERSION;
    h = server_ckpt_spill::hash_bytes(h, &state_version, sizeof(state_version));

    for (const llama_context * ctx : { ctx_tgt, ctx_dft }) {
        if (ctx == nullptr) {
            h = server_ckpt_spill::hash_bytes(h, "none", 4);
            continue;
        }
        const llama_model * model = llama_get_model(ctx);

        char desc[256] = {};
        llama_model_desc(model, desc, sizeof(desc));

        const uint64_t vals[] = {
            llama_model_size(model),
            llama_model_n_params(model),
            (uint64_t) llama_model_n_layer(model),
            (uint64_t) llama_model_n_embd(model),
            (uint64_t) llama_n_ctx_seq(ctx),
        };
        h = server_ckpt_spill::hash_bytes(h, desc, strlen(desc));
        h = server_ckpt_spill::hash_bytes(h, vals, sizeof(vals));
    }

    return h;
}
