#pragma once

// quasar: host prompt cache helpers
// ideas from ik_llama.cpp (Iwan Kawrakow): PR #2641 (checkpoint trim)

#include "common.h"

#include <list>

struct server_prompt_cache;

// mark checkpoints to drop until at least n_over bytes are freed, oldest first
// the prompt-end checkpoint (largest n_tokens) goes last, and never when keep_end is set
// returns the bytes freed; drop is resized to ckpts.size()
size_t server_prompt_checkpoints_pick_drop(const std::list<common_prompt_checkpoint> & ckpts, size_t n_over, bool keep_end, std::vector<bool> & drop);

// copy of ckpts without the entries marked in drop (an empty drop keeps all)
std::list<common_prompt_checkpoint> server_prompt_checkpoints_copy_kept(const std::list<common_prompt_checkpoint> & ckpts, const std::vector<bool> & drop);

// drop context checkpoints until size() + size_reserve fits in limit_size: oldest state first, oldest checkpoint first
// the prompt-end checkpoint (largest n_tokens) of each state is kept, it is the restore point of the next turn
void server_prompt_cache_trim_checkpoints(server_prompt_cache & cache, size_t size_reserve);
