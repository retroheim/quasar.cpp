import pytest
from utils import *

# We use a F16 MOE gguf as main model, and q4_0 as draft model

server = ServerPreset.stories15m_moe()

MODEL_DRAFT_FILE_URL = "https://huggingface.co/ggml-org-dev/tiny-llamas/resolve/main/stories15M-q4_0.gguf"

def create_server():
    global server
    server = ServerPreset.stories15m_moe()
    # set default values
    server.model_draft = download_file(MODEL_DRAFT_FILE_URL)
    server.spec_type = "draft-simple"
    server.spec_draft_n_min = 4
    server.spec_draft_n_max = 8
    server.fa = "off"


@pytest.fixture(autouse=True)
def fixture_create_server():
    return create_server()


def test_with_and_without_draft():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 16,
        "return_tokens": True,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()

    # create new server with draft model
    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    tokens_draft = res.body["tokens"]

    assert tokens_no_draft == tokens_draft

    server.stop()
    create_server()
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.0] * server.spec_draft_n_max
    server.start()
    res = server.make_request("POST", "/completion", data=request)

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == 0
    assert res.body["tokens"] == tokens_no_draft


def test_draft_acceptance_floor():
    # The other tests check that drafting happens, not that drafts are accepted.
    # This drafter/target pair is mismatched on purpose, so accept is only 15-17%.
    global server
    server.start()
    for prompt in [
        "I believe the meaning of life is",
        "Once upon a time there was a little girl who",
    ]:
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 64,
        })
        assert res.status_code == 200
        draft_n = res.body["timings"]["draft_n"]
        draft_n_accepted = res.body["timings"]["draft_n_accepted"]
        assert draft_n > 0, f"nothing was drafted for {prompt!r}"
        accept_rate = draft_n_accepted / draft_n
        assert accept_rate > 0.05, (
            f"draft acceptance collapsed to {100 * accept_rate:.2f}% "
            f"({draft_n_accepted}/{draft_n}) for {prompt!r}"
        )


def test_stop_inside_draft_same_cache_as_without_draft():
    global server
    prompt = "I believe the meaning of life is"
    request = {
        "prompt": prompt,
        "temperature": 0.0,
        "n_predict": 32,
    }

    def get_cache_state(content):
        res = []
        for word in dict.fromkeys(content.split()):
            stopped = server.make_request("POST", "/completion", data={**request, "stop": [" " + word]})
            assert stopped.status_code == 200
            # the next request continues the text, so it reuses the tokens cached by the stopped one
            nxt = server.make_request("POST", "/completion", data={**request, "prompt": prompt + content, "n_predict": 1})
            assert nxt.status_code == 200
            res.append((word, stopped.body["tokens_cached"], nxt.body["timings"]["cache_n"]))
        return res

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    content = res.body["content"]
    state_no_draft = get_cache_state(content)
    server.stop()

    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["content"] == content
    assert res.body["timings"]["draft_n_accepted"] > 0
    state_draft = get_cache_state(content)

    assert state_draft == state_no_draft


def test_different_draft_min_draft_max():
    global server
    test_values = [
        (1, 2),
        (1, 4),
        (4, 8),
        (4, 12),
        (8, 16),
    ]
    last_content = None
    for draft_min, draft_max in test_values:
        server.stop()
        server.spec_draft_n_min = draft_min
        server.spec_draft_n_max = draft_max
        server.start()
        res = server.make_request("POST", "/completion", data={
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
            "n_predict": 16,
        })
        assert res.status_code == 200
        if last_content is not None:
            assert last_content == res.body["content"]
        last_content = res.body["content"]


def test_synth_is_deterministic():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [0.75 ** (i + 1) for i in range(server.spec_draft_n_max)]
    server.start()

    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.2,
        "top_k": 5,
        "seed": 4242,
        "n_predict": 32,
    }
    responses = [server.make_request("POST", "/completion", data=request) for _ in range(2)]

    for res in responses:
        assert res.status_code == 200
        assert res.body["timings"]["draft_n"] > 0
    assert responses[0].body["timings"]["draft_n"] == responses[1].body["timings"]["draft_n"]
    assert responses[0].body["timings"]["draft_n_accepted"] == responses[1].body["timings"]["draft_n_accepted"]


def test_synth_ignores_target_tokens():
    global server
    assert server.spec_draft_n_max is not None
    server.spec_synth_rates = [1.0] * server.spec_draft_n_max
    server.start()

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 32,
    })

    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["timings"]["draft_n_accepted"] == res.body["timings"]["draft_n"]

    res = server.make_request("POST", "/completion", data={
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 6,
        "grammar": 'root ::= "a"{5,5}',
    })
    assert res.status_code == 200, res.body

    res = server.make_request("POST", "/completion", data={
        "prompt": "Respond with only: OK",
        "temperature": 0.0,
        "seed": 4242,
        "n_predict": 64,
        "ignore_eos": True,
    })
    assert res.status_code == 200, res.body
    assert res.body["tokens_predicted"] == 64
    assert res.body["stop_type"] == "limit"


def test_draft_n_ubatch_smaller_than_target():
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
    }

    # draft with the default ubatch size of the draft context
    server.start()
    res_default = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_default.status_code == 200
    assert res_default.body["timings"]["draft_n"] > 0

    # a smaller draft ubatch splits the draft batches into more ubatches, but must not change the result
    server.spec_draft_n_ubatch = 8
    server.start()
    res_small = server.make_request("POST", "/completion", data=request)
    server.stop()
    assert res_small.status_code == 200
    assert res_small.body["timings"]["draft_n"] > 0
    assert res_small.body["tokens"] == res_default.body["tokens"]


def test_draft_window_keeps_output():
    # a 64-row draft window with a longer prompt: every batch trims the draft context (the trim path),
    # drafting goes on, and the greedy output is the same as without the window
    global server
    request = {
        "prompt": "Once upon a time there was a little girl named Lily. " * 12,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 32,
        "return_tokens": True,
    }
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    tokens_full = res.body["tokens"]
    server.stop()

    server.spec_draft_window = 64
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_full


def test_slot_ctx_not_exceeded():
    global server
    server.n_ctx = 256
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0


def test_with_ctx_shift():
    global server
    server.n_ctx = 256
    server.enable_ctx_shift = True
    server.start()
    res = server.make_request("POST", "/completion", data={
        "prompt": "Hello " * 248,
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 256,
        "speculative.p_min": 0.0,
    })
    assert res.status_code == 200
    assert len(res.body["content"]) > 0
    assert res.body["tokens_predicted"] == 256
    assert res.body["truncated"] == True


@pytest.mark.parametrize("n_slots,n_requests", [
    (1, 2),
    (2, 2),
])
def test_multi_requests_parallel(n_slots: int, n_requests: int):
    global server
    server.n_slots = n_slots
    server.start()
    tasks = []
    for _ in range(n_requests):
        tasks.append((server.make_request, ("POST", "/completion", {
            "prompt": "I believe the meaning of life is",
            "temperature": 0.0,
            "top_k": 1,
        })))
    results = parallel_function_calls(tasks)
    for res in results:
        assert res.status_code == 200
        assert match_regex("(wise|kind|owl|answer)+", res.body["content"])


def test_draft_token_probs():
    # tokens accepted from the draft must carry the target model's probabilities,
    # same as without speculative decoding (#24271)
    global server
    request = {
        "prompt": "I believe the meaning of life is",
        "temperature": 0.0,
        "top_k": 1,
        "n_predict": 16,
        "n_probs": 4,
    }

    server.model_draft = None  # disable draft model
    server.spec_type = None
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    probs_no_draft = res.body["completion_probabilities"]
    server.stop()

    create_server()
    server.start()
    res = server.make_request("POST", "/completion", data=request)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    probs_draft = res.body["completion_probabilities"]

    assert len(probs_draft) == len(probs_no_draft)
    for tok_draft, tok_no_draft in zip(probs_draft, probs_no_draft):
        assert tok_draft["id"] == tok_no_draft["id"]
        assert len(tok_draft["top_logprobs"]) == len(tok_no_draft["top_logprobs"])
        assert abs(tok_draft["logprob"] - tok_no_draft["logprob"]) < 0.25
    # real logprobs are not all exactly 0.0 (prob 1.0)
    assert any(tok["logprob"] < -1e-4 for tok in probs_draft)


@pytest.mark.parametrize("spec_type", ["draft-mtp", "draft-mtp-adaptive"])
def test_mtp_draft_matches_target(spec_type: str):
    # greedy tokens are identical with and without the MTP head of small-test, and the draft is actually used
    global server
    server = ServerPreset.small_test()
    server.start()
    req = {"prompt": "<|im_start|>user\nList three colors.<|im_end|>\n<|im_start|>assistant\n", "n_predict": 48,
           "temperature": 0.0, "top_k": 1, "return_tokens": True, "cache_prompt": False, "id_slot": 0}
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    tokens_no_draft = res.body["tokens"]
    server.stop()
    server.spec_type = spec_type
    server.start()
    res = server.make_request("POST", "/completion", data=req)
    assert res.status_code == 200
    assert res.body["timings"]["draft_n"] > 0
    assert res.body["tokens"] == tokens_no_draft
    if spec_type == "draft-mtp-adaptive":
        repeat = server.make_request("POST", "/completion", data=req)
        assert repeat.status_code == 200
        assert repeat.body["tokens"] == tokens_no_draft
        assert repeat.body["timings"]["draft_n"] == res.body["timings"]["draft_n"]


@pytest.mark.parametrize("n_max,p_stop,max_batch", [(3, "0", "0"), (7, "0.45", "0"), (7, "0", "8")])
def test_mtp_two_slots_match_single_slot(monkeypatch, n_max: int, p_stop: str, max_batch: str):
    # two active slots: same tokens and same acceptance as one slot alone
    # with p_stop the drafts of both slots end together: other draft lengths than alone, same tokens
    # with max_batch 8 one slot drafts 7 tokens and two slots draft 3 each: same tokens
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MAX_SLOTS", "2")
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_P_STOP", p_stop)
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MAX_BATCH", max_batch)
    global server
    server = ServerPreset.small_test()
    server.spec_type = "draft-mtp"
    server.spec_draft_n_max = n_max
    server.n_slots = 2
    server.kv_unified = True
    server.start()

    def complete(prompts):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompts,
            "n_predict": 96, "temperature": 0.0, "top_k": 1, "return_tokens": True, "ignore_eos": True, "cache_prompt": False,
        })
        assert res.status_code == 200
        bodies = res.body if isinstance(res.body, list) else [res.body]
        return [(b["tokens"], b["timings"]["draft_n"], b["timings"]["draft_n_accepted"]) for b in bodies]

    prompts = [f"<|im_start|>user\nList three {t}.<|im_end|>\n<|im_start|>assistant\n" for t in ("colors", "animals that can swim")]
    alone = [complete(p)[0] for p in prompts]
    # greedy drafting is deterministic, also where p_stop ends the draft (a fresh server's first request may differ)
    warm = [complete(p)[0] for p in prompts]
    assert [complete(p)[0] for p in prompts] == warm
    # one request with both prompts: both slots start in the same server step, so they really generate together
    together = complete(prompts)
    print("drafted, accepted:", [r[1:] for r in alone], [r[1:] for r in together])
    assert all(n_accepted > 0 for _, _, n_accepted in alone)
    assert [r[0] for r in together] == [r[0] for r in alone]
    if max_batch != "0":
        assert all(t[1] < a[1] for t, a in zip(together, alone))
    elif p_stop == "0":
        assert together == alone
    else:
        # n_predict - n_accepted steps, most drafts end before n_max tokens
        assert all(n_draft < (96 - n_accepted) * n_max // 2 for _, n_draft, n_accepted in alone)


def test_mtp_chain_one_active_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS", "0")
    monkeypatch.setenv("LLAMA_ARG_N_GPU_LAYERS_DRAFT", "0")
    monkeypatch.setenv("LLAMA_MTP_DRAFT_HEAD_OFF", "1")
    monkeypatch.setenv("LLAMA_MTP_CHAIN_GPU_EMBD", "1")
    # Three verification rows leave room for the sampled token and two draft steps.
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MAX_BATCH", "3")
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_P_MIN", "0")
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_P_STOP", "0")
    log = tmp_path / "chain.jsonl"
    request = {"prompt": "List three colors.", "id_slot": 1, "n_predict": 12, "ignore_eos": True,
               "temperature": 0.0, "top_k": 1, "return_tokens": True, "cache_prompt": False}
    results = []
    for chain, eager in (("0", True), ("0", False), ("1", False)):
        if eager:
            monkeypatch.setenv("LLAMA_MTP_EAGER_CATCHUP", "1")
        else:
            monkeypatch.delenv("LLAMA_MTP_EAGER_CATCHUP", raising=False)
        monkeypatch.setenv("LLAMA_MTP_CHAIN", chain)
        monkeypatch.setenv("LLAMA_MTP_DRAFT_LOG", str(log))
        server = ServerPreset.small_test()
        server.n_gpu_layer = 0
        server.spec_type = "draft-mtp"
        server.spec_draft_n_max = 3
        server.kv_unified = True
        server.fa = "on"
        # CPU exercises the host fallback. Its one-time lookup decision must precede the first request.
        startup = tmp_path / "server.log"
        server.log_path = str(startup)
        server.debug = True
        server.start()
        marker = "MTP chain: no device copy of token_embd"
        try:
            assert startup.read_text().count(marker) == int(chain)
            res = server.make_request("POST", "/completion", data=request)
            if eager:
                repeat = server.make_request("POST", "/completion", data=request)
            # Windows can terminate the server without flushing its C streams.
            rows = [json.loads(line) for line in log.read_text().splitlines() if line]
        finally:
            server.stop()
        assert startup.read_text().count(marker) == int(chain)
        assert res.status_code == 200 and res.body["id_slot"] == 1
        log.unlink()
        if eager:
            # A fresh prompt on a reused slot must start with the same draft state.
            assert repeat.status_code == 200 and repeat.body["tokens"] == res.body["tokens"]
            starts = [i for i, row in enumerate(rows) if "begin" in row]
            assert len(starts) == 2
            assert rows[:starts[1]] == rows[starts[1]:]
            rows = rows[:starts[1]]
        drafts = [r for r in rows if "c" in r]
        assert any(r.get("chain") for r in drafts) == (chain == "1")
        assert drafts and max(r["d"] for r in drafts) == 1
        results.append((res.body["tokens"], [(r["pos"], r["c"][0][0]) for r in drafts]))
    assert results[0] == results[1] == results[2]


def test_mtp_with_ngram_copies_matches_plain(monkeypatch):
    # copies of up to 15 tokens next to MTP drafts of up to 7, one and two active slots: same tokens as without drafts
    text = " ".join(f"item {i} is {c}," for i, c in enumerate(["red", "green", "blue", "black", "white", "brown"]))
    prompt = f"<|im_start|>user\nRepeat: {text}<|im_end|>\n<|im_start|>assistant\n{text} {text} item 0 is"

    def run(spec: bool):
        global server
        server = ServerPreset.small_test()
        server.n_slots = 2
        server.kv_unified = True
        if spec:
            monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MAX_BATCH", "8")
            monkeypatch.setenv("LLAMA_ARG_SPEC_NGRAM_MAX_BATCH", "16")
            server.spec_type = "draft-mtp,ngram-mod"
            server.spec_draft_n_max = 7
        server.start()

        def complete(id_slot):
            res = server.make_request("POST", "/completion", data={
                "prompt": prompt, "n_predict": 96, "temperature": 0.0, "top_k": 1, "return_tokens": True, "ignore_eos": True, "cache_prompt": False, "id_slot": id_slot,
            })
            assert res.status_code == 200
            return res.body["tokens"], res.body["timings"].get("draft_n_accepted", 0)

        res = [complete(0)] + parallel_function_calls([(complete, (i,)) for i in range(2)])
        server.stop()
        return res

    plain, spec = run(False), run(True)
    print("accepted:", [r[1] for r in spec])
    assert [r[0] for r in spec] == [r[0] for r in plain]
    assert all(r[1] > 0 for r in spec)


@pytest.mark.parametrize("max_batch,ngram_max_batch,drafts", [("8", "1", False), ("1", "8", True)])
def test_ngram_max_batch_has_its_own_allowance(monkeypatch, max_batch: str, ngram_max_batch: str, drafts: bool):
    # a batch of 1 leaves no room for a draft: that switches off the drafter it limits, and only that one
    monkeypatch.setenv("LLAMA_ARG_SPEC_DRAFT_MAX_BATCH", max_batch)
    monkeypatch.setenv("LLAMA_ARG_SPEC_NGRAM_MAX_BATCH", ngram_max_batch)
    global server
    server = ServerPreset.small_test()
    server.spec_type = "ngram-mod"
    server.start()
    text = " ".join(f"item {i} is {c}," for i, c in enumerate(["red", "green", "blue", "black", "white", "brown"]))
    res = server.make_request("POST", "/completion", data={
        "prompt": f"<|im_start|>user\nRepeat: {text}<|im_end|>\n<|im_start|>assistant\n{text} {text} item 0 is",
        "n_predict": 96, "temperature": 0.0, "top_k": 1, "ignore_eos": True,
    })
    assert res.status_code == 200
    assert (res.body["timings"].get("draft_n", 0) > 0) == drafts
