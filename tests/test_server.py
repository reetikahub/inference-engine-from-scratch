"""The server end to end, over real HTTP: concurrent streaming clients each get the same text as running their
prompt alone, a disconnecting client is aborted, and bad requests get a 400.

The server runs in a background thread on a free port, with a small max_num_seqs so that some requests queue
and join a batch that's already decoding.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from engine.engine import Engine
from engine.server import Detokenizer

from tests.conftest import WEIGHTS

pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")

PROMPTS = ["The key idea behind paged attention is",
           "def fibonacci(n):",
           "In 1969, the first humans to walk on the Moon were",
           "The three primary colors are red,"]
MAX_TOKENS = [24, 16, 20, 12]


def expected(app, prompt, max_tokens):
    """The same request run alone through a fresh engine on the server's model."""
    tok = app.state.tokenizer
    engine = Engine(app.state.engine.engine.model, num_blocks=64, block_size=16)
    out = engine.generate([tok(prompt).input_ids], max_tokens)[0]
    return tok.decode(out, skip_special_tokens=True)


def stream(url, prompt, max_tokens):
    """One streaming request. Returns the text deltas, the finish reason and the usage chunk."""
    deltas, reason, usage = [], None, None
    payload = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "stream": True,
               "stream_options": {"include_usage": True}}
    with httpx.stream("POST", f"{url}/v1/completions", json=payload, timeout=120) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line.removeprefix("data: "))
            if chunk["choices"]:
                deltas.append(chunk["choices"][0]["text"])
                reason = chunk["choices"][0]["finish_reason"] or reason
            else:
                usage = chunk["usage"]
    return deltas, reason, usage


def test_concurrent_streams_match_alone(server):
    app, url = server
    with ThreadPoolExecutor(len(PROMPTS)) as pool:
        results = list(pool.map(stream, [url] * len(PROMPTS), PROMPTS, MAX_TOKENS))
    for prompt, n, (deltas, reason, usage) in zip(PROMPTS, MAX_TOKENS, results):
        assert "".join(deltas) == expected(app, prompt, n)
        assert len(deltas) > 1                          # it really streamed, not one chunk at the end
        assert reason in ("stop", "length")
        assert usage["completion_tokens"] <= n and usage["prompt_tokens"] > 0
    assert app.state.engine.engine.blocks.num_free_blocks == 64


def test_non_streaming(server):
    app, url = server
    r = httpx.post(f"{url}/v1/completions", json={"prompt": PROMPTS[0], "max_tokens": 10, "temperature": 0},
                   timeout=120)
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["text"] == expected(app, PROMPTS[0], 10)
    assert body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 10


def test_disconnect_aborts_the_request(server):
    app, url = server
    payload = {"prompt": PROMPTS[1], "max_tokens": 500, "temperature": 0, "stream": True}
    with httpx.stream("POST", f"{url}/v1/completions", json=payload, timeout=120) as r:
        next(r.iter_lines())                            # the first token arrived; now hang up
    scheduler = app.state.engine.engine.scheduler
    deadline = time.time() + 10
    while scheduler.has_work() and time.time() < deadline:
        time.sleep(0.05)
    assert not scheduler.has_work()                     # long before 500 tokens could have been generated
    assert app.state.engine.engine.blocks.num_free_blocks == 64


def test_bad_requests(server):
    _, url = server
    r = httpx.post(f"{url}/v1/completions", json={"prompt": "hi", "max_tokens": 0})
    assert r.status_code == 400 and "never run" in r.json()["error"]["message"]
    r = httpx.post(f"{url}/v1/completions", json={"prompt": "hi", "max_tokens": 5000})   # more than 64 blocks
    assert r.status_code == 400


def test_detokenizer_holds_back_partial_characters(server):
    """An emoji is several byte-level tokens: nothing is sent until the whole character has arrived."""
    tok = server[0].state.tokenizer
    ids = tok("ok 🚀 done", add_special_tokens=False).input_ids
    detok = Detokenizer(tok)
    deltas = [detok.add([i]) for i in ids]
    assert "".join(deltas) == "ok 🚀 done"
    assert all("�" not in d for d in deltas)
