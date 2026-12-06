"""The engine end to end: with continuous batching and a small cache that forces requests to queue, every
request's output must equal generating it alone with no cache. Also checks the sampler on its own."""
from pathlib import Path

import pytest
import torch
from transformers import AutoTokenizer

from engine.engine import Engine, sample
from engine.model import load


def test_sample_temperature_zero_is_greedy():
    logits = torch.randn(4, 50)
    out = sample(logits, torch.zeros(4), torch.ones(4))
    assert torch.equal(out, logits.argmax(-1))


def test_sample_tiny_top_p_is_greedy():
    logits = torch.randn(4, 50)
    out = sample(logits, torch.ones(4), torch.full((4,), 1e-6))
    assert torch.equal(out, logits.argmax(-1))


def test_sample_top_p_keeps_only_the_nucleus():
    """Probabilities 0.5, 0.3, 0.2. top_p 0.7 keeps the first two (0.5 < 0.7 <= 0.8); the third is never drawn,
    and the first two come out about 5:3."""
    logits = torch.tensor([0.5, 0.3, 0.2]).log().repeat(20_000, 1)
    out = sample(logits, torch.ones(20_000), torch.full((20_000,), 0.7), torch.Generator().manual_seed(0))
    counts = torch.bincount(out, minlength=3)
    assert counts[2] == 0
    assert abs(counts[0] / counts[:2].sum() - 0.5 / 0.8) < 0.02


WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"
needs_weights = pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")

PROMPTS = ["The key idea behind paged attention is",
           "def fibonacci(n):",
           "In 1969, the first humans to walk on the Moon were",
           "Hello",
           "The three primary colors are red,",
           "Water boils at a temperature of"]
MAX_TOKENS = [12, 8, 16, 5, 10, 12]


@pytest.fixture(scope="module")
def model():
    return load(WEIGHTS, torch.float32)


@pytest.fixture(scope="module")
def prompts():
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    return [tok(p).input_ids for p in PROMPTS]


def alone(model, tokens, n):
    """Greedy generation for one prompt, rerunning the full sequence each step with no cache."""
    tokens = list(tokens)
    with torch.no_grad():
        for _ in range(n):
            tokens.append(model(torch.tensor(tokens), torch.arange(len(tokens)))[-1].argmax().item())
    return tokens[-n:]


@needs_weights
def test_continuous_batching_matches_alone(model, prompts):
    # 16 blocks of 4 reserve room for only 2-3 of the 6 requests (their worst cases total 28 blocks), so the rest
    # wait, and each joins a batch that's still decoding when an earlier request finishes.
    engine = Engine(model, num_blocks=16, block_size=4, max_num_seqs=3, max_num_tokens=32)
    outputs = engine.generate(prompts, MAX_TOKENS)
    for p, n, out in zip(prompts, MAX_TOKENS, outputs):
        assert out == alone(model, p, n)
    assert engine.blocks.num_free_blocks == 16


@needs_weights
def test_stop_token(model, prompts):
    """Make the first token the 'alone' run produces a stop token: generation must end right there."""
    first = alone(model, prompts[0], 1)[0]
    engine = Engine(model, num_blocks=16, block_size=4, eos_token_ids=(first,))
    seq = engine.add_request(prompts[0], max_tokens=10)
    while engine.scheduler.has_work():
        engine.step()
    assert seq.output == [first] and seq.finish_reason == "stop"


@needs_weights
def test_prefix_caching_matches_alone(model, prompts):
    """Day 15's done-when: requests sharing a system prompt skip its cached tokens and still produce exactly
    what each produces alone. The first request fills the cache; the rest arrive after it finished."""
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    system = tok("You are a concise assistant. Answer every question in one short sentence.\n").input_ids
    shared = [system + p for p in prompts]              # token ids joined, so the prefix is exactly the same
    engine = Engine(model, num_blocks=64, block_size=4, max_num_seqs=3, max_num_tokens=64)
    first = engine.add_request(shared[0], MAX_TOKENS[0])
    while engine.scheduler.has_work():
        engine.step()
    rest = [engine.add_request(p, n) for p, n in zip(shared[1:], MAX_TOKENS[1:])]
    while engine.scheduler.has_work():
        engine.step()
    assert first.cached_prompt_tokens == 0
    for seq, p, n in zip([first] + rest, shared, MAX_TOKENS):
        assert seq.output == alone(model, p, n)
    assert all(seq.cached_prompt_tokens >= len(system) // 4 * 4 for seq in rest)
    assert engine.blocks.num_free_blocks == 64          # cached blocks are free: any request may evict them


@needs_weights
@pytest.mark.parametrize("prefix_caching", [False, True])
def test_chunked_prefill_matches_alone(model, prompts, prefix_caching):
    """Day 16's done-when: with a budget of 8 tokens a step, every prompt (system prompt + question, 20+ tokens)
    is prefilled in chunks next to other requests' decodes, and still produces exactly what it produces alone."""
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    system = tok("You are a concise assistant. Answer every question in one short sentence.\n").input_ids
    shared = [system + p for p in prompts]
    engine = Engine(model, num_blocks=64, block_size=4, max_num_seqs=3, max_num_tokens=8,
                    prefix_caching=prefix_caching, chunked_prefill=True)
    seqs = [engine.add_request(p, n) for p, n in zip(shared, MAX_TOKENS)]
    while engine.scheduler.has_work():
        engine.step()
    assert min(len(p) for p in shared) > 8               # every prompt really was chunked
    for seq, p, n in zip(seqs, shared, MAX_TOKENS):
        assert seq.output == alone(model, p, n)
    assert engine.blocks.num_free_blocks == 64


@needs_weights
@pytest.mark.parametrize("chunked_prefill, prefix_caching", [(False, False), (True, True)])
def test_preemption_matches_alone(model, prompts, chunked_prefill, prefix_caching):
    """Day 17's done-when: a cache far too small for 3 requests at once forces preemptions, and every recomputed
    request still produces exactly what it produces alone."""
    engine = Engine(model, num_blocks=10, block_size=4, max_num_seqs=3, max_num_tokens=32,
                    prefix_caching=prefix_caching, chunked_prefill=chunked_prefill, preemption=True)
    outputs = engine.generate(prompts, MAX_TOKENS)
    assert engine.scheduler.num_preemptions > 0
    for p, n, out in zip(prompts, MAX_TOKENS, outputs):
        assert out == alone(model, p, n)
    assert engine.blocks.num_free_blocks == 10
