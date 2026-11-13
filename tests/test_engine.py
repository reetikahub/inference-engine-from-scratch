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
