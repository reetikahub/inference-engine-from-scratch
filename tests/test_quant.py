"""Day 22: weight-only int8 (engine/quant.py).

Three layers of checks:
    1. quantize_per_channel: the int8 values, the scales, and the error bound, row by row
    2. Int8Linear: same output as the dequantized weight would give, in x's dtype, with int8 storage
    3. quantize_model: a tiny random Qwen3 has every decoder Linear swapped and still runs through the engine;
       the real 0.6B keeps its next-token predictions
"""
from pathlib import Path

import pytest
import torch
from torch import nn

from engine.engine import Engine
from engine.model import Config, Qwen3, load
from engine.quant import Int8Linear, quantize_model, quantize_per_channel, weight_bytes


def test_quantize_values():
    torch.manual_seed(0)
    w = torch.randn(64, 200) * torch.rand(64, 1) * 3                 # rows on different scales
    q, scale = quantize_per_channel(w)
    assert q.dtype == torch.int8 and q.shape == w.shape
    assert scale.dtype == torch.float32 and scale.shape == (64,)
    torch.testing.assert_close(scale, w.abs().amax(1) / 127)
    assert q.abs().amax(1).eq(127).all()                             # each row's largest weight maps to +-127
    assert q.min() >= -127
    err = (q.float() * scale[:, None] - w).abs()
    assert (err <= scale[:, None] / 2 + 1e-6).all()                  # rounding: at most half a step


def test_quantize_rounds_to_nearest():
    w = torch.tensor([[127.0, 0.4, 0.6, -0.6, -1.5, 2.5]])          # scale 1: q is just round(w)
    q, scale = quantize_per_channel(w)
    assert scale.item() == 1.0
    assert q.tolist() == [[127, 0, 1, -1, -2, 2]]                    # torch.round: half to even


def test_zero_row():
    w = torch.randn(3, 16)
    w[1] = 0
    q, scale = quantize_per_channel(w)
    assert torch.isfinite(scale).all() and scale[1] > 0
    assert q[1].eq(0).all()
    assert not (q.float() * scale[:, None]).isnan().any()


def test_outlier_only_affects_its_row():
    """Per channel: an outlier in row 0 must not change how row 1 is quantized."""
    torch.manual_seed(0)
    w = torch.randn(2, 100)
    q_alone, s_alone = quantize_per_channel(w[1:])
    w[0, 5] = 1000.0
    q, scale = quantize_per_channel(w)
    assert torch.equal(q[1:], q_alone) and torch.equal(scale[1:], s_alone)


def make_linear(i=256, o=96, seed=0):
    torch.manual_seed(seed)
    lin = nn.Linear(i, o, bias=False)
    nn.init.normal_(lin.weight, std=0.02)
    return lin


def test_int8_linear_storage():
    lin = make_linear()
    layer = Int8Linear.from_linear(lin)
    assert layer.weight.dtype == torch.int8 and layer.weight.shape == lin.weight.shape
    assert list(layer.parameters()) == []                           # buffers only
    assert set(layer.state_dict()) == {"weight", "scale"}
    assert weight_bytes(layer) == 96 * 256 + 96 * 4                  # 1 byte per weight + 4 per row


def test_int8_linear_matches_dequantized_weight():
    """(x @ q^T) * scale is the same as x @ (q * scale)^T: the scale factors out of the sum."""
    lin = make_linear()
    layer = Int8Linear.from_linear(lin)
    x = torch.randn(5, 7, 256)                                       # any leading dims
    dequant = layer.weight.float() * layer.scale[:, None]
    y = layer(x)
    assert y.shape == (5, 7, 96) and y.dtype == torch.float32
    torch.testing.assert_close(y, x @ dequant.T, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_int8_linear_close_to_original(dtype):
    lin = make_linear().to(dtype)
    layer = Int8Linear.from_linear(lin)
    x = torch.randn(32, 256, dtype=dtype)
    y, ref = layer(x), lin(x)
    assert y.dtype == dtype                                          # output in the activations' dtype
    rel = (y.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 0.02, rel


CFG = Config(vocab=97, d=64, layers=2, heads=4, kv_heads=2, head_dim=16, ffn=128, rope_base=10_000.0, max_pos=256,
             eps=1e-6, tie=True)
LINEARS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    model = Qwen3(CFG)
    for p in model.parameters():
        nn.init.normal_(p, std=0.05) if p.dim() > 1 else nn.init.ones_(p)
    return model.eval()


def test_quantize_model_swaps_decoder_linears(tiny):
    embed = tiny.embed_tokens.weight
    out = quantize_model(tiny)
    assert out is tiny                                               # in place, and returned
    for name, module in tiny.named_modules():
        if name.split(".")[-1] in LINEARS:
            assert isinstance(module, Int8Linear), name
        assert type(module) is not nn.Linear or name == "lm_head", name
    assert isinstance(tiny.lm_head, nn.Linear)                       # skipped by default...
    assert tiny.lm_head.weight is tiny.embed_tokens.weight is embed  # ...and still tied to the embedding


def test_quantize_model_bytes(tiny):
    """fp32 -> int8 saves 3 bytes per weight and adds a 4-byte scale per output row."""
    before = weight_bytes(tiny)
    quantize_model(tiny)
    rows = 64 + 32 + 32 + 64 + 128 + 128 + 64                         # out features of q, k, v, o, gate, up, down
    weights = 64 * 64 + 2 * 32 * 64 + 64 * 64 + 3 * 64 * 128
    assert before - weight_bytes(tiny) == CFG.layers * (weights * 3 - rows * 4)


def test_quantize_model_skip(tiny):
    quantize_model(tiny, skip=("lm_head", "down_proj"))
    assert isinstance(tiny.layers[0].mlp.down_proj, nn.Linear)
    assert isinstance(tiny.layers[0].mlp.up_proj, Int8Linear)


def test_quantized_model_close(tiny):
    tokens = torch.randint(0, CFG.vocab, (40,))
    positions = torch.arange(40)
    ref = tiny(tokens, positions)
    quantize_model(tiny)
    out = tiny(tokens, positions)
    rel = (out - ref).norm() / ref.norm()
    assert rel < 0.02, rel


def test_engine_runs_quantized(tiny):
    """The paged path (cache, block tables, split step) works unchanged on a quantized model: the engine's greedy
    outputs equal rerunning the full sequence with no cache, on the same quantized model."""
    quantize_model(tiny)
    torch.manual_seed(1)
    prompts = [torch.randint(0, CFG.vocab, (n,)).tolist() for n in (5, 9, 3)]
    engine = Engine(tiny, num_blocks=32, block_size=4)
    outputs = engine.generate(prompts, max_tokens=6)
    for prompt, output in zip(prompts, outputs):
        tokens = list(prompt)
        for _ in range(6):
            logits = tiny(torch.tensor(tokens), torch.arange(len(tokens)))
            tokens.append(logits[-1].argmax().item())
        assert output == tokens[len(prompt):]


WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"


@pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")
def test_qwen3_0_6b_keeps_its_predictions():
    """On real weights, int8 should pick the same next token as fp32 almost everywhere on ordinary text."""
    from transformers import AutoTokenizer

    text = ("The Moon is Earth's only natural satellite. It orbits at an average distance of about 384,000 "
            "kilometres, roughly thirty times the diameter of Earth, and always shows the same face to it because "
            "its rotation is tidally locked. The Moon's gravity produces the tides of Earth's oceans.")
    tokens = torch.tensor(AutoTokenizer.from_pretrained(WEIGHTS)(text).input_ids)
    positions = torch.arange(len(tokens))
    model = load(WEIGHTS, torch.float32)
    with torch.no_grad():
        ref = model(tokens, positions)
        quantize_model(model)
        out = model(tokens, positions)
    agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
    assert agree >= 0.9, agree
