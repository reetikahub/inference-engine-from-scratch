"""Check engine/model.py against Hugging Face's Qwen3: each piece on random inputs, then the whole model on a prompt."""
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as hf

from engine.model import MLP, Config, RMSNorm, apply_rope, load, rope_tables

WEIGHTS = Path(__file__).parent.parent / "weights" / "Qwen3-0.6B"
pytestmark = pytest.mark.skipif(not WEIGHTS.exists(), reason="download Qwen3-0.6B into weights/ first")


@pytest.fixture(scope="module")
def cfgs():
    return Config.from_pretrained(WEIGHTS), AutoConfig.from_pretrained(WEIGHTS)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm(cfgs, dtype):
    cfg, _ = cfgs
    ours, theirs = RMSNorm(cfg.d, cfg.eps), hf.Qwen3RMSNorm(cfg.d, eps=cfg.eps)
    w = torch.randn(cfg.d)
    ours.weight.data.copy_(w); theirs.weight.data.copy_(w)
    ours, theirs = ours.to(dtype), theirs.to(dtype)
    x = torch.randn(5, cfg.d, dtype=dtype) * 3
    assert torch.equal(ours(x), theirs(x))                    # same operations in the same order: bit-exact


def test_rope(cfgs):
    cfg, hf_cfg = cfgs
    positions = torch.tensor([0, 1, 2, 7, 500, 40000])        # arbitrary, out of order, as in a packed batch
    x = torch.randn(len(positions), cfg.heads, cfg.head_dim)
    cos, sin = rope_tables(cfg.head_dim, cfg.max_pos, cfg.rope_base)
    ours = apply_rope(x, cos, sin, positions)

    hf_cos, hf_sin = hf.Qwen3RotaryEmbedding(hf_cfg)(x, positions[None])   # each (1, N, head_dim)
    theirs, _ = hf.apply_rotary_pos_emb(x.transpose(0, 1)[None], x.transpose(0, 1)[None], hf_cos, hf_sin)
    torch.testing.assert_close(ours, theirs[0].transpose(0, 1), rtol=1e-5, atol=1e-5)


def test_mlp(cfgs):
    cfg, hf_cfg = cfgs
    ours, theirs = MLP(cfg), hf.Qwen3MLP(hf_cfg)
    ours.load_state_dict(theirs.state_dict())                # same parameter names
    x = torch.randn(5, cfg.d)
    torch.testing.assert_close(ours(x), theirs(x))


PROMPT = "The key idea behind paged attention is"


@pytest.fixture(scope="module")
def tokens():
    return AutoTokenizer.from_pretrained(WEIGHTS)(PROMPT, return_tensors="pt").input_ids[0]


def logits_pair(dtype, tokens):
    ours = load(WEIGHTS, dtype)
    theirs = AutoModelForCausalLM.from_pretrained(WEIGHTS, dtype=dtype, attn_implementation="eager").eval()
    with torch.no_grad():
        return ours, theirs, ours(tokens, torch.arange(len(tokens))), theirs(tokens[None]).logits[0]


def test_logits_float32(tokens):
    _, _, ours, theirs = logits_pair(torch.float32, tokens)
    torch.testing.assert_close(ours, theirs, rtol=1e-4, atol=1e-4)


def test_logits_bfloat16(tokens):
    """Every operation runs in the same order and precision as Hugging Face's eager path, so on the same
    device the bf16 logits are bit-identical. A one-bit difference here means an operation is out of order."""
    _, _, ours, theirs = logits_pair(torch.bfloat16, tokens)
    assert torch.equal(ours, theirs), f"max |diff| {(ours.float() - theirs.float()).abs().max():.3g}"


def test_greedy_generation(tokens):
    """No KV cache yet: every step reruns the whole sequence, as in L1's generate(use_cache=False)."""
    ours, theirs, _, _ = logits_pair(torch.float32, tokens)
    seq = tokens
    with torch.no_grad():
        for _ in range(20):
            nxt = ours(seq, torch.arange(len(seq)))[-1].argmax()
            seq = torch.cat([seq, nxt[None]])
        ref = theirs.generate(tokens[None], max_new_tokens=20, do_sample=False)[0]
    tok = AutoTokenizer.from_pretrained(WEIGHTS)
    print("ours:  ", repr(tok.decode(seq)))
    assert torch.equal(seq, ref[: len(seq)]), tok.decode(ref)
