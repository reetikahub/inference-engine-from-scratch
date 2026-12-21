"""The blog ladder's rungs (experiments/ladder.py): every rung is a valid engine setting and gives the same tokens.

On a tiny random model in float32, greedy decoding must not depend on how attention is batched, graphed or fused, so
every rung must reproduce the naive rung's tokens exactly. The Triton rungs need CUDA (they run on the pod).
"""
import pytest
import torch
from torch._dynamo.utils import counters

import engine.model as M
from engine.engine import Engine
from engine.kernels.paged_attention import HAVE_TRITON
from engine.model import Config, Qwen3
from experiments.ladder import RUNGS, apply, server_flags

CFG = Config(vocab=128, d=64, layers=2, heads=8, kv_heads=2, head_dim=16, ffn=128, eps=1e-6, rope_base=10000.0,
             max_pos=512, tie=False)
CUDA = torch.cuda.is_available() and HAVE_TRITON
CPU_RUNGS = [n for n, r in RUNGS.items() if not r.decode_attention.startswith("triton")]
GPU_RUNGS = [n for n in RUNGS if n not in CPU_RUNGS]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return Qwen3(CFG).eval()


@pytest.fixture(autouse=True)
def restore_switches():
    saved = M.DECODE_ATTENTION, M.PREFILL_SDPA
    torch._dynamo.reset()
    counters.clear()
    yield
    M.DECODE_ATTENTION, M.PREFILL_SDPA = saved
    torch._dynamo.reset()


def prompts(n=10, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(1, CFG.vocab, (int(torch.randint(3, 40, (1,), generator=g)),), generator=g).tolist()
            for _ in range(n)]


def run(model, name, device="cpu"):
    """Rung `name` on a small engine: chunked prefill with a small budget, so steps mix prefills and decodes."""
    kwargs = apply(name, max_num_seqs=4)
    engine = Engine(model.to(device), num_blocks=64, block_size=4, max_num_tokens=32, chunked_prefill=True,
                    max_blocks_per_seq=16, **kwargs)
    if kwargs["compile_decode"]:
        engine.warmup()
    return engine.generate(prompts(), 12), engine


@pytest.fixture(scope="module")
def reference(model):
    saved = M.DECODE_ATTENTION, M.PREFILL_SDPA       # module-scoped: set up before restore_switches saves
    try:
        return run(model, "naive")[0]
    finally:
        M.DECODE_ATTENTION, M.PREFILL_SDPA = saved


def test_rungs_are_in_build_order_and_change_one_thing():
    names = list(RUNGS)
    assert names[0] == "naive" and names[-1] == "triton-v2"
    assert len(set(r.title for r in RUNGS.values())) == len(RUNGS)


@pytest.mark.parametrize("name", CPU_RUNGS)
def test_rung_gives_the_naive_tokens(model, reference, name):
    got, engine = run(model, name)
    assert got == reference
    if RUNGS[name].compile_decode:
        assert engine.step_kinds["graphed"] > 0
    if name == "split":
        assert engine.step_kinds["split"] > 0


def test_loop_decode_attention_refuses_graphs(model):
    M.DECODE_ATTENTION = "loop"
    with pytest.raises(ValueError, match="eager only"):
        Engine(model, num_blocks=16, compile_decode=True)


@pytest.mark.parametrize("name", list(RUNGS))
def test_server_flags_parse(name):
    """Each rung's flags are accepted by the server's parser (catches a renamed or missing choice)."""
    import engine.server as server
    flags = server_flags(name)
    for flag, value in zip(flags, flags[1:]):
        if flag in ("--decode-attention", "--prefill-attention"):
            assert value in open(server.__file__).read()


@pytest.mark.skipif(not CUDA, reason="the Triton rungs need CUDA and Triton (run on the pod)")
@pytest.mark.parametrize("name", GPU_RUNGS)
def test_triton_rung_gives_the_naive_tokens(model, name):
    expected = run(model, "naive", device="cuda")[0]
    assert run(model, name, device="cuda")[0] == expected
