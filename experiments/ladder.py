"""The blog post's ladder: each rung is today's engine with later features switched off, one change per rung.

The rungs are flags on the final code, not old commits: the server and benchmark only exist from Dec 3, and old
commits carry bugs fixed later, so a rung built from history would change more than one thing. The order follows
the order the features were built (except that split mixed steps and SDPA prefill, built together, are two rungs).

Every rung keeps the same scheduler settings (chunked prefill and prefix caching on, the same token budget and KV
blocks); only what's listed changes. Scheduler features get their own section in the post, with their own workloads.

    from experiments.ladder import RUNGS, apply, server_flags
    kwargs = apply("v2")                      # sets the model module's switches, returns Engine keyword arguments
    flags = server_flags("v2")                # the same rung as engine.server command-line flags

    uv run python experiments/ladder.py       # print the table of rungs
    uv run python experiments/ladder.py --flags sdpa [8]      # one rung's server flags (scripts/final.sh)
"""
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import engine.model as model_module      # noqa: E402


@dataclass(frozen=True)
class Rung:
    title: str
    change: str                     # what this rung adds over the one before
    max_num_seqs: int = 256
    compile_decode: bool = False
    split_mixed: bool = True        # only means something with compile_decode
    decode_attention: str = "gather"
    prefill_attention: str = "sdpa"


RUNGS = {
    "naive": Rung("One request at a time", "the baseline: max 1 sequence, eager, per-sequence attention",
                  max_num_seqs=1, decode_attention="loop", prefill_attention="attend"),
    "batching": Rung("Continuous batching + paged KV cache", "up to 256 sequences per step",
                     decode_attention="loop", prefill_attention="attend"),
    "batched-decode": Rung("Batched decode attention", "one gather + one attention call for all decode rows",
                           prefill_attention="attend"),
    "graphs": Rung("CUDA graphs + torch.compile", "pure-decode steps replay a captured graph of the compiled model",
                   compile_decode=True, split_mixed=False, prefill_attention="attend"),
    "split": Rung("Split mixed steps", "decode rows of a mixed step go through the graph, prefill rows eager",
                  compile_decode=True, prefill_attention="attend"),
    "sdpa": Rung("SDPA prefill attention", "one fused SDPA call per prefill chunk instead of HF-style attend",
                 compile_decode=True),
    "triton-v1": Rung("Paged decode kernel, v1", "a Triton kernel reads K/V in place through the block table",
                      compile_decode=True, decode_attention="triton"),
    "triton-v2": Rung("Paged decode kernel, v2", "tiles of several blocks and tl.dot on the tensor cores",
                      compile_decode=True, decode_attention="triton2"),
}


def apply(name, max_num_seqs=None):
    """Set the model module's switches for rung `name`; return the Engine keyword arguments it implies.
    max_num_seqs overrides the rung's (tests use small engines), except for "naive", which is 1 by definition."""
    rung = RUNGS[name]
    model_module.DECODE_ATTENTION = rung.decode_attention
    model_module.PREFILL_SDPA = rung.prefill_attention == "sdpa"
    seqs = rung.max_num_seqs if name == "naive" or max_num_seqs is None else max_num_seqs
    return {"max_num_seqs": seqs, "compile_decode": rung.compile_decode, "split_mixed": rung.split_mixed}


def server_flags(name, max_num_seqs=None):
    """engine.server flags for rung `name` (scheduler settings come from the caller). max_num_seqs as in apply()."""
    rung = RUNGS[name]
    seqs = rung.max_num_seqs if name == "naive" or max_num_seqs is None else max_num_seqs
    flags = ["--max-num-seqs", str(seqs), "--decode-attention", rung.decode_attention,
             "--prefill-attention", rung.prefill_attention]
    if rung.compile_decode:
        flags.append("--compile-decode")
        if not rung.split_mixed:
            flags.append("--no-split-mixed")
    return flags


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--flags":           # scripts: ladder.py --flags NAME [MAX_NUM_SEQS]
        print(" ".join(server_flags(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)))
        sys.exit(0)
    if len(sys.argv) > 1 and sys.argv[1] == "--names":
        print(" ".join(RUNGS))
        sys.exit(0)
    for i, (name, rung) in enumerate(RUNGS.items(), 1):
        print(f"{i}. {name:15} {rung.title}: {rung.change}")
        print(f"   {' '.join(server_flags(name))}")
