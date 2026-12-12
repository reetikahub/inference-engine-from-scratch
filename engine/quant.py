"""Day 22: weight-only int8 with per-channel scales.

Every nn.Linear inside the decoder layers becomes an Int8Linear that stores
    weight: (out, in) int8          the quantized weight, a quarter of fp32 and half of bf16
    scale:  (out,)    float32       one scale per output channel (per row of the weight)
Activations, the KV cache, norms, the embedding and lm_head stay in the model's dtype.

Symmetric per-channel quantization of a weight W (out, in), row by row:
    scale[r] = max_j |W[r, j]| / 127
    q[r, j]  = round(W[r, j] / scale[r])          an integer in [-127, 127]   (-128 is left unused, so +-127 is symmetric)
    W[r, j] ~= q[r, j] * scale[r]                 the error is at most scale[r] / 2
A row that is all zeros has max 0: give it scale 1 (any nonzero number works, its q is 0 either way) so nothing divides
by zero.

Why per channel and not one scale for the whole matrix: a single large weight sets the scale for its row only. With
one scale per tensor, one outlier anywhere makes the step size large for every row, and small rows round to zero.

The matmul. y[t, r] = sum_j x[t, j] * q[r, j] * scale[r] = scale[r] * (x @ q^T)[t, r], because scale[r] does not
depend on j. So the scale comes out of the sum: multiply the int8 weight (cast to x's dtype) into x, then scale
each output column. That is (x @ q^T) * scale, one multiply per output instead of one per weight.

On the M1 this saves memory, not time: `.to(x.dtype)` writes a full-size bf16 copy of the weight on every call, then
the matmul reads it back. A GPU kernel that loads int8 and converts in registers reads half the bytes of bf16, which
is what makes memory-bound decode faster (Day 24).

lm_head is skipped by default. On 0.6B it is the embedding matrix (tied); quantizing it would add an int8 copy beside
the bf16 embedding instead of replacing anything. On 8B (untied) it is 1.2 GB, so try both there.
"""
import torch
from torch import nn


def quantize_per_channel(w):
    """w: (out, in) float tensor. Returns (q, scale): q (out, in) int8, scale (out,) float32. See the module docstring."""
    scale = torch.amax(torch.abs(w), axis=-1)/127
    scale[scale==0] = 1
    w = torch.round(w/scale[:, None])
    w = torch.clamp(w, -127, 127)
    return w.to(torch.int8), scale

class Int8Linear(nn.Module):
    """A bias-free nn.Linear with an int8 weight and a float32 scale per output channel.

    weight and scale are buffers, not parameters: they move with .to(device) and appear in state_dict, but an int8
    tensor can't take gradients, and this is inference only.
    """

    def __init__(self, in_features, out_features, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.zeros(out_features, in_features, dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.ones(out_features, dtype=torch.float32, device=device))

    @classmethod
    def from_linear(cls, linear):
        layer = cls(linear.in_features, linear.out_features, device=linear.weight.device)
        layer.weight, layer.scale = quantize_per_channel(linear.weight.detach().float())
        return layer

    def forward(self, x):
        """x: (..., in) in any float dtype. Returns (..., out) in x's dtype: (x @ q^T) * scale."""
        weight = self.weight.to(x.dtype)
        out = x @ weight.T
        out = out * self.scale
        return out.to(x.dtype)

    def extra_repr(self):
        return f"in_features={self.in_features}, out_features={self.out_features}, int8"


def quantize_model(model, skip=("lm_head",)):
    """Replace, in place, every nn.Linear in `model` whose name (as model.named_modules() gives it, e.g.
    "layers.3.mlp.down_proj") does not end with one of `skip`, by Int8Linear.from_linear of it. Returns the model.

    Replace a submodule by setattr on its parent: the parent of "layers.3.mlp.down_proj" is
    model.get_submodule("layers.3.mlp") and the attribute is "down_proj". Collect the names first, then replace:
    changing modules while iterating named_modules() is asking for trouble.
    """
    collect_linear_modules = []
    for name,module in model.named_modules():
        if isinstance(module, nn.Linear) and not name.endswith(tuple(skip)):
            collect_linear_modules.append(name)
    for module in collect_linear_modules:
        split_module = module.split(".")
        parent_name = ".".join(split_module[:-1])
        parent_path = model.get_submodule(parent_name)
        setattr(parent_path, split_module[-1] , Int8Linear.from_linear(getattr(parent_path, split_module[-1])))
    return model

def weight_bytes(model):
    """Bytes in the state dict (weights and scales, not the RoPE tables), counting a shared tensor once (0.6B's tied
    embedding/lm_head)."""
    seen, total = set(), 0
    for t in model.state_dict().values():
        if t.data_ptr() not in seen:
            seen.add(t.data_ptr())
            total += t.numel() * t.element_size()
    return total
