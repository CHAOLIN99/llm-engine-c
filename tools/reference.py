# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.16.0"]
# ///
"""Writes the logits the engine must match, computed by PyTorch from the original .pt file.

Usage: uv run tools/reference.py model.pt output.logits

Starts from the begin token and always takes the likeliest next token, for 200 positions.
Output, little-endian: int32 positions, int32 vocab, int32 tokens[positions],
float32 logits[positions][vocab]. Row i holds the logits after reading tokens 0 to i.
"""

import sys
from array import array

import torch
from torch.nn.functional import silu

POSITIONS = 200
BEGIN = 1


def norm(x, weight):
    mean_square = x.square().mean(-1, keepdim=True)
    return x / (mean_square + 1e-5).sqrt() * weight


def rotate(x):
    """Turns each neighbouring pair of values by an angle that grows with the position."""
    _, positions, size = x.shape
    speed = 10000.0 ** (-torch.arange(0, size, 2) / size)
    angle = torch.outer(torch.arange(positions), speed)
    even, odd = x[..., 0::2], x[..., 1::2]
    turned = (even * angle.cos() - odd * angle.sin(), even * angle.sin() + odd * angle.cos())
    return torch.stack(turned, -1).flatten(-2)


def attention(x, layer, heads, kv_heads):
    positions, dim = x.shape
    size = dim // heads

    def split(name, count):
        return (x @ layer[f"attention.{name}.weight"].T).view(positions, count, size).transpose(0, 1)

    query = rotate(split("wq", heads))
    key = rotate(split("wk", kv_heads)).repeat_interleave(heads // kv_heads, 0)
    value = split("wv", kv_heads).repeat_interleave(heads // kv_heads, 0)
    scores = query @ key.transpose(1, 2) / size**0.5
    future = torch.ones(positions, positions, dtype=torch.bool).triu(1)
    mixed = scores.masked_fill(future, -torch.inf).softmax(-1) @ value
    return mixed.transpose(0, 1).reshape(positions, dim) @ layer["attention.wo.weight"].T


def feed_forward(x, layer):
    gate, down, up = (layer[f"feed_forward.w{i}.weight"].T for i in (1, 2, 3))
    return (silu(x @ gate) * (x @ up)) @ down


def forward(weights, args, tokens):
    x = weights["tok_embeddings.weight"][tokens]
    for i in range(args["n_layers"]):
        prefix = f"layers.{i}."
        layer = {k.removeprefix(prefix): v for k, v in weights.items() if k.startswith(prefix)}
        x = x + attention(norm(x, layer["attention_norm.weight"]), layer, args["n_heads"], args["n_kv_heads"])
        x = x + feed_forward(norm(x, layer["ffn_norm.weight"]), layer)
    return norm(x, weights["norm.weight"]) @ weights["output.weight"].T


def main():
    source, target = sys.argv[1:]
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    weights = {k.removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()}
    args = checkpoint["model_args"]

    tokens = [BEGIN]
    while len(tokens) < POSITIONS:
        tokens.append(int(forward(weights, args, tokens)[-1].argmax()))
    logits = forward(weights, args, tokens)
    with open(target, "wb") as out:
        array("i", [POSITIONS, logits.shape[1], *tokens]).tofile(out)
        array("f", logits.flatten().tolist()).tofile(out)


if __name__ == "__main__":
    main()
