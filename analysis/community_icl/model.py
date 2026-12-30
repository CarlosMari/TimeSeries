"""In-context predictor: a table (experiments x species) with attention along both axes.

Context rows show who was inoculated and what was measured; query rows show only who was
inoculated. Nothing is retrained for a new species pool.
"""
import torch
from torch import nn
import torch.nn.functional as F

BINS, TOP = 100, 2.0  # bins on sqrt(abundance)
EDGES = torch.linspace(0, TOP, BINS + 1)
MID = ((EDGES[1:] + EDGES[:-1]) / 2) ** 2


def attend(q, k, v, heads, mask=None):
    f = lambda t: t.view(*t.shape[:-1], heads, -1).transpose(-2, -3)
    o = F.scaled_dot_product_attention(f(q), f(k), f(v), attn_mask=mask)
    return o.transpose(-2, -3).flatten(-2)


class Block(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.n = nn.ModuleList(nn.LayerNorm(d) for _ in range(3))
        s.a, s.b = nn.Linear(d, 3 * d), nn.Linear(d, 3 * d)
        s.oa, s.ob = nn.Linear(d, d), nn.Linear(d, d)
        s.m = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x, nc):  # x: (B,E,S,d); first nc rows are context
        q, k, v = s.a(s.n[0](x)).chunk(3, -1)
        x = x + s.oa(attend(q, k, v, s.h))  # across species within an experiment
        y = s.n[1](x).transpose(1, 2)
        q, k, v = s.b(y).chunk(3, -1)
        x = x + s.ob(attend(q, k[:, :, :nc], v[:, :, :nc], s.h)).transpose(1, 2)  # across experiments: context only
        return x + s.m(s.n[2](x))


class Net(nn.Module):
    def __init__(s, d=128, layers=6, heads=4):
        super().__init__()
        s.inp = nn.Linear(6, d); s.tag = nn.Linear(16, d)
        s.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, BINS))

    def forward(s, P, y, nc):
        """P (B,E,S) presence; y (B,E,S) with only the first nc rows used."""
        B, E, S = P.shape
        seen = torch.zeros(B, E, 1, device=P.device); seen[:, :nc] = 1
        p, y = P.float(), y * seen
        k = p.sum(-1, keepdim=True)
        f = torch.stack([p, y.sqrt(), (y + 1e-3).log() / 3 * seen, seen.expand_as(p), (1 / k.clamp(min=1)).expand_as(p), y.sum(-1, keepdim=True).sqrt().expand_as(p)], -1)
        x = s.inp(f) + s.tag(torch.randn(B, 1, S, 16, device=P.device))  # random tags identify species
        for b in s.blocks:
            x = b(x, nc)
        return s.out(x[:, nc:])


def loss_fn(logits, y, P):
    t = (y.clamp(min=0).sqrt() / TOP * BINS).long().clamp(0, BINS - 1)
    return F.cross_entropy(logits.float()[P], t[P])


def mean(logits):
    return (logits.float().softmax(-1) * MID.to(logits.device)).sum(-1)
