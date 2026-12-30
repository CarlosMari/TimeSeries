"""Random simulated ecosystems: a species pool plus many assembly experiments on it (GPU).

Each pool draws its own ecology (growth, capacity, interaction strength, sparsity, asymmetry).
Experiments inoculate a subset of the pool at low density and read abundances after 48 h.
Ranges come from general knowledge of anaerobic batch culture, not from fitting the real data.
"""
import torch

S = 25


def u(shape, lo, hi, dev):
    return lo + (hi - lo) * torch.rand(shape, device=dev)


@torch.no_grad()
def pools(B, dev="cuda", world="full"):
    r = (u((B, 1), -1.6, -.4, dev) + u((B, 1), .2, .7, dev) * torch.randn(B, S, device=dev)).exp().clamp(.02, 2.)
    K = (u((B, 1), -1.4, -.2, dev) + u((B, 1), .3, .9, dev) * torch.randn(B, S, device=dev)).exp().clamp(.01, 3.)
    mean, sd = u((B, 1, 1), 0., 1.2, dev), u((B, 1, 1), .1, 1., dev)
    c = mean + sd * torch.randn(B, S, S, device=dev)
    # species-level effects: strong/weak competitors and broadly harmful/helpful species
    c = c + u((B, 1, 1), 0, .5, dev) * torch.randn(B, S, 1, device=dev) + u((B, 1, 1), 0, .5, dev) * torch.randn(B, 1, S, device=dev)
    c = c * (torch.rand(B, S, S, device=dev) < u((B, 1, 1), .2, 1., dev))
    c = c.clamp(-1.5, 4.)
    c.diagonal(dim1=1, dim2=2).fill_(1.)
    shared = u((B, 1), .5, 3., dev)  # total biomass a medium can support
    # ablations: worlds with one ingredient removed
    if world == "no_limit":
        shared = shared * 1e6  # pure gLV
    elif world == "no_interactions":
        c = torch.eye(S, device=dev).expand(B, S, S).clone()  # only the shared limit couples species
    elif world == "same_competition":
        c = mean.clamp(min=0).expand(B, S, S).clone(); c.diagonal(dim1=1, dim2=2).fill_(1.)  # nobody is special
    elif world != "full":
        raise ValueError(world)
    return r, K, c, shared


@torch.no_grad()
def simulate(r, K, c, shared, x0, hours=48., steps=96):
    """(B,E,S) inocula -> abundances. gLV growth, times a brake as biomass nears the medium limit."""
    h, on = hours / steps, x0 > 0
    v = x0.clamp(min=1e-12).log()

    def f(v):
        x = torch.where(on, v.clamp(max=3.).exp(), 0.)
        g = r[:, None] * (1 - torch.einsum("bij,bej->bei", c, x) / K[:, None])
        brake = (1 - x.sum(-1, keepdim=True) / shared[:, None]).clamp(-1, 1)
        return torch.where(g > 0, g * brake, g).clamp(-4, 4)
    for _ in range(steps):
        a = f(v); b = f(v + h / 2 * a); p = f(v + h / 2 * b); q = f(v + h * p)
        v = (v + h / 6 * (a + 2 * b + 2 * p + q)).clamp(-25, 3)
    return torch.where(on, v.exp(), 0.)


@torch.no_grad()
def subsets(B, E, dev="cuda"):
    """Presence masks with a mixture of small, medium and large communities."""
    kind = torch.rand(B, E, device=dev)
    size = torch.where(kind < .1, 1, torch.where(kind < .45, torch.randint(2, 7, (B, E), device=dev), torch.randint(2, S + 1, (B, E), device=dev)))
    rank = torch.rand(B, E, S, device=dev).argsort(-1).argsort(-1)
    return rank < size[..., None]


@torch.no_grad()
def batch(B, E, dev="cuda", world="full"):
    par = pools(B, dev, world)
    P = subsets(B, E, dev)
    # sometimes the first S experiments are the monocultures, as labs usually do
    mono = torch.rand(B, device=dev) < .7
    if E > S:
        P[:, :S] = torch.where(mono[:, None, None], torch.eye(S, dtype=torch.bool, device=dev), P[:, :S])
    total = u((B, 1, 1), -6., -4.5, dev).exp()
    x0 = P * total / P.sum(-1, keepdim=True).clamp(min=1)
    x = simulate(*par, x0)
    od = u((B, 1, 1), .02, .15, dev); frac = u((B, 1, 1), .05, .4, dev); floor = u((B, 1, 1), 0., .01, dev)
    y = x * (od * torch.randn(B, E, 1, device=dev) + frac * torch.randn_like(x)).exp()
    y = y + floor * torch.rand_like(y) * P
    return P, torch.nan_to_num(y).clamp(0, 4)
