"""How much does the equilibrium x* = -A^-1 r move when the interactions are slightly wrong?"""
import numpy as np
from make_valid import OUT
rng = np.random.default_rng(0)
print("S  median cond(A) | 5% error in every parameter: median relative change of x*, share where some species goes negative")
for S, f in [(3, "valid"), (5, "valid"), (7, "valid"), (10, "valid"), (12, "valid"), (25, "slice")]:
    with np.load(OUT / f"{f}_S{S}.npz") as z:
        r, A = z["r"][:4000].astype(float), z["A"][:4000].astype(float)
    x = np.linalg.solve(A, -r[..., None])[..., 0]
    y = np.linalg.solve(A * (1 + .05 * rng.normal(size=A.shape)), -(r * (1 + .05 * rng.normal(size=r.shape)))[..., None])[..., 0]
    print(S, f"{np.median(np.linalg.cond(A)):.0f} | {np.median(np.linalg.norm(y - x, axis=1) / np.linalg.norm(x, axis=1)):.2f}, {np.mean((y <= 0).any(1)):.2f}", "(sampler not converged, 160 systems)" if S == 25 else "")
