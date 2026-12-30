"""Control for glv_encoder.py: the same refinement with a fixed prior (mean 0, sd 1 in LOC units), no network."""
import json, sys
import numpy as np
import torch
from glv_baseline import OUT
from glv_encoder import LOC, evaluate
from prior import S

torch.set_num_threads(4)


def fixed(P, Y):
    shape = dict(r=(S,), K=(S,), c=(S, S), m=())
    return {k: (torch.zeros(len(P), *shape[k]), torch.zeros(len(P), *shape[k])) for k in LOC}


w = float(sys.argv[1]); ours = json.loads((OUT / "icl_dev_proto1.json").read_text())
res = evaluate(fixed, "cpu", 8, (0, 10, 25, 50, 100, 200), ((120, w),)); v = next(iter(res.values()))
print(f"fixed prior, weight {w:g}:", {n: f"{np.mean(x):.3f} (in-context wins {sum(a > b for a, b in zip(ours[str(n)], x))}/8)" for n, x in v.items()}, flush=True)
(OUT / f"fixed_prior_w{w:g}_dev.json").write_text(json.dumps(v))
