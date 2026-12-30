"""Paired comparison on identical dev splits: in-context model minus gLV fit."""
import json, sys
import numpy as np
import torch
from glv_baseline import OUT
from model import Net
from real import evaluate
c = torch.load(OUT.parents[1] / f"model_ckpts/community_icl/{sys.argv[1]}.pth", map_location="cuda", weights_only=True)
net = Net(c["d"], c["layers"]).cuda(); net.load_state_dict(c["state"]); torch.manual_seed(1)
ours = evaluate(net); print("training step", c["step"])
g = {p.stem.split("penalty")[1]: json.loads(p.read_text()) for p in sorted(OUT.glob("glv_dev_penalty*.json"))}
for n, v in ours.items():
    v = np.array(v, float); best = max(g, key=lambda k: np.mean(g[k][str(n)])); w = np.array(g[best][str(n)])
    print(f"tested {n:3d}: ours {v.mean():.3f}  gLV {w.mean():.3f} (penalty {best}, best for this size)  difference {np.mean(v - w):+.3f}  ours better in {np.sum(v > w)}/8 splits")
(OUT / f"icl_dev_{sys.argv[1]}.json").write_text(json.dumps({n: [float(q) for q in v] for n, v in ours.items()}))
