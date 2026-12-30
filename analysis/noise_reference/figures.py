"""Paper figures from the versioned JSON results; no model or data needed."""
import json

from common import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = ROOT / "results/noise_reference"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#bbbbbb", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)


def det_vs_noise(checks):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    curves = {}
    for r in checks["sweep"]:
        curves.setdefault((r["m"], r["tau"], r["rr"], r["lmin"]), []).append((r["noise"], r["DET_mean"]))
    levels = sorted({r["noise"] for r in checks["sweep"]})
    default = (3, 2, 0.1, 2)
    for key, points in curves.items():
        y = [v for _, v in sorted(points)]
        main = key == default
        ax.plot(range(len(y)), y, color=BLUE if main else "#b5b5b5", lw=2 if main else 1,
                marker="o" if main else None, ms=5, mec="white", zorder=3 if main else 2)
        if main or key == (3, 1, 0.1, 2):
            ax.annotate("default" if main else "delay 1", (len(y) - 1, y[-1]), xytext=(5, 0),
                        textcoords="offset points", va="center", color=INK)
    ax.set_xticks(range(len(levels)), [f"{100 * v:g}" for v in levels])
    ax.set(xlabel="Observation noise (%, uneven steps)", ylabel="Mean determinism (DET)", ylim=(0, 1.02))
    save(fig, "fig1_det_vs_noise")


def generators(checks):
    names = {"perfect_dynamics": "Perfect, clean", "perfect_dynamics_1pct_noise": "Perfect + 1% noise",
             "chimera_species": "Wrong: mixed species", "wrong_noise_5pct": "Wrong: 5% noise",
             "oversmoothed": "Wrong: over-smoothed"}
    rows = checks["generators"]
    if set(names) != set(rows):
        raise SystemExit(f"generator names changed: {sorted(rows)}")
    fig, ax = plt.subplots(figsize=(4.6, 2.3))
    for y, key in enumerate(reversed(names)):
        ks = rows[key]["ks"]
        a, b = ks["clean"]["DET"], ks["noisy_1pct"]["DET"]
        ax.plot([a, b], [y, y], color="#cfcfcf", lw=2, zorder=2)
        for v, c, m, label in ((a, BLUE, "o", "vs clean reference"), (b, ORANGE, "D", "vs 1%-noise reference")):
            ax.scatter(v, y, s=42, color=c, marker=m, edgecolor="white", lw=1, zorder=3, label=label if y == 0 else None)
            ax.annotate(f"{v:.2f}", (v, y), xytext=(0, 6), textcoords="offset points", ha="center", color=INK, fontsize=7)
    ax.set_yticks(range(len(names)), list(reversed(names.values())), color=INK)
    ax.set(xlim=(-0.04, 1.04), ylim=(-0.5, len(names) - 0.3), xlabel="KS distance on DET (0 = same distribution)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=2, frameon=False)
    save(fig, "fig2_generators")


def trained(checks, models):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), constrained_layout=True)
    sigmas = [0.0, 0.01, 0.05]
    refs, smooth = models["references"], checks["generators"]["oversmoothed"]["summary"]
    panels = [("Mean determinism (DET)", lambda s: s["DET"]["mean"]),
              ("Fraction consistent with GLV", lambda s: s["resim_within_0.02"])]
    for ax, (label, get) in zip(axes, panels):
        ax.scatter([-0.25, 0.75, 1.75], [get(refs[f"sigma{s:g}"]) for s in sigmas], marker="D", s=40, color=ORANGE,
                   edgecolor="white", zorder=3, label="Simulator data at that noise")
        ax.axhline(get(smooth), color=MUTED, lw=1, ls=(0, (4, 3)), label="Over-smoothed curves")
        for i, s in enumerate(sigmas):
            v = [get(r["mean"]["summary"]) for r in models["models"] if r["train_sigma"] == s]
            ax.scatter([i + 0.09 * (j - (len(v) - 1) / 2) for j in range(len(v))], v, s=32, color=BLUE,
                       edgecolor="white", zorder=4, label="Trained models (one dot per seed)" if i == 0 else None)
        ax.set(ylabel=label, ylim=(0, 1.05))
    for i, s in enumerate(sigmas[1:], 1):
        v = [r["reconstruction"]["noise_transfer"] for r in models["models"] if r["train_sigma"] == s]
        axes[2].scatter([i + 0.09 * (j - (len(v) - 1) / 2) for j in range(len(v))], v, s=32, color=BLUE, edgecolor="white", zorder=4)
    axes[2].set(ylabel="Share of noise reproduced", ylim=(-0.05, 1.05))
    for ax in axes:
        ax.set_xticks(range(3), ["0", "1", "5"])
        ax.set(xlim=(-0.5, 2.5), xlabel="Training noise (%)")
        ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    save(fig, "fig3_trained_models")


if __name__ == "__main__":
    checks = json.loads((OUT / "reference_checks.json").read_text())
    det_vs_noise(checks)
    generators(checks)
    path = OUT / "models.json"
    models = json.loads(path.read_text()) if path.exists() else {"models": []}
    if len(models["models"]) == 9:
        trained(checks, models)
    else:
        print(f"figure 3 waits for all nine models; have {len(models['models'])}")
