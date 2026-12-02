"""Is the optimised blade really better? The same check on a finer mesh and away from the design point.

The shape optimisation (``shape_optimisation``) gave a blade with 10.5 % less loss than the LS-89 at its design point
(exit Mach 0.90, zero incidence), confirmed by a CFD run on the coarse mesh of the data sets. Two questions remain
before such a gain can be trusted:

1. **Mesh**: the coarse mesh under-resolves the boundary layers (its loss is 0.13-0.29 points higher than the fine
   mesh, turboai-multifidelity). Is the gain a property of the blade or of the mesh?
2. **Off-design**: an optimum found at one operating point can be worse at others. Does the new blade keep its
   advantage at exit Mach 0.80 and 1.00 and at +/-10 degrees of incidence?

Both blades are run on the coarse and on the fine mesh at the five operating points (20 runs; the coarse design-point
pair already exists but is repeated here so that every number comes from the same set-up).

    bash scripts/run.sh python -m turboai_shape.robustness plan
    bash scripts/run.sh python -m turboai_shape.robustness run --workers 12
    bash scripts/run.sh python -m turboai_shape.robustness collect
"""
from __future__ import annotations

import argparse
import json

from turboai_shape import RESULTS

NAME = "design_check_v1"
POINTS = [(0.90, 0.0), (0.80, 0.0), (1.00, 0.0), (0.90, -10.0), (0.90, 10.0)]
FAMILY = ("a1", "a2", "a3", "b1", "b2", "dstagger")


def plan():
    from turboai.dataset.phase1_campaign import dataset_dir
    opt = json.loads((RESULTS / "design" / "design.json").read_text())["params_opt"]
    blades = {"base": {k: 0.0 for k in FAMILY}, "opt": {k: float(opt[k]) for k in FAMILY}}
    rows = []
    for mesh in ("coarse", "fine"):
        for M, a in POINTS:
            for tag, p in blades.items():
                rows.append(dict(id=f"{tag}_{mesh}_M{M:.2f}_a{a:+.0f}", split="check", blade=tag, mesh=mesh,
                                 M2is=M, alpha_in_deg=a, iters=4000 if mesh == "fine" else 3000, **p))
    d = dataset_dir(NAME)
    d.mkdir(parents=True, exist_ok=True)
    (d / "plan.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} cases -> {d / 'plan.json'}")


def run(workers=12):
    from turboai.dataset.phase2_campaign import run as run_campaign
    run_campaign(NAME, workers=workers, iters=4000)


def collect():
    from turboai.dataset.phase1_campaign import dataset_dir
    d = dataset_dir(NAME)
    rows = json.loads((d / "plan.json").read_text())
    res = {}
    for r in rows:
        f = d / "cases" / r["id"] / "results" / "scalars.json"
        if f.exists():
            res[r["id"]] = json.loads(f.read_text())
    table = []
    for mesh in ("coarse", "fine"):
        for M, a in POINTS:
            b, o = (res.get(f"{t}_{mesh}_M{M:.2f}_a{a:+.0f}") for t in ("base", "opt"))
            if not (b and o):
                continue
            table.append(dict(mesh=mesh, M2is=M, alpha_in_deg=a, zeta_base=b["zeta"], zeta_opt=o["zeta"],
                              gain_pct=100 * (o["zeta"] / b["zeta"] - 1),
                              d_alpha2_deg=o["alpha2_deg"] - b["alpha2_deg"],
                              d_mdot_pct=100 * (o["mdot_per_m"] / b["mdot_per_m"] - 1)))
            t = table[-1]
            print(f"{mesh:6s} M {M:.2f} a {a:+4.0f}:  loss {100 * t['zeta_base']:.3f} -> {100 * t['zeta_opt']:.3f} % "
                  f"({t['gain_pct']:+.1f} %),  d alpha2 {t['d_alpha2_deg']:+.2f} deg,  d mdot {t['d_mdot_pct']:+.2f} %")
    out = RESULTS / "design" / "robustness.json"
    out.write_text(json.dumps(table, indent=1))
    return table


def figure():
    """Loss of the two blades at the five operating points, fine mesh (bars) and coarse mesh (markers)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    table = json.loads((RESULTS / "design" / "robustness.json").read_text())
    labels = [f"M {M:.2f}\n{'design' if (M, a) == POINTS[0] else f'{a:+.0f} deg' if a else 'off-design'}"
              for M, a in POINTS]
    fine = [next(t for t in table if t["mesh"] == "fine" and (t["M2is"], t["alpha_in_deg"]) == p) for p in POINTS]
    coarse = [next(t for t in table if t["mesh"] == "coarse" and (t["M2is"], t["alpha_in_deg"]) == p) for p in POINTS]
    x = np.arange(len(POINTS))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(x - 0.19, [100 * t["zeta_base"] for t in fine], 0.36, color="#9aa4b1", label="LS-89 (baseline), fine mesh")
    ax.bar(x + 0.19, [100 * t["zeta_opt"] for t in fine], 0.36, color="#257de0", label="optimised blade, fine mesh")
    ax.plot(x - 0.19, [100 * t["zeta_base"] for t in coarse], "_", c="k", ms=16, mew=2, label="coarse mesh (same runs)")
    ax.plot(x + 0.19, [100 * t["zeta_opt"] for t in coarse], "_", c="k", ms=16, mew=2)
    for xi, t, c in zip(x, fine, coarse):
        top = 100 * max(t["zeta_base"], t["zeta_opt"], c["zeta_base"], c["zeta_opt"])
        ax.text(xi, top + 0.22, f"{t['gain_pct']:+.0f} %", ha="center", fontsize=10,
                color="#c0392b" if t["gain_pct"] > 0 else "#1b5e20", fontweight="bold")
    ax.set_xticks(x, labels)
    ax.set(ylabel="loss coefficient [%]", ylim=(0, 7.6),
           title="Optimised at exit Mach 0.90: robust to incidence and lower Mach, worse near choking")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(RESULTS / "design" / "robustness.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=["plan", "run", "collect", "figure"])
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    {"plan": plan, "run": lambda: run(a.workers), "collect": collect, "figure": figure}[a.cmd]()
