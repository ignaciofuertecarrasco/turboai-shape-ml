"""Surrogate-based shape optimisation of the LS-89, checked with CFD.

Problem
-------
At a given design point (M2is, incidence)::

    minimise   zeta(p) + kappa * sigma_zeta(p)          (loss, plus a penalty on GP uncertainty)
    subject to |alpha2(p) - alpha2_base| <= 0.15 deg     (same exit angle: the downstream rotor
                                                          sees the same inflow)
               |mdot(p) / mdot_base - 1| <= 0.5 %        (same capacity, i.e. same throat)
               p inside the training box, valid geometry

with p the six shape parameters. The constraints are imposed as quadratic penalties and the
problem is solved with L-BFGS-B from 40 starting points on the phase 2 GPs (milliseconds per
evaluation). The optimum and the baseline are then meshed and simulated to check the gain.

Usage::

    python -m turboai_shape.shape_optimisation --models results/models --M2is 0.90 --alpha 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize

from turboai.config import PITCH, PROFILE, RUNS
from turboai_shape import RESULTS
from turboai.dataset.phase2_campaign import run_one
from turboai.geometry.parametric import PARAMS, Ls89Family


def optimise(models, M2is, alpha, tol_angle=0.15, tol_mdot=0.005, kappa=2.0, n_start=40, seed=0):
    gp = {k: joblib.load(Path(models) / f"gp_{k}.joblib") for k in ("zeta", "alpha2_deg", "mdot_per_m")}
    fam = Ls89Family(PROFILE)
    lo = np.array([PARAMS[k][0] for k in PARAMS])
    hi = np.array([PARAMS[k][1] for k in PARAMS])
    x_of = lambda p: np.r_[p, M2is, alpha][None, :]  # noqa: E731
    base = np.zeros(len(PARAMS))
    a_base = gp["alpha2_deg"].predict(x_of(base))[0][0]
    m_base = gp["mdot_per_m"].predict(x_of(base))[0][0]
    z_base = gp["zeta"].predict(x_of(base))[0][0]

    def objective(p):
        x = x_of(p)
        z, sz = gp["zeta"].predict(x)
        a, _ = gp["alpha2_deg"].predict(x)
        m, _ = gp["mdot_per_m"].predict(x)
        penalty = (1e2 * max(0, abs(a[0] - a_base) - tol_angle) ** 2
                   + 1e4 * max(0, abs(m[0] / m_base - 1) - tol_mdot) ** 2)
        return (z[0] + kappa * sz[0]) / z_base + penalty

    rng = np.random.default_rng(seed)
    best = None
    for s in range(n_start):
        p0 = base if s == 0 else rng.uniform(lo, hi) * 0.7
        r = minimize(objective, p0, method="L-BFGS-B", bounds=list(zip(lo, hi)))
        if (best is None or r.fun < best.fun) and fam.check(fam.make(dict(zip(PARAMS, r.x))))["valid"]:
            best = r
    predict = lambda p: {k: [float(g.predict(x_of(p))[0][0]), float(g.predict(x_of(p))[1][0])]  # noqa: E731
                         for k, g in gp.items()}
    return dict(zip(PARAMS, map(float, best.x))), predict(best.x), predict(base)


def figure(out, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.4]})
    for tag, colour in (("baseline", "0.35"), ("optimised", "C0")):
        xy = np.loadtxt(out / f"{tag}_profile.dat")
        for dy in (0.0, PITCH):                                   # two passages
            axs[0].fill(xy[:, 0] * 1e3, (xy[:, 1] + dy) * 1e3, fc="none", ec=colour, lw=1.8,
                        label=tag if dy == 0 else None)
        w = np.genfromtxt(out / f"{tag}_wall.csv", delimiter=",", names=True)
        xn = (w["x"] - w["x"].min()) / np.ptp(w["x"])
        for flag in (1, 0):
            k = w["is_suction"] == flag
            o = np.argsort(xn[k])
            axs[1].plot(xn[k][o], w["Mis"][k][o], c=colour, lw=2, label=tag if flag else None)
    axs[0].set_aspect("equal")
    axs[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    axs[0].set_title("Blade shape (two passages)")
    axs[0].set_xlabel("x [mm]")
    axs[0].set_ylabel("y [mm]")
    c, s = res["cfd"], res["surrogate_opt"]
    axs[1].set_title(f"CFD check: ζ {c['baseline']['zeta'] * 100:.2f} % → {c['optimised']['zeta'] * 100:.2f} % "
                     f"(surrogate predicted {s['zeta'][0] * 100:.2f} %)\n"
                     f"α₂ {c['baseline']['alpha2_deg']:.2f}° → {c['optimised']['alpha2_deg']:.2f}°,  "
                     f"ṁ {c['baseline']['mdot_per_m']:.3f} → {c['optimised']['mdot_per_m']:.3f} kg/s/m", fontsize=10)
    axs[1].set_xlabel("x / c_ax")
    axs[1].set_ylabel("Isentropic Mach number")
    axs[1].grid(alpha=0.3)
    axs[1].legend(frameon=False)
    dp = res["design_point"]
    fig.suptitle(f"Shape optimisation at M2is = {dp['M2is']:.2f}, incidence {dp['alpha_in_deg']:+.0f}° "
                 "(minimum loss at fixed exit angle and mass flow), verified with OpenFOAM")
    fig.tight_layout()
    fig.savefig(out / "design.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Surrogate-based shape optimisation with CFD check.")
    ap.add_argument("--models", default=str(RESULTS / "models"))
    ap.add_argument("--out", default=str(RESULTS / "design"))
    ap.add_argument("--M2is", type=float, default=0.90)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--no-cfd", action="store_true", help="optimise only, skip the CFD check")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p_opt, pred_opt, pred_base = optimise(a.models, a.M2is, a.alpha)
    res = {"design_point": {"M2is": a.M2is, "alpha_in_deg": a.alpha}, "params_opt": p_opt,
           "surrogate_opt": pred_opt, "surrogate_base": pred_base}
    print(json.dumps(res, indent=1), flush=True)
    if not a.no_cfd:
        ds = RUNS / "datasets" / "design"
        ds.mkdir(parents=True, exist_ok=True)
        cfd = {}
        for tag, p in (("baseline", {k: 0.0 for k in PARAMS}), ("optimised", p_opt)):
            row = {"id": f"{tag}_M{a.M2is:.2f}_a{a.alpha:+.0f}", **p, "M2is": a.M2is, "alpha_in_deg": a.alpha}
            cid, status, dt = run_one(row, str(ds))
            res_dir = ds / "cases" / cid / "results"
            cfd[tag] = {"status": status, "wall_s": dt, **json.loads((res_dir / "scalars.json").read_text())}
            for f in ("wall.csv", "profile.dat", "scalars.json"):
                (out / f"{tag}_{f}").write_bytes((res_dir / f).read_bytes())
        res["cfd"] = {t: {k: cfd[t][k] for k in ("zeta", "alpha2_deg", "mdot_per_m", "wall_s")} for t in cfd}
        figure(out, res)
        print(json.dumps(res["cfd"], indent=1))
    # without the CFD check the published design.json (and its figure) are left untouched
    (out / ("design_no_cfd.json" if a.no_cfd else "design.json")).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
