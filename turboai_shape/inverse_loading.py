"""Inverse design: from a target blade loading Mis(x) to a blade shape, checked with CFD.

The method is purely data-driven:

1. Amortised inverse model. 20 000 random shapes and operating points are evaluated with the
   forward POD-GP (trained on CFD). An MLP is trained on the reverse mapping
   [Mis_SS(x), Mis_PS(x), M2is, alpha] -> six shape parameters. One forward pass gives a candidate
   blade in well under a millisecond.
2. Refinement. Starting from that candidate (and from perturbed copies of it), L-BFGS-B minimises
   the mismatch between the forward-surrogate loading and the target, plus a small penalty on the
   surrogate variance. Distinct optima that fit equally well are reported: the inverse problem is
   ill-posed (several blades can give the same loading).
3. CFD check. The best blade is meshed and simulated. The error is reported as the RMS of
   p / P01 on each side, the metric used by Huang & di Mare (2026) for the same cascade, and as the
   maximum |dMis|.

Targets (``--target``, can be repeated):

* ``test:<id>``  the CFD loading of an unseen test blade (the true shape is known);
* ``aft:<dx>``   baseline loading at M2is = 0.9 with the suction peak moved aft by dx (x / c_ax);
* ``peak:<dM>``  baseline loading with the suction-side peak Mach changed by dM.

Usage::

    python -m turboai_shape.inverse_loading --target test:te0005 --target aft:0.05 --target peak:-0.03
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.optimize import minimize

from turboai.config import AXIAL_CHORD, LS89_EXP, PROFILE, RUNS
from turboai_shape import RESULTS
from turboai.config import RESULTS as CORE_RESULTS
from turboai.dataset.phase1_campaign import wall_curves
from turboai.dataset.phase2_campaign import OP_BOUNDS, run_one
from turboai.flow import p_ratio
from turboai.geometry.parametric import PARAMS, Ls89Family

NAMES = list(PARAMS)


class InverseNet:
    """MLP from a loading curve (+ operating point) to shape parameters, trained on surrogate data."""

    def __init__(self, pod, n=20000, seed=0, epochs=400):
        rng = np.random.default_rng(seed)
        lo = np.array([PARAMS[k][0] for k in NAMES] + [v[0] for v in OP_BOUNDS.values()])
        hi = np.array([PARAMS[k][1] for k in NAMES] + [v[1] for v in OP_BOUNDS.values()])
        X = lo + (hi - lo) * rng.random((n, len(lo)))
        curves = pod.predict(X, return_std=False)
        inp, out = np.c_[curves, X[:, 6:]], X[:, :6]
        self.mi, self.si = inp.mean(0), inp.std(0) + 1e-8
        self.mo, self.so = out.mean(0), out.std(0)
        A = torch.tensor((inp - self.mi) / self.si, dtype=torch.float32)
        B = torch.tensor((out - self.mo) / self.so, dtype=torch.float32)
        torch.manual_seed(seed)
        self.net = torch.nn.Sequential(torch.nn.Linear(A.shape[1], 256), torch.nn.SiLU(),
                                       torch.nn.Linear(256, 256), torch.nn.SiLU(), torch.nn.Linear(256, 6))
        opt = torch.optim.Adam(self.net.parameters(), 2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        for _ in range(epochs):
            perm = torch.randperm(len(A))
            for i in range(0, len(A), 512):
                idx = perm[i:i + 512]
                loss = torch.mean((self.net(A[idx]) - B[idx]) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.train_loss = loss.item()

    @torch.no_grad()
    def __call__(self, curve, M2is, alpha):
        a = torch.tensor(((np.r_[curve, M2is, alpha] - self.mi) / self.si)[None], dtype=torch.float32)
        p = self.net(a).numpy()[0] * self.so + self.mo
        return np.clip(p, [PARAMS[k][0] for k in NAMES], [PARAMS[k][1] for k in NAMES])


def solve(pod, inv, target, M2is, alpha, kappa=0.5, n_start=12, seed=0):
    """Inverse-net guess, then multi-start refinement on the forward surrogate."""
    lo = np.array([PARAMS[k][0] for k in NAMES])
    hi = np.array([PARAMS[k][1] for k in NAMES])
    x_of = lambda p: np.r_[p, M2is, alpha][None]  # noqa: E731

    def objective(p):
        m, s = pod.predict(x_of(p))
        return float(np.nanmean((m[0] - target) ** 2) + kappa * np.mean(s[0] ** 2))

    t0 = time.time()
    # the inverse network needs a complete curve: unknown stations take the baseline loading
    guess = np.where(np.isnan(target), pod.predict(x_of(np.zeros(6)))[0][0], target)
    p0 = inv(guess, M2is, alpha)
    t_inv = time.time() - t0
    rng = np.random.default_rng(seed)
    sols = []
    for s in range(n_start):
        start = p0 if s == 0 else np.clip(p0 + rng.normal(0, 0.25, 6) * (hi - lo), lo, hi)
        r = minimize(objective, start, method="L-BFGS-B", bounds=list(zip(lo, hi)))
        sols.append((r.fun, r.x))
    sols.sort(key=lambda t: t[0])
    # distinct solutions: objective within 2x of the best and more than 10 % of the box apart
    distinct = []
    for f, x in sols:
        if f <= 2 * sols[0][0] + 1e-7 and all(np.linalg.norm((x - y) / (hi - lo)) > 0.1 for _, y in distinct):
            distinct.append((f, x))
    return p0, sols[0][1], distinct, t_inv


def make_target(spec, d, pod):
    """Target loading for a --target specification. Returns (curve, M2is, alpha, true params, label)."""
    kind, val = spec.split(":", 1)
    ids = [str(i) for i in d["ids"]]
    if kind == "test":
        i = ids.index(val)
        X = d["X"][i]
        return (np.r_[d["Mis_SS"][i], d["Mis_PS"][i]], float(X[6]), float(X[7]),
                dict(zip(NAMES, X[:6].tolist())), f"loading of unseen CFD case {val}")
    xs = d["x_stations"]
    if kind == "exp":
        ss_x, ss_m, ps_x, ps_m = experiment(val)
        n = len(xs)
        target = np.full(2 * n, np.nan)       # stations outside the measured range stay unknown
        for off, (x, m) in ((0, (ss_x, ss_m)), (n, (ps_x, ps_m))):
            k = (xs >= x.min()) & (xs <= x.max())
            target[off:off + n][k] = np.interp(xs[k], x, m)
        from turboai.cfd.validation import POINTS
        return target, POINTS[val]["M2is"], 0.0, None, f"measured loading of {val} (VKI experiment)"
    M2is, alpha = 0.90, 0.0
    base = pod.predict(np.r_[np.zeros(6), M2is, alpha][None])[0][0]
    n = len(xs)
    ss, ps = base[:n].copy(), base[n:].copy()
    k = int(np.argmax(ss))
    if kind == "aft":
        dx = float(val)
        # piecewise-linear warp of x that moves the peak from xs[k] to xs[k] + dx, ends fixed
        ss = np.interp(np.interp(xs, [0, xs[k] + dx, 1], [0, xs[k], 1]), xs, ss)
        label = f"suction peak moved aft by {dx:.2f} c_ax"
    elif kind == "peak":
        dM = float(val)
        ss = ss + dM * np.exp(-((xs - xs[k]) / 0.18) ** 2)
        label = f"suction peak Mach changed by {dM:+.2f}"
    else:
        raise ValueError(f"unknown target '{spec}'")
    return np.r_[ss, ps], M2is, alpha, None, label


def rms_p_percent(mis_a, mis_b, n):
    """RMS difference of p / P01 in percent, suction side and pressure side (NaN stations ignored)."""
    pa, pb = p_ratio(mis_a), p_ratio(mis_b)
    return (float(np.sqrt(np.nanmean((pa[:n] - pb[:n]) ** 2)) * 100),
            float(np.sqrt(np.nanmean((pa[n:] - pb[n:]) ** 2)) * 100))


def experiment(point):
    """Measured isentropic Mach number of a VKI point, per side, against x / c_ax.

    The file lists the suction side from LE to TE (20 points), then the pressure side from the TE
    region back to the LE.
    """
    f = LS89_EXP / point.lower() / "pressureDistribution.dat"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found: the VKI measurements are not redistributed with the code. "
                                "Download them with `bash scripts/reproduce.sh geometry` in the TurboAI repository.")
    e = np.loadtxt(f, skiprows=2)
    x, mis = e[:, 0] / (AXIAL_CHORD * 1e3), e[:, 4]
    i_te = int(np.argmax(e[:, 2]))                      # largest surface coordinate = TE
    ss = slice(0, i_te + 1)
    ps_idx = np.r_[0, np.arange(i_te + 1, len(e) - 1)]
    o = np.argsort(x[ps_idx])
    return x[ss], mis[ss], x[ps_idx][o], mis[ps_idx][o]


def rms_at_experiment(curve, xs, point):
    """RMS of p / P01 [%] between a computed loading (on the stations xs) and the measured points."""
    ss_x, ss_m, ps_x, ps_m = experiment(point)
    n = len(xs)
    out = []
    for x, m, c in ((ss_x, ss_m, curve[:n]), (ps_x, ps_m, curve[n:])):
        out.append(float(np.sqrt(np.mean((p_ratio(np.interp(x, xs, c)) - p_ratio(m)) ** 2)) * 100))
    return out


def main():
    ap = argparse.ArgumentParser(description="Inverse design from a target loading.")
    ap.add_argument("--models", default=str(RESULTS / "models"))
    ap.add_argument("--data", default=str(__import__("turboai_shape").DATA / "geo_v1.npz"))
    ap.add_argument("--target", action="append", required=True)
    ap.add_argument("--out", default=str(RESULTS / "inverse"))
    ap.add_argument("--no-cfd", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pod = joblib.load(Path(a.models) / "podgp_mis.joblib")
    d = np.load(a.data, allow_pickle=True)
    xs = d["x_stations"]
    n = len(xs)
    fam = Ls89Family(PROFILE)
    t0 = time.time()
    inv = InverseNet(pod)
    print(f"inverse network trained in {time.time() - t0:.0f} s (final loss {inv.train_loss:.4f})", flush=True)

    # without the CFD check the results go to a separate file, so the published ones are never overwritten
    previous = out / ("inverse_no_cfd.json" if a.no_cfd else "inverse.json")
    results = [r for r in (json.loads(previous.read_text()) if previous.exists() else [])
               if r["target"] not in a.target]
    for spec in a.target:
        target, M2is, alpha, p_true, label = make_target(spec, d, pod)
        p0, p_best, distinct, t_inv = solve(pod, inv, target, M2is, alpha)
        m_sur = pod.predict(np.r_[p_best, M2is, alpha][None])[0][0]
        xy = fam.make(dict(zip(NAMES, p_best)))
        r = {"target": spec, "label": label, "M2is": M2is, "alpha": alpha, "inverse_net_ms": t_inv * 1e3,
             "params_inverse_net": dict(zip(NAMES, p0.tolist())), "params": dict(zip(NAMES, p_best.tolist())),
             "params_true": p_true, "n_distinct_solutions": len(distinct),
             "distinct": [dict(zip(NAMES, x.tolist())) for _, x in distinct],
             "surrogate_rms_p_pct": rms_p_percent(m_sur, target, n), "geometry": fam.check(xy)}
        if not a.no_cfd:
            ds = RUNS / "datasets" / "inverse"
            ds.mkdir(parents=True, exist_ok=True)
            cid = "inv_" + spec.replace(":", "_").replace(".", "p").replace("-", "m")
            row = {"id": cid, **dict(zip(NAMES, p_best.tolist())), "M2is": M2is, "alpha_in_deg": alpha}
            _, status, dt = run_one(row, str(ds))
            m_cfd = np.concatenate(wall_curves(ds / "cases" / cid / "results", xs))
            r["cfd"] = {"status": status, "wall_s": dt, "rms_p_pct_SS_PS": rms_p_percent(m_cfd, target, n),
                        "max_abs_dMis": float(np.nanmax(np.abs(m_cfd - target)))}
            if spec.startswith("exp:"):
                point = spec.split(":", 1)[1]
                base_curve = np.concatenate(wall_curves(CORE_RESULTS / "validation", xs, f"{point}_coarse_wall.csv"))
                r["cfd"]["rms_p_pct_at_experiment"] = rms_at_experiment(m_cfd, xs, point)
                r["baseline_cfd_rms_p_pct_at_experiment"] = rms_at_experiment(base_curve, xs, point)
            np.savez(out / f"{cid}.npz", target=target, surrogate=m_sur, cfd=m_cfd, xs=xs, xy=xy,
                     xy_base=fam.make(), xy_true=fam.make(p_true) if p_true else np.zeros((0, 2)))
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "distinct"}, indent=1), flush=True)
    previous.write_text(json.dumps(results, indent=1))
    if not a.no_cfd:
        figure(out, results)


def figure(out, results):
    """One panel per target: target loading, surrogate and CFD of the proposed blade, blade shapes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n_cols = min(len(results), 2)
    n_rows = int(np.ceil(len(results) / n_cols))
    fig, axs = plt.subplots(n_rows, n_cols, figsize=(6.5 * n_cols, 5.0 * n_rows), squeeze=False)
    for ax in axs.ravel()[len(results):]:
        ax.axis("off")
    for ax, r in zip(axs.ravel(), results):
        cid = "inv_" + r["target"].replace(":", "_").replace(".", "p").replace("-", "m")
        f = out / f"{cid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        xs, n = z["xs"], len(z["xs"])
        for sl, first in ((slice(0, n), True), (slice(n, 2 * n), False)):
            ax.plot(xs, z["target"][sl], "k--", lw=1.6, label="target" if first else None)
            ax.plot(xs, z["cfd"][sl], "C3", lw=1.6, label="CFD of the proposed blade" if first else None)
        if r["target"].startswith("exp:"):
            try:
                sx, sm, px, pm = experiment(r["target"].split(":", 1)[1])
                ax.plot(np.r_[sx, px], np.r_[sm, pm], "ko", mfc="w", ms=4, label="measurement")
            except FileNotFoundError as err:
                print("figure without the measured points:", err)
        ins = ax.inset_axes([0.02, 0.52, 0.3, 0.46])
        ins.fill(*z["xy_base"].T, fc="none", ec="0.6", lw=1)
        if len(z["xy_true"]):
            ins.fill(*z["xy_true"].T, fc="none", ec="k", ls="--", lw=1)
        ins.fill(*z["xy"].T, fc="none", ec="C3", lw=1.2)
        ins.set_aspect("equal")
        ins.axis("off")
        rms = r["cfd"]["rms_p_pct_SS_PS"]
        ax.set_title(r["label"] + f"\nCFD vs target: RMS(p/P01) {rms[0]:.2f} % SS, {rms[1]:.2f} % PS",
                     fontsize=9)
        ax.set_xlabel("x / c_ax")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, None)
    for ax in axs[:, 0]:
        ax.set_ylabel("Isentropic Mach number")
    axs.ravel()[len(results) - 1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Inverse design: blade proposed for a target loading, checked with CFD\n"
                 "(inset: baseline grey, proposed red, true shape dashed when known)")
    fig.tight_layout()
    fig.savefig(out / "inverse.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
