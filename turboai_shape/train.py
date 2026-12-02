"""Train and evaluate the phase 2 parametric surrogates (shape parameters + operating point).

Inputs: a1, a2, a3, b1, b2, dstagger, M2is, alpha (standardised, no feature engineering).
Models: one ScalarGP per scalar, POD-GP (10 modes) and an MLP ensemble for the Mach distribution.

Evaluation:

* ``test``: unseen blades of the same family (in-distribution);
* ``ood``: out-of-family blades with a local bump. The parametric models only receive the six
  family parameters, so they cannot see the bump; this is the baseline against which the
  graph network (turboai_shape.meshgraphnet), which reads the mesh, is compared.
* learning curve: test error versus number of training cases.

Usage::

    python -m turboai_shape.train data/geo_v1.npz --out results
    python -m turboai_shape.train data/geo_v1.npz --out results --replot   # figures only

Outputs: metrics.json, parity.png, mis_test_cases.png, sensitivity.png, learning_curve.png,
models/*.joblib.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, ScalarFormatter  # noqa: E402

from turboai.ml import plots  # noqa: E402
from turboai.ml.surrogates import MLPConfig, MLPEnsemble, PODGP, ScalarGP, coverage, r2  # noqa: E402
from turboai_shape import RESULTS  # noqa: E402

TARGETS = ["zeta", "alpha2_deg", "mdot_per_m", "zweifel"]
PRETTY = {"a1": "a1 camber LE", "a2": "a2 camber mid", "a3": "a3 camber TE", "b1": "b1 thickness front",
          "b2": "b2 thickness rear", "dstagger": "Δ stagger", "M2is": "M2is", "alpha_in_deg": "incidence"}


def load(npz):
    d = np.load(npz, allow_pickle=True)
    names = [str(n) for n in d["Y_names"]]
    ok = np.abs(d["Y"][:, names.index("mass_imbalance")]) < 5e-3
    tr, te, od = (ok & (d["split"] == s) for s in ("train", "test", "ood"))
    return d, names, np.c_[d["Mis_SS"], d["Mis_PS"]], tr, te, od


def train(npz, out):
    """Fit all models, evaluate them in and out of the family, save models and metrics."""
    out = Path(out)
    (out / "models").mkdir(parents=True, exist_ok=True)
    d, names, Mis, tr, te, od = load(npz)
    X, Y, ids = d["X"], d["Y"], d["ids"]
    print(f"train {tr.sum()}  test {te.sum()}  out-of-family {od.sum()}")
    metrics = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "n_ood": int(od.sum()),
               "inputs": [str(n) for n in d["X_names"]], "scalars": {}}

    gps = {}
    for k in TARGETS:
        j, s = names.index(k), plots.SCALE.get(k, 1.0)
        gp = ScalarGP("raw").fit(X[tr], Y[tr, j])
        gps[k] = gp
        joblib.dump(gp, out / "models" / f"gp_{k}.joblib")
        m, sd = gp.predict(X[te])
        err = np.abs(m - Y[te, j]) * s
        metrics["scalars"][k] = {"r2": r2(Y[te, j], m), "mae": float(err.mean()), "max_err": float(err.max()),
                                 "coverage95": coverage(Y[te, j], m, sd),
                                 "length_scales": np.asarray(gp.length_scales()).tolist(),
                                 "range": [float(Y[:, j].min() * s), float(Y[:, j].max() * s)]}

    pod = PODGP(n_modes=10, feat="raw").fit(X[tr], Mis[tr])
    mlp = MLPEnsemble(MLPConfig(epochs=4000), feat="raw").fit(X[tr], Mis[tr])
    joblib.dump(pod, out / "models" / "podgp_mis.joblib")
    joblib.dump(mlp, out / "models" / "mlp_mis.joblib")
    metrics["mis"] = {}
    for name, model in (("POD-GP", pod), ("MLP-ensemble", mlp)):
        P = model.predict(X[te])[0]
        e = np.abs(P - Mis[te])
        metrics["mis"][name] = {"mae": float(e.mean()), "p95": float(np.percentile(e, 95)), "max": float(e.max()),
                                "r2": r2(Mis[te].ravel(), P.ravel())}
    metrics["mis"]["pod_energy"] = pod.energy.tolist()

    # out-of-family blades: the parametric models are blind to the bump by construction
    if od.any():
        e_case = np.abs(pod.predict(X[od])[0] - Mis[od]).mean(1)
        metrics["ood"] = {"podgp_wall_Mis_mae": float(e_case.mean()),
                          "per_case_podgp_wall_Mis_mae": dict(zip(map(str, ids[od]), e_case.tolist())),
                          "scalars": {}}
        for k in TARGETS:
            j, s = names.index(k), plots.SCALE.get(k, 1.0)
            metrics["ood"]["scalars"][k] = {"mae": float(np.abs(gps[k].predict(X[od])[0] - Y[od, j]).mean() * s)}

    # learning curve for the loss coefficient
    j = names.index("zeta")
    itr = np.where(tr)[0]
    curve = []
    for n in (16, 32, 64, len(itr)):
        rmse = []
        for seed in range(3 if n < len(itr) else 1):
            sub = np.random.default_rng(seed).choice(itr, n, replace=False)
            g = ScalarGP("raw").fit(X[sub], Y[sub, j])
            rmse.append(float(np.sqrt(np.mean((g.predict(X[te])[0] - Y[te, j]) ** 2)) * 100))
        curve.append([n, float(np.mean(rmse))])
    metrics["learning_curve_zeta_rmse_pp"] = curve

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: {q: v for q, v in m.items() if q != "length_scales"}
                      for k, m in metrics["scalars"].items()}, indent=1))
    print(json.dumps(metrics["mis"], indent=1))


def figures(npz, out):
    """Draw every figure from the saved models and metrics (no training)."""
    out = Path(out)
    d, names, Mis, tr, te, od = load(npz)
    X, Y, ids = d["X"], d["Y"], d["ids"]
    x_names = [str(n) for n in d["X_names"]]
    metrics = json.loads((out / "metrics.json").read_text())
    gps = {k: joblib.load(out / "models" / f"gp_{k}.joblib") for k in TARGETS}
    pod = joblib.load(out / "models" / "podgp_mis.joblib")
    mlp = joblib.load(out / "models" / "mlp_mis.joblib")

    truth, pred, std, r2s = {}, {}, {}, {}
    for k, gp in gps.items():
        pred[k], std[k] = gp.predict(X[te])
        truth[k], r2s[k] = Y[te, names.index(k)], metrics["scalars"][k]["r2"]
    plots.parity(truth, pred, std, r2s, out / "parity.png",
                 "Unseen blade shapes and operating points: GP surrogate vs CFD (bars: 95 % interval)")

    P1, S1 = pod.predict(X[te])
    P2, _ = mlp.predict(X[te])
    profiles = Path(npz).with_name(Path(npz).stem + "_profiles")
    outline = lambda cid: np.loadtxt(profiles / f"{cid}.dat") if (profiles / f"{cid}.dat").exists() else None  # noqa: E731
    err = np.abs(P1 - Mis[te]).mean(1)
    pick, best, worst = plots.spread_cases(err)
    Xte, ids_te = X[te], ids[te]
    titles = []
    for i in pick:
        r = dict(zip(x_names, Xte[i]))
        tag = " [best]" if i == best else " [worst]" if i == worst else ""
        titles.append(f"{ids_te[i]}: M2is={r['M2is']:.3f}, α={r['alpha_in_deg']:+.1f}°, Δstagger={r['dstagger']:+.1f}°\n"
                      f"mean |ΔMis| = {err[i]:.4f}{tag}")
    plots.mis_cases(d["x_stations"], Mis[te][pick], P1[pick], S1[pick], P2[pick], titles, out / "mis_test_cases.png",
                    "Blade Mach number for unseen blade shapes (inset) and operating points",
                    insets=[outline(ids_te[i]) for i in pick])

    plots.relevance(gps, [PRETTY.get(n, n) for n in x_names], out / "sensitivity.png",
                    "What drives each output once the shape varies? (GP automatic relevance determination)")

    curve = np.array(metrics["learning_curve_zeta_rmse_pp"])
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(*curve.T, "o-")
    ax.xaxis.set_major_locator(FixedLocator(curve[:, 0]))
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8]))
    for k, (n, e) in enumerate(curve):
        last = k == len(curve) - 1                    # the last label goes to the left, inside the axes
        ax.annotate(f"{e:.2f}", (n, e), textcoords="offset points", xytext=(-8, 6) if last else (6, 6),
                    ha="right" if last else "left", fontsize=9)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(ScalarFormatter())
        axis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("CFD cases in the training set")
    ax.set_ylabel("Test RMSE of ζ [% points]")
    ax.grid(alpha=0.3, which="both")
    ax.set_title("Data efficiency with 8 inputs")
    fig.tight_layout()
    fig.savefig(out / "learning_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train the phase 2 parametric surrogates.")
    ap.add_argument("npz")
    ap.add_argument("--out", default=str(RESULTS))
    ap.add_argument("--replot", action="store_true", help="only redraw the figures from saved models")
    a = ap.parse_args()
    if not a.replot:
        train(a.npz, a.out)
    figures(a.npz, a.out)
