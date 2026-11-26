"""Full-field flow prediction with a graph neural network (NVIDIA PhysicsNeMo MeshGraphNet).

The network receives the geometry through the mesh itself, not through shape parameters, so it
can be applied to any blade that can be meshed, including blades outside the parametric family.

Graph construction (one graph per CFD case)
-------------------------------------------
* Nodes: cell centres of the CFD mesh, sub-sampled on a two-level voxel grid (0.3 mm within
  3 mm of the wall, 1.5 mm elsewhere): about 5000 nodes instead of 40 000 cells, with most of
  them where the gradients are.
* Edges, two levels:
  - local edges: Delaunay triangulation of all nodes;
  - long-range edges: Delaunay triangulation of a 5 mm subset of the nodes. A steady flow field
    depends on the whole passage (the loading on one side depends on the throat and on the
    opposite side), and with local edges only, six message-passing layers would carry
    information just a few millimetres. The long-range level crosses the passage in a few hops.
  Edges crossing the blade are removed; all edges are stored in both directions.
* Node inputs (8): x / c, y / c, distance to the blade / c, distance to the neighbouring blades
  / c (one pitch above and below: it encodes the local passage width), unit normal of the
  nearest wall point (2), M2is, incidence / 10. The geometry enters only through these mesh-derived
  quantities, never through shape parameters.
* Edge inputs (4): dx / c, dy / c, |d| / c (relative position: translation invariance) and a flag
  marking long-range edges.
* Node outputs (4): Mach, p / P0, Ux / a0, Uy / a0, standardised with training-set statistics.

Model
-----
MeshGraphNet (Pfaff et al., ICLR 2021): encoder MLPs embed node and edge features, ``steps``
message-passing layers update edges from their end nodes and nodes from the sum of their
incoming edges (with residual connections), and a decoder MLP maps node embeddings to outputs.
Trained with Adam, one graph per step, cosine learning-rate decay. The loss is a mean squared
error in which nodes within 2 mm of the wall weigh five times more: the blade loading, the main
quantity of interest, lives there.

Usage::

    python -m turboai_shape.meshgraphnet build --name geo_v1
    python -m turboai_shape.meshgraphnet train --name geo_v1 --epochs 150 --out results/gnn
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from turboai.config import CHORD, GAMMA, PITCH, R_GAS, RUNS
from turboai_shape import RESULTS
from turboai.flow import isentropic_mach
from turboai.post.post import order_outline

P0_FIXED, T0_FIXED = 1.435e5, 420.0          # phase 2 inlet conditions
A0 = math.sqrt(GAMMA * R_GAS * T0_FIXED)     # stagnation speed of sound, velocity scale
NODE_FEATURES = ["x/c", "y/c", "wall distance/c", "neighbour-blade distance/c", "wall normal x",
                 "wall normal y", "M2is", "incidence/10"]
EDGE_FEATURES = ["dx/c", "dy/c", "|d|/c", "long-range"]
I_WALL, I_M2, I_ALPHA = 2, 6, 7              # column indices used elsewhere
OUT_NAMES = ["Mach", "p/P0", "Ux/a0", "Uy/a0"]
WALL_WEIGHT_BAND, WALL_WEIGHT = 2e-3, 5.0    # loss weight of the nodes close to the wall


# graph construction ---------------------------------------------------------------------------------
def _voxel_pick(xy, h):
    """Index of one point per occupied square cell of size h."""
    key = np.floor(xy / h).astype(np.int64)
    _, idx = np.unique(key[:, 0] * 1_000_003 + key[:, 1], return_index=True)
    return idx


def make_graph(fields_npz, M2is, alpha, **kw):
    """Build the graph of one case from its fields.npz (written by turboai.post.post.export_fields)."""
    f = np.load(fields_npz)
    targets = np.c_[f["Mach"], f["p"] / P0_FIXED, f["Ux"] / A0, f["Uy"] / A0]
    return graph_from_points(f["xy"], order_outline(f["blade_xy"].astype(np.float64)), M2is, alpha,
                             targets, **kw)


def _delaunay_edges(P, solid, max_length):
    """Undirected Delaunay edges of the points P that do not cross the blade and are not too long.

    An edge is tested at points spaced at most 0.2 mm apart along its length: a chord between two
    near-wall nodes can cut a convex wall even when its midpoint lies outside the blade, and a long
    edge can cross the thin trailing edge (under 1 mm) between widely spaced test points.
    """
    from scipy.spatial import Delaunay
    tri = Delaunay(P).simplices
    e = np.unique(np.sort(np.r_[tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1), axis=0)
    length = np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1)
    e, length = e[length < max_length], length[length < max_length]
    crosses = np.zeros(len(e), bool)
    for t in np.linspace(0.0, 1.0, int(np.ceil(length.max() / 2e-4)) + 2)[1:-1]:
        crosses |= solid.contains_points((1 - t) * P[e[:, 0]] + t * P[e[:, 1]])
    return e[~crosses]


def _outward_normals(blade):
    """Unit outward normals at the points of an ordered closed outline."""
    t = np.roll(blade, -1, 0) - np.roll(blade, 1, 0)
    n = np.c_[t[:, 1], -t[:, 0]] / np.linalg.norm(t, axis=1, keepdims=True)
    signed_area = 0.5 * np.sum(blade[:, 0] * np.roll(blade[:, 1], -1) - np.roll(blade[:, 0], -1) * blade[:, 1])
    return n if signed_area > 0 else -n          # (ty, -tx) points outwards for a counter-clockwise loop


def graph_from_points(xy, blade, M2is, alpha, targets=None, h_near=3e-4, h_far=1.5e-3, band=3e-3,
                      h_coarse=5e-3):
    """Graph from cell centres ``xy`` (N, 2) and an ordered blade outline; ``targets`` (N, 4) optional."""
    from matplotlib.path import Path as MPath
    from scipy.spatial import cKDTree
    xy = np.asarray(xy, dtype=np.float64)
    wall_dist, nearest = cKDTree(blade).query(xy)
    near, far = np.where(wall_dist < band)[0], np.where(wall_dist >= band)[0]
    sel = np.r_[near[_voxel_pick(xy[near], h_near)], far[_voxel_pick(xy[far], h_far)]]
    P = xy[sel]
    solid = MPath(blade)

    e_local = _delaunay_edges(P, solid, 6 * h_far)
    coarse = _voxel_pick(P, h_coarse)                    # node subset carrying the long-range edges
    e_long = coarse[_delaunay_edges(P[coarse], solid, 6 * h_coarse)]
    e = np.r_[e_local, e_long]
    level = np.r_[np.zeros(len(e_local)), np.ones(len(e_long))]
    e, level = np.r_[e, e[:, ::-1]], np.r_[level, level]  # both directions
    d = (P[e[:, 1]] - P[e[:, 0]]) / CHORD

    neighbours = np.vstack([blade + [0, PITCH], blade - [0, PITCH]])
    nb_dist = cKDTree(neighbours).query(P)[0]
    normal = _outward_normals(blade)[nearest[sel]]
    x_le = blade[:, 0].min()
    node_in = np.c_[(P[:, 0] - x_le) / CHORD, P[:, 1] / CHORD, wall_dist[sel] / CHORD, nb_dist / CHORD,
                    normal, np.full(len(P), M2is), np.full(len(P), alpha / 10.0)]
    as_t = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
    g = {"x": as_t(node_in), "e": as_t(np.c_[d, np.linalg.norm(d, axis=1), level]),
         "ei": torch.tensor(e.T.copy(), dtype=torch.long), "pos": as_t(P), "blade": as_t(blade)}
    if targets is not None:
        g["y"] = as_t(np.asarray(targets)[sel])
    return g


def build(name):
    """Convert every finished case of a phase 2 data set into a graph file (.pt).

    A graph is rebuilt whenever its case results are newer than the graph file, so recomputed cases
    never leave a stale graph behind.
    """
    d = RUNS / "datasets" / name
    out = RUNS / "gnn" / name
    out.mkdir(parents=True, exist_ok=True)
    rows = json.loads((d / "plan.json").read_text())
    n = 0
    for r in rows:
        f = d / "cases" / r["id"] / "results" / "fields.npz"
        target = out / f"{r['id']}.pt"
        if not f.exists() or (target.exists() and target.stat().st_mtime > f.stat().st_mtime):
            continue
        g = make_graph(f, r["M2is"], r["alpha_in_deg"])
        g["split"], g["id"] = r["split"], r["id"]
        torch.save(g, target)
        n += 1
        if n == 1:
            print(f"{r['id']}: {g['x'].shape[0]} nodes, {g['ei'].shape[1]} directed edges", flush=True)
    print(f"{n} graphs written -> {out}")


# training --------------------------------------------------------------------------------------------
def _pyg_graph(g):
    from torch_geometric.data import Data
    return Data(edge_index=g["ei"], num_nodes=g["x"].shape[0])


def _normalise(graphs, stats):
    for g in graphs:
        g["xn"] = (g["x"] - stats["x"][0]) / stats["x"][1]
        g["en"] = (g["e"] - stats["e"][0]) / stats["e"][1]
        if "y" in g:
            g["yn"] = (g["y"] - stats["y"][0]) / stats["y"][1]
        g["G"] = _pyg_graph(g)


def new_model(n_node=None, n_edge=None, hidden=64, steps=6):
    from physicsnemo.models.meshgraphnet import MeshGraphNet
    n_node, n_edge = n_node or len(NODE_FEATURES), n_edge or len(EDGE_FEATURES)
    return MeshGraphNet(n_node, n_edge, len(OUT_NAMES), processor_size=steps, hidden_dim_processor=hidden,
                        hidden_dim_node_encoder=hidden, hidden_dim_edge_encoder=hidden,
                        hidden_dim_node_decoder=hidden, aggregation="sum")


def _wall_weights(g):
    w = 1 + (WALL_WEIGHT - 1) * (g["x"][:, I_WALL] * CHORD < WALL_WEIGHT_BAND).float()
    return (w / w.mean())[:, None]


def train(name, out, epochs=80, hidden=64, steps=8, lr=1e-3, threads=6, extra=()):
    """Train on the 'train' graphs of data set ``name`` (and of the ``extra`` data sets).

    The model of the last epoch is kept: no epoch is selected by looking at the test set. The test
    error printed every five epochs is only for monitoring.
    """
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    graphs = [torch.load(p, weights_only=False) for p in sorted((RUNS / "gnn" / name).glob("*.pt"))]
    extra_graphs = [torch.load(p, weights_only=False) for nm in extra for p in sorted((RUNS / "gnn" / nm).glob("*.pt"))]
    split = {s: [g for g in graphs if g["split"] == s] for s in ("train", "test", "ood")}
    split["train"] += [g for g in extra_graphs if g["split"] == "train"]
    tr = split["train"]
    for g in tr:
        g["w"] = _wall_weights(g)
    stats = {k: (v.mean(0), v.std(0) + 1e-8) for k, v in
             (("x", torch.cat([g["x"] for g in tr])), ("y", torch.cat([g["y"] for g in tr])),
              ("e", torch.cat([g["e"] for g in tr])))}
    _normalise(graphs + extra_graphs, stats)

    cfg = dict(n_node=tr[0]["x"].shape[1], n_edge=tr[0]["e"].shape[1], hidden=hidden, steps=steps)
    model = new_model(**cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"MeshGraphNet: {n_params / 1e3:.0f}k parameters; graphs: "
          + ", ".join(f"{s} {len(v)}" for s, v in split.items()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 30)
    history, t0 = [], time.time()
    for ep in range(epochs):
        model.train()
        total = 0.0
        for i in torch.randperm(len(tr)).tolist():
            g = tr[i]
            loss = torch.mean(g["w"] * (model(g["xn"], g["en"], g["G"]) - g["yn"]) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item()
        sched.step()
        if ep % 5 == 0 or ep == epochs - 1:
            ev = evaluate(model, split["test"], stats, keep=True)
            wall = float(np.mean(wall_mis_errors(ev["preds"])))
            history.append([ep, total / len(tr), ev["rel_l2"]["Mach"], wall])
            print(f"epoch {ep:4d}  train loss {total / len(tr):.4f}  test rel. L2 (Mach) {ev['rel_l2']['Mach']:.4f}"
                  f"  test wall-Mis MAE {wall:.4f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
            torch.save({"model": model.state_dict(), "stats": stats, "cfg": cfg}, out / "mgn.pt")

    result = {"history": history, "n_params": n_params, "train_minutes": (time.time() - t0) / 60}
    for s in ("test", "ood"):
        if not split[s]:
            continue
        ev = evaluate(model, split[s], stats, keep=True)
        per_case = wall_mis_errors(ev["preds"])
        result[s] = {"rel_l2": ev["rel_l2"], "mae": ev["mae"], "wall_Mis_mae": float(np.mean(per_case)),
                     "per_case_wall_Mis_mae": {g["id"]: e for (g, _), e in zip(ev["preds"], per_case)}}
        plot_fields(ev["preds"], out / f"gnn_fields_{s}.png", s)
        print(s, json.dumps(result[s]["rel_l2"]), "wall Mis MAE", result[s]["wall_Mis_mae"], flush=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=1))


@torch.no_grad()
def evaluate(model, graphs, stats, keep=False):
    """Field errors per output over a set of graphs (physical units).

    ``rel_l2``: sqrt(sum (p - y)^2 / sum (y - mean_field(y))^2) = sqrt(1 - R^2), the error relative to
    the variation of each field. ``rel_l2_norm``: sqrt(sum (p - y)^2 / sum y^2), the error relative to
    the magnitude of the field, the convention of most field-surrogate papers (much smaller for a
    quantity that never approaches zero). ``mae``: mean absolute error.
    """
    model.eval()
    num, den, den_norm, mae, n, preds = torch.zeros(4), torch.zeros(4), torch.zeros(4), torch.zeros(4), 0, []
    for g in graphs:
        p = model(g["xn"], g["en"], g["G"]) * stats["y"][1] + stats["y"][0]
        num += ((p - g["y"]) ** 2).sum(0)
        den += ((g["y"] - g["y"].mean(0)) ** 2).sum(0)
        den_norm += (g["y"] ** 2).sum(0)
        mae += (p - g["y"]).abs().sum(0)
        n += len(p)
        if keep:
            preds.append((g, p))
    out = {"rel_l2": dict(zip(OUT_NAMES, (num / den).sqrt().tolist())),
           "rel_l2_norm": dict(zip(OUT_NAMES, (num / den_norm).sqrt().tolist())),
           "mae": dict(zip(OUT_NAMES, (mae / n).tolist()))}
    if keep:
        out["preds"] = preds
    return out


def wall_mis_errors(preds, band=1.5e-4):
    """Mean |Mis_GNN - Mis_CFD| on the graph nodes next to the wall, per case.

    Both values come from p / P0 on the same nodes (wall distance < band), so the comparison
    measures the network error only.
    """
    errs = []
    for g, p in preds:
        k = (g["x"][:, I_WALL].numpy() * CHORD) < band
        errs.append(float(np.abs(isentropic_mach(p[k, 1].clamp(1e-3, 1).numpy(), 1.0)
                                 - isentropic_mach(g["y"][k, 1].numpy(), 1.0)).mean()))
    return errs


def plot_fields(preds, out_png, split="test"):
    """Mach field: CFD, network and difference, for the median and the worst case of a split."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath
    from matplotlib.tri import Triangulation
    errs = [float((p[:, 0] - g["y"][:, 0]).abs().mean()) for g, p in preds]
    order = np.argsort(errs)
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.6))
    for row, i in enumerate((order[len(order) // 2], order[-1])):
        g, p = preds[i]
        P, blade = g["pos"].numpy() * 1e3, g["blade"].numpy() * 1e3
        tri = Triangulation(P[:, 0], P[:, 1])
        corners = P[tri.triangles]
        tri.set_mask(MPath(blade).contains_points(corners.mean(1))
                     | (np.ptp(corners[:, :, 0], 1) > 6) | (np.ptp(corners[:, :, 1], 1) > 6))
        y, yh = g["y"][:, 0].numpy(), p[:, 0].numpy()
        vmax = max(y.max(), yh.max())
        panels = ((y, "CFD (OpenFOAM)", "turbo", (0, vmax)), (yh, "MeshGraphNet", "turbo", (0, vmax)),
                  (yh - y, "Difference", "RdBu_r", (-0.1, 0.1)))
        for col, (val, title, cmap, lim) in enumerate(panels):
            ax = axs[row, col]
            im = ax.tripcolor(tri, val, cmap=cmap, vmin=lim[0], vmax=lim[1], shading="gouraud")
            ax.fill(*blade.T, color="0.75")
            ax.set_aspect("equal")
            ax.set_xlim(-25, 75)
            ax.set_ylim(-60, 30)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(title + (f" - {g['id']}" if col == 0 else ""), fontsize=10)
            fig.colorbar(im, ax=ax, shrink=0.8, label="ΔMach" if col == 2 else "Mach")
        M, a = g["x"][0, I_M2].item(), g["x"][0, I_ALPHA].item() * 10
        axs[row, 0].set_ylabel(f"M2is={M:.3f}, α={a:+.1f}°\n({'median' if row == 0 else 'worst'} case)")
    what = "unseen blade shapes" if split == "test" else "out-of-family blades (local bumps)"
    fig.suptitle(f"Mach number field on {what}: PhysicsNeMo MeshGraphNet vs CFD")
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)


# inference --------------------------------------------------------------------------------------------
def load_model(path):
    ck = torch.load(path, weights_only=False)
    model = new_model(**ck["cfg"])
    model.load_state_dict(ck["model"])
    return model.eval(), ck["stats"]


@torch.no_grad()
def predict_case(model, stats, fields_npz, M2is, alpha):
    """Run a trained model on the graph of one case; returns (graph, prediction in physical units)."""
    g = make_graph(fields_npz, M2is, alpha)
    _normalise([g], stats)
    return g, model(g["xn"], g["en"], g["G"]) * stats["y"][1] + stats["y"][0]


@torch.no_grad()
def predict_blade(model_path, params=None, bumps=None, M2is=0.9, alpha=0.0):
    """Predict the flow around a new blade without CFD: build it, mesh it, run the network.

    ``params`` are shape parameters of turboai.geometry.parametric (missing ones are zero) and
    ``bumps`` optional out-of-family deformations. Returns (blade outline, graph, prediction, seconds).
    """
    import tempfile
    import meshio
    from turboai.config import PROFILE
    from turboai.geometry.parametric import Ls89Family
    from turboai.mesh.cascade_mesh import PRESETS, build as build_mesh, resample_profile
    xy = Ls89Family(PROFILE).make(params or {}, bumps)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        msh = Path(tmp) / "blade.msh"
        build_mesh(xy, msh, **PRESETS["coarse"])
        m = meshio.read(msh)
    centres = np.vstack([m.points[c.data].mean(1)[:, :2] for c in m.cells if c.dim == 3])
    t_mesh = time.time() - t0
    model, stats = load_model(model_path)
    t0 = time.time()
    g = graph_from_points(centres, order_outline(resample_profile(xy, n=1600)), M2is, alpha)
    _normalise([g], stats)
    pred = model(g["xn"], g["en"], g["G"]) * stats["y"][1] + stats["y"][0]
    return xy, g, pred, {"mesh_s": t_mesh, "network_s": time.time() - t0}


def wall_curve(g, values, band=1.5e-4):
    """Values on the graph nodes next to the wall, split into suction and pressure side, vs x / c_ax."""
    from scipy.spatial import cKDTree
    blade = g["blade"].numpy()
    k = (g["x"][:, I_WALL].numpy() * CHORD) < band
    P = g["pos"].numpy()[k]
    _, j = cKDTree(blade).query(P)
    i_te = int(np.linalg.norm(blade - blade[0], axis=1).argmax())     # outline starts at the LE
    side_a = j <= i_te
    x_mid = 0.5 * (blade[:, 0].min() + blade[:, 0].max())
    a_low = blade[:i_te + 1][np.abs(blade[:i_te + 1, 0] - x_mid).argmin(), 1] < \
        blade[i_te:][np.abs(blade[i_te:, 0] - x_mid).argmin(), 1]
    suction = side_a if a_low else ~side_a
    xn = (P[:, 0] - blade[:, 0].min()) / np.ptp(blade[:, 0])
    out = {}
    for name, mask in (("SS", suction), ("PS", ~suction)):
        o = np.argsort(xn[mask])
        out[name] = (xn[mask][o], np.asarray(values)[k][mask][o])
    return out


def predict_command(a):
    """CLI: predict a blade, optionally run the CFD as well, and plot both."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.path import Path as MPath
    from matplotlib.tri import Triangulation
    params = {k: float(v) for k, v in (kv.split("=") for kv in a.params.split(",") if kv)} if a.params else {}
    bumps = None
    if a.bump:
        side, s0, w, amp = a.bump.split(",")
        bumps = [{"side": side, "s0": float(s0), "w": float(w), "amp": float(amp)}]
    xy, g, pred, timing = predict_blade(a.model, params, bumps, a.M2is, a.alpha)
    mis = isentropic_mach(pred[:, 1].clamp(1e-3, 1).numpy(), 1.0)
    print(f"mesh {timing['mesh_s']:.1f} s, network {timing['network_s'] * 1e3:.0f} ms")
    cfd = None
    if a.cfd:
        from turboai.dataset.phase2_campaign import run_one
        from turboai.dataset.phase1_campaign import wall_curves
        ds = RUNS / "datasets" / "gnn_checks"
        ds.mkdir(parents=True, exist_ok=True)
        row = {"id": a.case, **{k: params.get(k, 0.0) for k in ("a1", "a2", "a3", "b1", "b2", "dstagger")},
               "M2is": a.M2is, "alpha_in_deg": a.alpha, "bumps": bumps}
        _, status, dt = run_one(row, str(ds))
        xs = np.linspace(0, 1, 120)
        cfd = (xs, wall_curves(ds / "cases" / a.case / "results", xs), dt)
        print(f"CFD {status} in {dt:.0f} s")
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.3]})
    P, blade = g["pos"].numpy() * 1e3, g["blade"].numpy() * 1e3
    tri = Triangulation(P[:, 0], P[:, 1])
    c = P[tri.triangles]
    tri.set_mask(MPath(blade).contains_points(c.mean(1)) | (np.ptp(c[:, :, 0], 1) > 6) | (np.ptp(c[:, :, 1], 1) > 6))
    im = axs[0].tripcolor(tri, pred[:, 0].numpy(), cmap="turbo", shading="gouraud", vmin=0)
    axs[0].fill(*blade.T, color="0.75")
    axs[0].set_aspect("equal")
    axs[0].set_xlim(-25, 75)
    axs[0].set_ylim(-60, 30)
    axs[0].set_title(f"MeshGraphNet Mach field ({timing['network_s'] * 1e3:.0f} ms)")
    fig.colorbar(im, ax=axs[0], shrink=0.8, label="Mach")
    curves = wall_curve(g, mis)
    for side, colour in (("SS", "C0"), ("PS", "C3")):
        axs[1].plot(*curves[side], ".", ms=3, c=colour, label=f"MeshGraphNet, {side}")
    if cfd is not None:
        xs, (ss, ps), dt = cfd
        axs[1].plot(xs, ss, "k-", lw=1.5, label=f"CFD ({dt:.0f} s)")
        axs[1].plot(xs, ps, "k-", lw=1.5)
    axs[1].set_xlabel("x / c_ax")
    axs[1].set_ylabel("Isentropic Mach number")
    axs[1].grid(alpha=0.3)
    axs[1].legend(frameon=False)
    axs[1].set_title(f"Blade loading, M2is = {a.M2is:.2f}, α = {a.alpha:+.1f}°")
    fig.tight_layout()
    Path(a.png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.png, dpi=150)
    print("figure:", a.png)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PhysicsNeMo MeshGraphNet field surrogate.")
    ap.add_argument("cmd", choices=["build", "train", "predict"])
    ap.add_argument("--model", default=str(__import__('turboai_shape').RESULTS / "gnn" / "mgn.pt"), help="predict: trained model")
    ap.add_argument("--params", default="", help="predict: shape parameters, e.g. a2=0.01,b1=-0.1")
    ap.add_argument("--bump", default="", help="predict: side,s0,width,amplitude, e.g. upper,0.5,0.06,0.006")
    ap.add_argument("--M2is", type=float, default=0.9)
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--cfd", action="store_true", help="predict: also run the CFD for comparison")
    ap.add_argument("--png", default=str(RESULTS / "gnn" / "prediction.png"))
    ap.add_argument("--case", default="check", help="predict --cfd: name of the CFD case")
    ap.add_argument("--name", default="geo_v1")
    ap.add_argument("--out", default=str(RESULTS / "gnn"))
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--steps", type=int, default=8, help="message-passing layers")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--extra", nargs="*", default=[], help="train: additional data sets whose train graphs are added")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.name)
    elif a.cmd == "train":
        train(a.name, a.out, a.epochs, a.hidden, a.steps, threads=a.threads, extra=a.extra)
    else:
        predict_command(a)
