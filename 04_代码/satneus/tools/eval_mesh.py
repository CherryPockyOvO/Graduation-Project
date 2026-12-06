"""Geometry metrics between a reconstructed mesh and the ground-truth mesh (both in world coords).

    python tools/eval_mesh.py --pred exp/toy_sat/fusion/meshes/0200000_world.ply --gt data/toy_sat/gt_mesh.ply

Reports (in metres, or whatever unit the meshes use):
  accuracy  = mean dist pred->gt,  completeness = mean dist gt->pred,
  chamfer   = (acc + comp) / 2,  precision / recall / F-score at threshold tau.
"""
import argparse
import json

import numpy as np
import trimesh
from scipy.spatial import cKDTree


def sample(mesh, n, seed=0):
    np.random.seed(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    return np.asarray(pts)


def evaluate(pred_path, gt_path, n=200000, tau=None):
    pred = trimesh.load(pred_path)
    gt = trimesh.load(gt_path, force="mesh")
    diag = np.linalg.norm(gt.bounds[1] - gt.bounds[0])
    tau = tau if tau is not None else 0.01 * diag
    # a point cloud (e.g. the classical SPL baseline) is evaluated on its points directly
    p = sample(pred, n) if getattr(pred, "faces", None) is not None and len(pred.faces) else np.asarray(pred.vertices)
    g = sample(gt, n)
    d_pg, _ = cKDTree(g).query(p)
    d_gp, _ = cKDTree(p).query(g)
    acc, comp = float(d_pg.mean()), float(d_gp.mean())
    prec, rec = float((d_pg < tau).mean()), float((d_gp < tau).mean())
    f = 2 * prec * rec / max(prec + rec, 1e-8)
    return dict(accuracy=acc, completeness=comp, chamfer=(acc + comp) / 2, tau=tau,
                precision=prec, recall=rec, fscore=f, gt_bbox_diag=float(diag))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--tau", type=float, default=None, help="F-score threshold (default 1%% of GT bbox diagonal)")
    ap.add_argument("--out", default=None, help="optional json output")
    args = ap.parse_args()
    res = evaluate(args.pred, args.gt, args.n, args.tau)
    for k, v in res.items():
        print(f"{k:>14s}: {v:.5f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
