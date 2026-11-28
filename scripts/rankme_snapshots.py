"""Does label-free RankMe track downstream performance across training? (A3, optional on Day 3)

    python scripts/rankme_snapshots.py --ptbxl <PTB-XL> --run_dir <runs/jepa_vit1d> --kind vit1d --out <results dir>

For every epoch_*.pt in run_dir: embed PTB-XL, compute RankMe on the training-fold embeddings
(no labels) and the superdiagnostic linear-probe macro AUROC on fold 9 (val) and fold 10 (test).
Reports Spearman correlation between RankMe and AUROC.
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ecgssl import metrics, models, ptbxl  # noqa: E402
from embed_ptbxl import embed_array  # noqa: E402
from probe_ptbxl import linear_probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--kind", required=True, choices=["resnet1d", "vit1d"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--every", type=int, default=1, help="use every n-th snapshot to save time")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root, db, scp = ptbxl.load_meta(a.ptbxl)
    X = ptbxl.read_signals_100hz(root, db, cache=os.path.join(a.out, "cache", "ptbxl_100hz_mimicorder.npy"))
    classes, Y, keep = ptbxl.task_labels(db, scp, "superdiagnostic")
    fold = db.strat_fold.values
    tr, va, te = keep & (fold <= 8), keep & (fold == 9), keep & (fold == 10)
    snaps = sorted(glob.glob(os.path.join(a.run_dir, "epoch_*.pt")),
                   key=lambda p: int(re.findall(r"epoch_(\d+)", p)[0]))[:: a.every]
    if os.path.exists(os.path.join(a.run_dir, "best.pt")):
        snaps.append(os.path.join(a.run_dir, "best.pt"))
    if not snaps:
        raise SystemExit(f"no epoch_*.pt in {a.run_dir}")
    run = os.path.basename(os.path.normpath(a.run_dir))
    outf = os.path.join(a.out, f"rankme_vs_probe_{run}.csv")
    rows = pd.read_csv(outf).to_dict("records") if os.path.exists(outf) else []
    have = {r["snapshot"] for r in rows}
    for p in snaps:
        name = os.path.basename(p)
        if name in have:
            continue
        enc, info = models.load_encoder(a.kind, p, device)
        E = embed_array(enc, X, device)
        S, val, wd = linear_probe(E[tr], Y[tr], E[va], Y[va], E[te], device, wds=(1e-3,), steps=200)
        rows.append(dict(snapshot=name, epoch=info["epoch"], rankme_train_folds=metrics.rankme(E[fold <= 8]),
                         val_auroc=val, test_auroc=metrics.macro_auroc(Y[te], S)))
        pd.DataFrame(rows).to_csv(outf, index=False)
        print(rows[-1])
    df = pd.DataFrame(rows)
    s = df[df.snapshot != "best.pt"]
    rho_v = spearmanr(s.rankme_train_folds, s.val_auroc)
    rho_t = spearmanr(s.rankme_train_folds, s.test_auroc)
    best_rank = s.loc[s.rankme_train_folds.idxmax()]
    best_val = s.loc[s.val_auroc.idxmax()]
    md = (f"# RankMe vs. linear-probe AUROC across snapshots: {run}\n\n"
          f"{len(s)} snapshots. Spearman(RankMe, val AUROC) = {rho_v.statistic:.2f} (p={rho_v.pvalue:.3g}); "
          f"Spearman(RankMe, test AUROC) = {rho_t.statistic:.2f} (p={rho_t.pvalue:.3g}).\n\n"
          f"- Selected by max RankMe: epoch {best_rank.epoch}, test AUROC {best_rank.test_auroc:.3f}\n"
          f"- Selected by max val AUROC: epoch {best_val.epoch}, test AUROC {best_val.test_auroc:.3f}\n\n"
          "Caveat: RankMe here is computed on PTB-XL training-fold embeddings, not on MIMIC pretraining data.\n\n"
          + df.round(4).to_markdown(index=False) + "\n")
    open(os.path.join(a.out, f"rankme_vs_probe_{run}.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
