"""Supervised-from-scratch baseline: the same ResNet1d trained end-to-end on PTB-XL (Day 1, step 3).

    python scripts/train_supervised.py --ptbxl <PTB-XL> --out <results dir>

Trains on folds 1-8, picks the epoch with best fold-9 macro AUROC, reports fold-10 macro AUROC (+ bootstrap CI).
Runs: superdiagnostic at 1% / 10% / 100% labels (3 seeds for <100%), and `all` at 100%.
Appends rows to <out>/supervised_results.csv (same columns as ptbxl_probe_long.csv, method="supervised").
~2-5 min per run on a Colab T4.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgssl import metrics, models, ptbxl  # noqa: E402


def train_one(X, Y, tr, va, te, device, epochs=40, bs=128, lr=1e-3, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    enc = models.ResNet1d()
    net = torch.nn.Sequential(enc, torch.nn.Linear(enc.out_dim, Y.shape[1])).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    bce = torch.nn.BCEWithLogitsLoss()
    Xt = torch.from_numpy(np.asarray(X)).float()
    Yt = torch.from_numpy(Y).float()
    tr_idx = np.where(tr)[0]

    def predict(mask):
        net.eval(); out = []
        with torch.no_grad():
            for i in np.array_split(np.where(mask)[0], max(1, mask.sum() // 512)):
                out.append(torch.sigmoid(net(Xt[i].to(device))).cpu().numpy())
        return np.concatenate(out)

    best = (-1, None, -1)
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(tr_idx)
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            opt.zero_grad()
            bce(net(Xt[b].to(device)), Yt[b].to(device)).backward()
            opt.step()
        sched.step()
        v = metrics.macro_auroc(Y[va], predict(va))
        if v > best[0]:
            best = (v, {k: t.detach().clone() for k, t in net.state_dict().items()}, ep)
    net.load_state_dict(best[1])
    return predict(te), best[0], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--runs", default="superdiagnostic:0.01,superdiagnostic:0.1,superdiagnostic:1.0,all:1.0")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root, db, scp = ptbxl.load_meta(a.ptbxl)
    X = ptbxl.read_signals_100hz(root, db, cache=os.path.join(a.out, "cache", "ptbxl_100hz_mimicorder.npy"))
    fold = db.strat_fold.values
    outf = os.path.join(a.out, "supervised_results.csv")
    rows = pd.read_csv(outf).to_dict("records") if os.path.exists(outf) else []
    have = {(r["task"], float(r["fraction"]), int(r["seed"])) for r in rows}
    for spec in a.runs.split(","):
        task, frac = spec.split(":"); frac = float(frac)
        classes, Y, keep = ptbxl.task_labels(db, scp, task)
        tr0, va, te = keep & (fold <= 8), keep & (fold == 9), keep & (fold == 10)
        for seed in ([0, 1, 2] if frac < 1 else [0]):
            if (task, frac, seed) in have:
                continue
            tr = tr0.copy()
            if frac < 1:
                idx = np.where(tr0)[0]
                tr = np.zeros_like(tr0)
                tr[np.random.default_rng(seed).choice(idx, max(int(round(frac * len(idx))), 10), replace=False)] = True
            S, val, ep = train_one(X, Y, tr, va, te, device, epochs=a.epochs, seed=seed)
            auc = metrics.macro_auroc(Y[te], S)
            lo, hi = metrics.bootstrap_ci(Y[te], S) if frac == 1 else (np.nan, np.nan)
            rows.append(dict(model="supervised_resnet1d_scratch", task=task, n_classes=len(classes),
                             method="supervised", fraction=frac, seed=seed, n_train=int(tr.sum()),
                             test_macro_auroc=auc, ci_lo=lo, ci_hi=hi, val_macro_auroc=val, weight_decay=1e-4,
                             best_epoch=ep))
            pd.DataFrame(rows).to_csv(outf, index=False)
            print(f"supervised {task} frac={frac} seed={seed}: test AUROC {auc:.4f} (val {val:.4f}, ep {ep})")


if __name__ == "__main__":
    main()
