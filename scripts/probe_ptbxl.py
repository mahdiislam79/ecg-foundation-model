"""Frozen-embedding evaluation on PTB-XL (Day 1, step 2).

For every <out>/embeddings/<model>.npy:
  1. legacy  : your notebooks' original protocol (single-superclass records, custom patient split,
               20-NN cosine, macro OvR AUROC). Run only to CHECK that the checkpoints load correctly:
               the numbers should match the notebooks (e.g. strong-aug SimCLR 0.854).
  2. linear  : standard protocol. Folds 1-8 train / 9 val / 10 test, multi-label, logistic-regression
               probe (weight decay chosen on fold 9), macro AUROC on fold 10 with 95% bootstrap CI.
               Label fractions 1% / 10% / 100% of the training folds (3 seeds for <100%).
  3. knn     : same split/tasks, 20-NN cosine with similarity-weighted label voting.

    python scripts/probe_ptbxl.py --ptbxl <PTB-XL> --out <results dir> [--tasks superdiagnostic all]

Writes <out>/ptbxl_probe_long.csv, <out>/ptbxl_legacy_check.csv and <out>/ptbxl_summary.md.
Resumable: finished (model, task, method, fraction, seed) rows are not recomputed.
"""
import argparse
import ast
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgssl import metrics, ptbxl  # noqa: E402


# ----------------------------------------------------------------------------- probes
def linear_probe(Etr, Ytr, Eva, Yva, Ete, device, wds=(0.0, 1e-4, 1e-3, 1e-2, 1e-1), steps=400, lr=1e-2):
    mu, sd = Etr.mean(0), Etr.std(0) + 1e-6
    f = lambda E: torch.from_numpy((E - mu) / sd).float().to(device)
    Xtr, Xva, Xte = f(Etr), f(Eva), f(Ete)
    ytr = torch.from_numpy(Ytr).float().to(device)
    pos = ytr.mean(0).clamp(1e-4, 1 - 1e-4)
    best = (-1, None, None)
    for wd in wds:
        torch.manual_seed(0)
        lin = torch.nn.Linear(Xtr.shape[1], Ytr.shape[1]).to(device)
        with torch.no_grad():
            lin.bias.copy_(torch.log(pos / (1 - pos)))
        opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
        bce = torch.nn.BCEWithLogitsLoss()
        best_wd = (-1, None)
        for step in range(1, steps + 1):
            opt.zero_grad()
            bce(lin(Xtr), ytr).backward()
            opt.step()
            if step % 25 == 0:
                with torch.no_grad():
                    v = metrics.macro_auroc(Yva, lin(Xva).cpu().numpy())
                if v > best_wd[0]:
                    best_wd = (v, {k: t.clone() for k, t in lin.state_dict().items()})
        if best_wd[0] > best[0]:
            best = (best_wd[0], wd, best_wd[1])
    lin.load_state_dict(best[2])
    with torch.no_grad():
        return lin(Xte).cpu().numpy(), best[0], best[1]


def knn_scores(Etr, Ytr, Ete, k=20, T=0.07, device="cpu"):
    a = torch.nn.functional.normalize(torch.from_numpy(Etr).float().to(device), dim=1)
    b = torch.nn.functional.normalize(torch.from_numpy(Ete).float().to(device), dim=1)
    Y = torch.from_numpy(Ytr).float().to(device)
    out = []
    for i in range(0, len(b), 1024):
        sim = b[i:i + 1024] @ a.T
        s, idx = sim.topk(min(k, a.shape[0]), dim=1)
        w = (s / T).exp()
        out.append(((w.unsqueeze(-1) * Y[idx]).sum(1) / w.sum(1, keepdim=True)).cpu().numpy())
    return np.concatenate(out)


# ----------------------------------------------------------------------------- legacy check
def legacy_knn(E, db, scp):
    """Exact re-implementation of the 'KNN PTBXL' cell in your notebooks."""
    from sklearn.metrics import roc_auc_score
    from sklearn.neighbors import KNeighborsClassifier
    d = scp[scp.diagnostic == 1]
    sup = db.scp.apply(lambda s: sorted({d.diagnostic_class[c] for c in s if c in d.index}))
    keep = (sup.apply(len) == 1).values
    E, y, pids = E[keep], sup[keep].str[0].values, db.patient_id.values[keep]
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
    uniq = np.sort(np.unique(pids))
    order = np.random.default_rng(42).permutation(len(uniq))
    cum = pd.Series(pids).value_counts().reindex(uniq[order]).cumsum().to_numpy()
    n_train_pat = int(np.searchsorted(cum, 10_000)) + 1
    tr = np.isin(pids, uniq[order][:n_train_pat])
    if (~tr).sum() == 0 or tr.sum() < 20:  # only happens on tiny test data
        return float("nan"), int(tr.sum()), int((~tr).sum())
    knn = KNeighborsClassifier(n_neighbors=20, metric="cosine", weights="distance").fit(E[tr], y[tr])
    prob = knn.predict_proba(E[~tr])
    return float(roc_auc_score(y[~tr], prob, multi_class="ovr", average="macro")), int(tr.sum()), int((~tr).sum())


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", nargs="+", default=["superdiagnostic", "all"])
    ap.add_argument("--fractions", nargs="+", type=float, default=[0.01, 0.1, 1.0])
    ap.add_argument("--fraction_tasks", nargs="+", default=["superdiagnostic"],
                    help="label fractions <1 are only run for these tasks")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n_boot", type=int, default=1000)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root, db, scp = ptbxl.load_meta(a.ptbxl)
    fold = db.strat_fold.values
    embs = {os.path.basename(f)[:-4]: f for f in sorted(glob.glob(os.path.join(a.out, "embeddings", "*.npy")))}
    if not embs:
        raise SystemExit("no embeddings found; run embed_ptbxl.py first")

    # 1. legacy check
    leg = [dict(model=m, legacy_macro_auroc=legacy_knn(np.load(f), db, scp)[0]) for m, f in embs.items()]
    pd.DataFrame(leg).to_csv(os.path.join(a.out, "ptbxl_legacy_check.csv"), index=False)
    print(pd.DataFrame(leg).to_string(index=False))

    # 2/3. standard protocol
    longf = os.path.join(a.out, "ptbxl_probe_long.csv")
    done = pd.read_csv(longf) if os.path.exists(longf) else pd.DataFrame()
    key = lambda r: (r["model"], r["task"], r["method"], float(r["fraction"]), int(r["seed"]))
    have = {key(r) for _, r in done.iterrows()}
    rows = done.to_dict("records")
    for task in a.tasks:
        classes, Y, keep = ptbxl.task_labels(db, scp, task)
        tr0, va, te = keep & (fold <= 8), keep & (fold == 9), keep & (fold == 10)
        for m, f in embs.items():
            E = np.load(f)
            fracs = a.fractions if task in a.fraction_tasks else [1.0]
            for frac in fracs:
                for seed in (a.seeds if frac < 1 else [0]):
                    tr = tr0.copy()
                    if frac < 1:
                        idx = np.where(tr0)[0]
                        rng = np.random.default_rng(seed)
                        tr = np.zeros_like(tr0)
                        tr[rng.choice(idx, max(int(round(frac * len(idx))), 10), replace=False)] = True
                    for method in ("linear", "knn"):
                        if (m, task, method, frac, seed) in have:
                            continue
                        if method == "linear":
                            S, val, wd = linear_probe(E[tr], Y[tr], E[va], Y[va], E[te], device)
                        else:
                            S, val, wd = knn_scores(E[tr], Y[tr], E[te], device=device), np.nan, np.nan
                        auc = metrics.macro_auroc(Y[te], S)
                        lo, hi = metrics.bootstrap_ci(Y[te], S, n=a.n_boot) if frac == 1 else (np.nan, np.nan)
                        rows.append(dict(model=m, task=task, n_classes=len(classes), method=method, fraction=frac,
                                         seed=seed, n_train=int(tr.sum()), test_macro_auroc=auc, ci_lo=lo, ci_hi=hi,
                                         val_macro_auroc=val, weight_decay=wd))
                        pd.DataFrame(rows).to_csv(longf, index=False)
                        print(f"{task:16s} {m:26s} {method:6s} frac={frac:<5} seed={seed}  AUROC={auc:.4f}")

    # summary
    df = pd.DataFrame(rows)
    sup_f = os.path.join(a.out, "supervised_results.csv")
    if os.path.exists(sup_f):
        df = pd.concat([df, pd.read_csv(sup_f)], ignore_index=True)
    g = df.groupby(["task", "method", "fraction", "model"]).agg(
        auroc=("test_macro_auroc", "mean"), sd=("test_macro_auroc", "std"),
        lo=("ci_lo", "mean"), hi=("ci_hi", "mean")).reset_index()
    fmt = lambda r: (f"{r.auroc:.3f}" + (f" [{r.lo:.3f}, {r.hi:.3f}]" if not np.isnan(r.lo) else "")
                     + (f" ± {r.sd:.3f}" if not np.isnan(r.sd) and r.sd > 0 else ""))
    lines = ["# PTB-XL results (frozen encoders unless marked supervised)", "",
             "Folds 1-8 train / 9 val / 10 test. Macro AUROC on fold 10; [95% bootstrap CI] at 100% labels; "
             "± = std over 3 label-subsampling seeds.", ""]
    for (task, method), gg in g.groupby(["task", "method"]):
        fr = sorted(gg.fraction.unique())
        lines += [f"## {task} / {method}", "", "| model | " + " | ".join(f"{int(100*x)}% labels" for x in fr) + " |",
                  "|---|" + "---|" * len(fr)]
        for m, gm in gg.groupby("model"):
            cells = [fmt(gm[gm.fraction == x].iloc[0]) if (gm.fraction == x).any() else "–" for x in fr]
            lines.append(f"| {m} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Legacy check (your notebooks' protocol; should match the notebook outputs)", "",
              pd.DataFrame(leg).round(3).to_markdown(index=False), ""]
    open(os.path.join(a.out, "ptbxl_summary.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
