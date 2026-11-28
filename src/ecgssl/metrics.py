import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auroc(Y, S):
    """Macro AUROC over labels that have both classes present (others skipped)."""
    aucs = [roc_auc_score(Y[:, j], S[:, j]) for j in range(Y.shape[1]) if 0 < Y[:, j].sum() < len(Y)]
    return float(np.mean(aucs)) if aucs else float("nan")


def bootstrap_ci(Y, S, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(Y), len(Y))
        vals.append(macro_auroc(Y[i], S[i]))
    vals = np.array(vals)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def rankme(Z, eps=1e-7):
    """Garrido et al., ICML 2023 -- identical to the notebooks' implementation."""
    import torch
    s = torch.linalg.svdvals(torch.as_tensor(np.asarray(Z), dtype=torch.float64))
    p = s / s.sum() + eps
    return float(torch.exp(-(p * p.log()).sum()))
