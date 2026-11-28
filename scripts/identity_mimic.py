"""Identity vs. state, ECG side (C-ECG-2). Run on your LAPTOP, where MIMIC-IV-ECG lives.

Question: how much patient identity does each embedding carry across visits?
  query   = the ECG of each held-out TEST patient that is in splits/mimic_120k.csv (never seen in pretraining)
  gallery = a DIFFERENT ECG of the same patient (next study in time; earliest other one if none later)
            plus the second ECGs of all other test patients as distractors
  metric  = re-identification Recall@1 / @5 among N patients (chance = 1/N), overall and by time gap.
None of these ECGs were used for pretraining (pretraining used one ECG per TRAINING patient only).

    python scripts/identity_mimic.py --mimic_root E:/mimic_ecg --ckpt_dir runs --out results \
        [--n_patients 5000] [--ecgfounder_repo ecgfounder --ecgfounder_ckpt ecgfounder/checkpoint/12_lead_ECGFounder.pth]

Writes <out>/identity_mimic.csv and <out>/identity_mimic.md. Reading ~2 x N records takes ~1-2 min per 5k on an SSD.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgssl import models, ptbxl  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def read_100hz(path):
    """Identical to ECGPairs.read() in the notebooks (decimate 500->100 Hz, per-lead z)."""
    import wfdb
    from scipy.signal import decimate
    x = wfdb.rdrecord(path).p_signal.T
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = decimate(x, 5, axis=1)
    return ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)).astype(np.float32)


def read_500hz_ecgfounder(path):
    import wfdb
    x = np.nan_to_num(wfdb.rdrecord(path).p_signal.T)
    order = [0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11]  # MIMIC (aVF,aVL) -> standard (aVL,aVF), as ECGFounder's dataset.py
    return ptbxl.ecgfounder_preprocess(x[order])


def recall(Q, G, ks=(1, 5)):
    q = torch.nn.functional.normalize(torch.from_numpy(Q).float(), dim=1)
    g = torch.nn.functional.normalize(torch.from_numpy(G).float(), dim=1)
    ranks = []
    for i in range(0, len(q), 1024):
        sim = q[i:i + 1024] @ g.T
        true = sim[torch.arange(sim.shape[0]), torch.arange(i, i + sim.shape[0])]
        ranks.append((sim > true[:, None]).sum(1).numpy())
    r = np.concatenate(ranks)
    return {k: (r < k) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic_root", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--split", default=os.path.join(ROOT, "splits", "mimic_120k.csv"))
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "models.yaml"))
    ap.add_argument("--n_patients", type=int, default=5000)
    ap.add_argument("--ecgfounder_repo"); ap.add_argument("--ecgfounder_ckpt")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    split = pd.read_csv(a.split)
    rl = pd.read_csv(os.path.join(a.mimic_root, "record_list.csv"))
    tcol = "ecg_time" if "ecg_time" in rl.columns else None
    test = split[split.split == "test"]
    rl = rl[rl.subject_id.isin(test.subject_id)]
    pairs = []
    for sid, g in rl.groupby("subject_id"):
        if len(g) < 2:
            continue
        q = test[test.subject_id == sid].iloc[0]
        g = g.sort_values(tcol or "study_id")
        others = g[g.study_id != q.study_id]
        qrow = g[g.study_id == q.study_id]
        if tcol and len(qrow):
            later = others[pd.to_datetime(others[tcol]) > pd.to_datetime(qrow[tcol].iloc[0])]
            o = later.iloc[0] if len(later) else others.iloc[0]
            gap = abs((pd.to_datetime(o[tcol]) - pd.to_datetime(qrow[tcol].iloc[0])).days)
        else:
            o, gap = others.iloc[0], np.nan
        pairs.append(dict(subject_id=sid, q_path=q.path, g_path=o.path, gap_days=gap))
    pairs = pd.DataFrame(pairs).sample(frac=1, random_state=0).head(a.n_patients).reset_index(drop=True)
    print(f"{len(pairs)} test patients with >=2 ECGs (of {test.subject_id.nunique()} test patients)")

    from tqdm.auto import tqdm
    cache = os.path.join(a.out, "cache_identity_100hz.npz")
    if os.path.exists(cache) and len(np.load(cache)["Q"]) == len(pairs):
        Q, G = np.load(cache)["Q"], np.load(cache)["G"]
    else:
        Q = np.stack([read_100hz(os.path.join(a.mimic_root, p)) for p in tqdm(pairs.q_path, desc="query")])
        G = np.stack([read_100hz(os.path.join(a.mimic_root, p)) for p in tqdm(pairs.g_path, desc="gallery")])
        np.savez(cache, Q=Q, G=G)

    @torch.no_grad()
    def emb(enc, X):
        return np.concatenate([enc(torch.from_numpy(X[i:i + 256]).to(device)).float().cpu().numpy()
                               for i in range(0, len(X), 256)])

    bins = [(-1, 30, "<=30 d"), (30, 365, "31-365 d"), (365, 10 ** 6, ">1 y")]
    rows = []

    def score(name, EQ, EG):
        hit = recall(EQ, EG)
        r = dict(model=name, n=len(EQ), chance_r1=1 / len(EQ), r1=hit[1].mean(), r5=hit[5].mean())
        b = np.random.default_rng(0).integers(0, len(EQ), (1000, len(EQ)))
        r["r1_lo"], r["r1_hi"] = np.percentile(hit[1][b].mean(1), [2.5, 97.5])
        for lo, hi, lab in bins:
            m = (pairs.gap_days > lo) & (pairs.gap_days <= hi)
            r[f"r1_{lab}"] = hit[1][m.values].mean() if m.any() else np.nan
            r[f"n_{lab}"] = int(m.sum())
        rows.append(r)
        print(r)

    for m in yaml.safe_load(open(a.config))["models"]:
        ck = os.path.join(a.ckpt_dir, m["ckpt"]) if m["ckpt"] else None
        if ck and not os.path.exists(ck):
            print("[warn] missing", ck); continue
        enc, _ = models.load_encoder(m["kind"], ck, device)
        score(m["name"], emb(enc, Q), emb(enc, G))
    if a.ecgfounder_repo and a.ecgfounder_ckpt:
        enc = models.load_ecgfounder(a.ecgfounder_repo, a.ecgfounder_ckpt, device)
        EQ = np.concatenate([emb(enc, np.stack([read_500hz_ecgfounder(os.path.join(a.mimic_root, p)) for p in chunk]))
                             for chunk in np.array_split(pairs.q_path.values, max(1, len(pairs) // 256))])
        EG = np.concatenate([emb(enc, np.stack([read_500hz_ecgfounder(os.path.join(a.mimic_root, p)) for p in chunk]))
                             for chunk in np.array_split(pairs.g_path.values, max(1, len(pairs) // 256))])
        score("ecgfounder_frozen", EQ, EG)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "identity_mimic.csv"), index=False)
    md = ("# Patient re-identification across visits (MIMIC-IV-ECG held-out test patients)\n\n"
          f"Query = the patient's ECG in the test split; gallery = another ECG of the same patient among {len(pairs)} "
          f"patients (chance R@1 = {1/len(pairs):.5f}). Cosine similarity on frozen embeddings. "
          "Bracket = 95% bootstrap CI.\n\n" +
          df.assign(r1=lambda d: d.apply(lambda r: f"{r.r1:.3f} [{r.r1_lo:.3f}, {r.r1_hi:.3f}]", axis=1))
          .drop(columns=["r1_lo", "r1_hi"]).round(3).to_markdown(index=False) + "\n\n"
          "Read together with the PTB-XL diagnosis AUROCs (ptbxl_summary.md): high identity + high diagnosis = "
          "the embedding keeps both stable traits and clinical state; identity is also a privacy-relevant property.\n")
    open(os.path.join(a.out, "identity_mimic.md"), "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
