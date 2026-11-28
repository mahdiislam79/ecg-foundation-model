"""Embed every PTB-XL record with every frozen encoder (Day 1, step 1).

    python scripts/embed_ptbxl.py --ptbxl /content/drive/MyDrive/ptb-xl --ckpt_dir /content/drive/MyDrive/runs \
        --out /content/drive/MyDrive/ecg_results [--ecgfounder_repo ECGFounder --ecgfounder_ckpt .../12_lead_ECGFounder.pth]

Writes <out>/embeddings/<model>.npy (21,799 x d, in ptbxl_database.csv order) + embed_log.json.
Skips models whose embedding file already exists (safe to re-run after a Colab disconnect).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from ecgssl import models, ptbxl  # noqa: E402


@torch.no_grad()
def embed_array(enc, X, device, bs=256):
    out = []
    for i in range(0, len(X), bs):
        out.append(enc(torch.from_numpy(np.ascontiguousarray(X[i:i + bs])).float().to(device)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ptbxl", required=True)
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "..", "configs", "models.yaml"))
    ap.add_argument("--ecgfounder_repo"); ap.add_argument("--ecgfounder_ckpt")
    ap.add_argument("--only", nargs="*", help="embed only these model names")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(os.path.join(a.out, "embeddings"), exist_ok=True)
    logf = os.path.join(a.out, "embeddings", "embed_log.json")
    log = json.load(open(logf)) if os.path.exists(logf) else {}

    root, db, _ = ptbxl.load_meta(a.ptbxl)
    X = ptbxl.read_signals_100hz(root, db, cache=os.path.join(a.out, "cache", "ptbxl_100hz_mimicorder.npy"))
    print("PTB-XL", X.shape, "device", device)

    for m in yaml.safe_load(open(a.config))["models"]:
        if a.only and m["name"] not in a.only:
            continue
        f = os.path.join(a.out, "embeddings", f"{m['name']}.npy")
        if os.path.exists(f):
            print("exists, skip:", m["name"]); continue
        ck = os.path.join(a.ckpt_dir, m["ckpt"]) if m["ckpt"] else None
        if ck and not os.path.exists(ck):
            print(f"[warn] {m['name']}: checkpoint not found at {ck} -- skipped"); continue
        enc, info = models.load_encoder(m["kind"], ck, device)
        E = embed_array(enc, X, device)
        np.save(f, E.astype(np.float32))
        log[m["name"]] = {"ckpt": ck, "kind": m["kind"], "dim": int(E.shape[1]), **{k: str(v) for k, v in info.items()}}
        json.dump(log, open(logf, "w"), indent=2)
        print(f"{m['name']}: {E.shape}  ckpt epoch {info.get('epoch')}")

    if a.ecgfounder_repo and a.ecgfounder_ckpt:
        f = os.path.join(a.out, "embeddings", "ecgfounder_frozen.npy")
        if not os.path.exists(f):
            from tqdm.auto import tqdm
            enc = models.load_ecgfounder(a.ecgfounder_repo, a.ecgfounder_ckpt, device)
            E = []
            with torch.no_grad():
                for xb in tqdm(ptbxl.iter_signals_500hz(root, db), total=int(np.ceil(len(db) / 64)), desc="ECGFounder"):
                    E.append(enc(torch.from_numpy(xb).to(device)).float().cpu().numpy())
            E = np.concatenate(E)
            np.save(f, E.astype(np.float32))
            log["ecgfounder_frozen"] = {"ckpt": a.ecgfounder_ckpt, "dim": int(E.shape[1]),
                                        "preprocessing": "500 Hz, PTB-XL lead order, notch+bandpass+median, global z"}
            json.dump(log, open(logf, "w"), indent=2)
            print("ECGFounder:", E.shape)
    print("done ->", os.path.join(a.out, "embeddings"))


if __name__ == "__main__":
    main()
