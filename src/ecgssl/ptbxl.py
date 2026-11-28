"""PTB-XL loading with the standard benchmark protocol (Strodthoff et al., IEEE JBHI 2021).

- Folds: strat_fold 1-8 train, 9 validation, 10 test (the dataset's recommended split; patient-disjoint).
- Tasks (multi-label, records without any label for the task are dropped, as in the benchmark code):
    superdiagnostic (5), diagnostic (44), form (19), rhythm (12), all (71)
- Signals for YOUR encoders: records100 (100 Hz, 10 s), reordered to the MIMIC-IV-ECG lead order the
  encoders were pretrained on (aVL/aVF swapped vs PTB-XL), per-lead z-score -- identical to the
  evaluation cells in your notebooks.
"""
import ast
import os

import numpy as np
import pandas as pd

PTBXL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
MIMIC_LEADS = ["I", "II", "III", "AVR", "AVF", "AVL", "V1", "V2", "V3", "V4", "V5", "V6"]
TO_MIMIC = [PTBXL_LEADS.index(l) for l in MIMIC_LEADS]  # [0,1,2,3,5,4,6,...]
TASKS = ["superdiagnostic", "diagnostic", "form", "rhythm", "all"]


def find_root(root):
    """Accept either the folder that contains ptbxl_database.csv or any parent of it."""
    for dp, _, fs in os.walk(root):
        if "ptbxl_database.csv" in fs:
            return dp
    raise FileNotFoundError(f"ptbxl_database.csv not found under {root}")


def load_meta(root):
    root = find_root(root)
    db = pd.read_csv(os.path.join(root, "ptbxl_database.csv"), index_col="ecg_id")
    db["scp"] = db.scp_codes.apply(ast.literal_eval)
    scp = pd.read_csv(os.path.join(root, "scp_statements.csv"), index_col=0)
    return root, db, scp


def task_labels(db, scp, task):
    """Return (classes, Y [n_records x n_classes] uint8, keep mask)."""
    if task == "superdiagnostic":
        d = scp[scp.diagnostic == 1]
        lab = db.scp.apply(lambda s: sorted({d.diagnostic_class[c] for c in s if c in d.index}))
    elif task == "diagnostic":
        d = scp[scp.diagnostic == 1]
        lab = db.scp.apply(lambda s: sorted({c for c in s if c in d.index}))
    elif task in ("form", "rhythm"):
        d = scp[scp[task] == 1]
        lab = db.scp.apply(lambda s: sorted({c for c in s if c in d.index}))
    elif task == "all":
        lab = db.scp.apply(lambda s: sorted({c for c in s if c in scp.index}))
    else:
        raise ValueError(task)
    classes = sorted({c for l in lab for c in l})
    idx = {c: i for i, c in enumerate(classes)}
    Y = np.zeros((len(db), len(classes)), np.uint8)
    for r, l in enumerate(lab):
        for c in l:
            Y[r, idx[c]] = 1
    keep = Y.sum(1) > 0
    return classes, Y, keep


def read_signals_100hz(root, db, cache=None):
    """(N,12,1000) float32 in MIMIC lead order, per-lead z-score. Cached to .npy if `cache`."""
    if cache and os.path.exists(cache):
        X = np.load(cache, mmap_mode="r")
        if len(X) == len(db):
            return X
    import wfdb
    from tqdm.auto import tqdm
    X = np.empty((len(db), 12, 1000), np.float32)
    for i, fn in enumerate(tqdm(db.filename_lr.tolist(), desc="PTB-XL 100 Hz")):
        x = wfdb.rdrecord(os.path.join(root, fn)).p_signal.T[TO_MIMIC]
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        X[i] = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        np.save(cache, X)
    return X


def ecgfounder_preprocess(x500):
    """ECGFounder's own pipeline (their dataset.py/util.py): PTB-XL/standard lead order,
    50 Hz notch -> Butterworth 0.67-40 Hz -> 0.4 s median baseline removal -> GLOBAL z-score."""
    from scipy.signal import butter, filtfilt, iirnotch, medfilt
    fs = 500
    b, a = iirnotch(50, 30, fs)
    y = np.stack([filtfilt(b, a, c) for c in x500])
    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    y = np.stack([filtfilt(b, a, c) for c in y])
    k = int(0.4 * fs) + 1
    k += (k % 2 == 0)
    y = y - np.stack([medfilt(c, kernel_size=k) for c in y])
    return ((y - y.mean()) / (y.std() + 1e-8)).astype(np.float32)


def iter_signals_500hz(root, db, batch=64):
    import wfdb
    buf = []
    for fn in db.filename_hr.tolist():
        x = wfdb.rdrecord(os.path.join(root, fn)).p_signal.T  # PTB-XL order = ECGFounder order
        buf.append(ecgfounder_preprocess(np.nan_to_num(x)))
        if len(buf) == batch:
            yield np.stack(buf); buf = []
    if buf:
        yield np.stack(buf)
