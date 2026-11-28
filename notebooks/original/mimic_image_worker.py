"""Worker for ECG_mimic_images.ipynb: render one MIMIC record to one paper-ECG PNG.

Lives in a module (not the notebook) so multiprocessing 'spawn' on Windows can import it.
Calls ecg-image-kit in-process (no subprocess per record: interpreter + matplotlib start-up
would cost more than the render itself).
"""
import os, sys, random, shutil, tempfile, zlib, warnings

GEN_DIR = r"F:\ECG_foundation_model\ecg-image-kit\codes\ecg-image-generator"
warnings.filterwarnings("ignore")


def init_worker():
    # generator uses cwd-relative paths (Fonts/, config.yaml)
    os.chdir(GEN_DIR)
    sys.path.insert(0, GEN_DIR)
    import matplotlib
    matplotlib.use("Agg")


def render(job):
    """job = (record_base, out_png, flags, resolution). record_base: path without extension.
    Returns (out_png, None) on success, (out_png, error_str) on failure."""
    record_base, out_png, flags, resolution = job
    if os.path.exists(out_png):
        return out_png, None
    from gen_ecg_image_from_data import get_parser, run_single_file

    # ponytail: seed from study id -> same record+variant always renders the same image
    seed = zlib.crc32(os.path.basename(out_png).encode())
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed % 2**32)
    except Exception:
        pass

    tmp = tempfile.mkdtemp(prefix="ecgimg_")
    try:
        args = get_parser().parse_args(
            ["-i", record_base + ".dat", "-hea", record_base + ".hea",
             "-st", "0", "-o", tmp, "-r", str(resolution)] + list(flags))
        n = run_single_file(args)
        pngs = [f for f in os.listdir(tmp) if f.endswith(".png")]
        if not pngs:
            return out_png, "no png produced"
        os.makedirs(os.path.dirname(out_png), exist_ok=True)
        shutil.move(os.path.join(tmp, sorted(pngs)[0]), out_png + ".part")
        os.replace(out_png + ".part", out_png)     # atomic: resume never sees half files
        return out_png, None
    except Exception as e:
        import traceback; return out_png, traceback.format_exc()[-600:]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)       # drops the rewritten .dat/.hea/json/csv too
