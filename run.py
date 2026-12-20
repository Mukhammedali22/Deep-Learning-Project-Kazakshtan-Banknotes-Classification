"""python run.py check | train | eval | all | metrics | pack"""
import platform
import subprocess
import sys
import zipfile

import matplotlib
import numpy
import pandas
import sklearn
import torch
import torchvision

from kzt import config as C
from kzt.data import counts, leakage


def environment():
    for m in [torch, torchvision, sklearn, numpy, pandas, matplotlib]:
        print(f"{m.__name__}=={m.__version__}")
    print("python", platform.python_version())
    print("device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor() or "CPU")
    print("run:", C.RUN or "main", "->", C.RESULTS.name)
    print("rerun: python run.py all")


def check():
    """Stops before training if the test set is incomplete, leaks or is not in git."""
    environment()
    table = counts()
    print(table.to_string())
    C.RESULTS.mkdir(exist_ok=True)
    table.to_csv(C.RESULTS / "class_counts.csv")
    missing = [c for c in C.CLASSES if (table.loc[c] == 0).any()]
    if missing:
        sys.exit(f"Some split has no photos of: {missing}")
    found = leakage()
    found.to_csv(C.RESULTS / "leakage.csv", index=False)
    print(f"cross-split duplicates: {len(found)}")
    if len(found):
        print(found.to_string(index=False))
        sys.exit("Remove the duplicates (see results/leakage.csv) before training.")
    if (C.ROOT / ".git").exists():
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--", "data/phone_test"],
                                        cwd=C.ROOT, text=True)
        tracked = subprocess.check_output(["git", "ls-files", "data/phone_test"], cwd=C.ROOT, text=True)
        if dirty or not tracked:
            sys.exit("Commit data/phone_test to git before training.")
    else:
        sys.exit("No git repository: phone_test must be committed before training.")


def metrics():
    """Main numbers recomputed from the saved predictions only; writes nothing."""
    from kzt import report as r
    print(r.seeds_table().to_string(index=False))
    b = r.paired_bootstrap()
    print(f"finetune - scratch on phone_test: {b['diff']:+.4f} [95% CI {b['lo']:+.4f}, {b['hi']:+.4f}]")
    print(pandas.DataFrame([r.domain_drop(t) for t in r.MODELS]).to_string(index=False))
    for seed in C.SEEDS:
        y, z, _ = r.read("phone", "finetune", seed)
        t = r.temperature(seed)
        print(f"seed {seed}: T={t:.3f} ECE before {r.bins(y, r.softmax(z))[1]:.4f} "
              f"after {r.bins(y, r.softmax(z, t))[1]:.4f}")


def pack():
    """Archive for Colab/Kaggle: code, data, git history and saved results."""
    keep = ["kzt", "data/public", "data/phone_test", C.RESULTS.name, ".git", "run.py", "project.ipynb",
            "build_dataset.py", "prepare_phone.py",
            "synth.py", "data/web_ready", "predict.py", "README.md", "requirements.txt", ".gitignore"]
    with zipfile.ZipFile(C.ROOT / "kzt_colab.zip", "w", zipfile.ZIP_STORED) as z:
        for name in keep:
            p = C.ROOT / name
            for f in [p] if p.is_file() else sorted(p.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts:
                    z.write(f, f.relative_to(C.ROOT))
    print("kzt_colab.zip written")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "pack":
        pack()
    elif cmd == "metrics":
        metrics()
    elif cmd in ("check", "train", "eval", "all"):
        if cmd != "eval":
            check()
        if cmd in ("train", "all"):
            from kzt.train import train_all
            train_all()
        if cmd in ("eval", "all"):
            matplotlib.use("Agg")
            from kzt.report import evaluate
            evaluate()
    else:
        sys.exit(__doc__)
