"""All settings live here: change a value and rerun."""
import os
from pathlib import Path

# "" is the main run (public data only). "v2" (set KZT_RUN=v2) adds the synthetic
# coin images from synth.py and writes to results_v2/ and checkpoints_v2/, so the
# first run is never overwritten.
RUN = os.environ.get("KZT_RUN", "")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "public" / "train"
VAL = DATA / "public" / "val"
PHONE = DATA / "phone_test"
EXTRA_TRAIN = {"v2": [DATA / "web_ready"]}
TRAIN_DIRS = [TRAIN, *EXTRA_TRAIN.get(RUN, [])]
SUFFIX = f"_{RUN}" if RUN else ""
RESULTS = ROOT / f"results{SUFFIX}"
CKPT = ROOT / f"checkpoints{SUFFIX}"

CLASSES = [f"{v}_tenge" for v in (1, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000)]

MAIN = "resnet18"          # or "efficientnet_b0" (needs ~6 GB at 320 px: use Colab or lower BATCH)
SEEDS = [42, 123, 2026]
IMG = 320                  # input size; coins are small in the frame
BATCH = 32
WORKERS = 4
WD = 1e-4
EPOCHS = {"scratch": 30, "finetune": 10}
LR = {"scratch": 1e-3, "finetune": 1e-4}

# experiments expected to hurt (negative results), one seed each, main run only
NEGATIVE = {
    "neg_weak_aug": dict(aug="weak"),
    "neg_frozen": dict(freeze=True, lr=1e-3),
    "neg_high_lr": dict(lr=1e-2),
}

if RUN:
    NEGATIVE = {}
BOOT = 2000
ECE_BINS = 15
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
TARGET_ACC = 0.99          # threshold is picked on val: smallest one reaching this accuracy
