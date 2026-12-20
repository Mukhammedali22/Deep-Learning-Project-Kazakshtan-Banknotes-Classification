"""All settings live here: change a value and rerun."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "public" / "train"
VAL = DATA / "public" / "val"
PHONE = DATA / "phone_test"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"

CLASSES = [f"{v}_tenge" for v in (1, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000)]

MAIN = "resnet18"          # or "efficientnet_b0" (needs ~6 GB at 320 px: use Colab or lower BATCH)
SEEDS = [42, 123, 2026]
IMG = 320                  # input size; coins are small in the frame
BATCH = 32
WORKERS = 4
WD = 1e-4
EPOCHS = {"scratch": 30, "finetune": 10}
LR = {"scratch": 1e-3, "finetune": 1e-4}

# experiments expected to hurt (negative results), one seed each
NEGATIVE = {
    "neg_weak_aug": dict(aug="weak"),
    "neg_frozen": dict(freeze=True, lr=1e-3),
    "neg_high_lr": dict(lr=1e-2),
}

BOOT = 2000
ECE_BINS = 15
THRESHOLDS = [0.5, 0.6, 0.7, 0.8, 0.9]
TARGET_ACC = 0.99          # threshold is picked on val: smallest one reaching this accuracy
