"""Extra comparison: a light pretrained model, MobileNetV3-Large. Run: python mobilenet.py

Same public data, seeds, augmentations and settings as the ResNet-18 of the main run.
Added after the phone test had been looked at, so it is a post-hoc comparison.
"""
import os

os.environ["KZT_RUN"] = ""  # always the main run, whatever the terminal has set

import numpy as np
import pandas as pd
from torch import nn
from torchvision import models

from kzt import config as C
from kzt import report as R
from kzt import train as T
from kzt.data import files, loader

TAG = "mobilenet"
C.MAIN = "mobilenet_v3_large"
_build = T.build


def build(name, pretrained=True):
    if name != C.MAIN:
        return _build(name, pretrained)
    net = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, len(C.CLASSES))
    return net


T.build = build  # train() and load_net() now know the extra architecture


def predictions(seed):
    net = T.load_net(TAG, seed)
    for split, folder in {"val": C.VAL, "phone": C.PHONE}.items():
        logits, y = T.predict(net, loader(folder))
        d = pd.DataFrame({"filename": [p.relative_to(folder).as_posix() for p, _ in files(folder)],
                          "true_label": [C.CLASSES[i] for i in y],
                          "pred_label": [C.CLASSES[i] for i in logits.argmax(1)]})
        z = pd.DataFrame(logits, columns=[f"logit_{c}" for c in C.CLASSES])
        p = pd.DataFrame(R.softmax(logits), columns=[f"prob_{c}" for c in C.CLASSES])
        pd.concat([d, z, p], axis=1).to_csv(R.pred_path(split, TAG, seed), index=False)


def summary():
    lines, coins = [], C.CLASSES.index("200_tenge") + 1
    for tag in ["finetune", TAG]:
        for split in ["val", "phone"]:
            y, preds = R.stack(split, tag)
            f1 = [T.scores(y, p)[0] for p in preds]
            line = f"{tag:9} {split:5} macro-F1 {np.mean(f1):.4f} ± {np.std(f1, ddof=1):.4f}"
            if split == "phone":
                line += (f" | coins {np.mean([(p[y < coins] == y[y < coins]).mean() for p in preds]):.1%}"
                         f", banknotes {np.mean([(p[y >= coins] == y[y >= coins]).mean() for p in preds]):.1%}")
            lines.append(line)
    # paired comparison: both models must list the photos in the same order
    assert R.read("phone", TAG, C.SEEDS[0])[2] == R.read("phone", "finetune", C.SEEDS[0])[2]
    y, a = R.stack("phone", TAG)
    _, b = R.stack("phone", "finetune")
    rng, n = np.random.default_rng(0), len(y)
    diff = []
    for _ in range(C.BOOT):
        i = rng.integers(0, n, n)
        diff.append(R.mean_f1(y, a, i) - R.mean_f1(y, b, i))
    lo, hi = R.ci(diff)
    every = np.arange(n)
    lines.append(f"mobilenet - resnet18 on phone_test: {R.mean_f1(y, a, every) - R.mean_f1(y, b, every):+.4f} "
                 f"[95% CI {lo:+.4f}, {hi:+.4f}]")
    for name, arch in [("resnet18", "resnet18"), ("mobilenet", C.MAIN)]:
        lines.append(f"{name}: {sum(p.numel() for p in build(arch, False).parameters()) / 1e6:.1f}M parameters")
    text = "\n".join(lines)
    (C.RESULTS / "mobilenet_summary.txt").write_text(text, encoding="utf-8")
    print(text)


def main():
    for seed in C.SEEDS:
        if not T.ckpt_path(TAG, seed).exists():  # an interrupted session continues here
            T.train(TAG, "finetune", seed, notes="extra architecture, added after seeing phone_test")
        predictions(seed)
    log = pd.read_csv(T.LOG)
    for i, r in log[log.model == TAG].iterrows():
        y, z, _ = R.read("phone", TAG, r.seed)
        log.loc[i, ["phone_macro_f1", "phone_acc"]] = T.scores(y, z.argmax(1))
    log.to_csv(T.LOG, index=False)
    summary()


if __name__ == "__main__":
    main()
