"""Models, training loop and experiment log."""
import os
import random
import subprocess
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torchvision import models

from . import config as C
from .data import loader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LOG = C.RESULTS / "experiment_log.csv"


def use_amp():
    """Mixed precision gives NaN on GTX 16xx cards, so it stays off there."""
    return DEVICE == "cuda" and "GTX 16" not in torch.cuda.get_device_name(0)


def set_seed(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b),
                         nn.ReLU(), nn.MaxPool2d(2))


def build(name, pretrained=True):
    n = len(C.CLASSES)
    if name == "scratch":
        return nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256),
                             block(256, 256), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                             nn.Dropout(0.3), nn.Linear(256, n))
    if name == "resnet18":
        net = models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        net.fc = nn.Linear(net.fc.in_features, n)
    elif name == "efficientnet_b0":
        net = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        net.classifier[1] = nn.Linear(net.classifier[1].in_features, n)
    else:
        raise ValueError(name)
    return net


@torch.no_grad()
def predict(net, dl):
    """(logits, labels) as numpy arrays."""
    net.eval()
    out, ys = [], []
    for x, y in dl:
        out.append(net(x.to(DEVICE)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


def scores(y, pred):
    f1 = f1_score(y, pred, labels=range(len(C.CLASSES)), average="macro", zero_division=0)
    return float(f1), float(accuracy_score(y, pred))


def ckpt_path(tag, seed):
    return C.CKPT / f"{tag}_seed{seed}.pt"


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=C.ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def log_run(row):
    C.RESULTS.mkdir(exist_ok=True)
    old = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(LOG, index=False)


def train(tag, kind, seed, lr=None, aug="strong", freeze=False, epochs=None, notes=""):
    """tag: name of the experiment; kind: 'scratch' or 'finetune'."""
    set_seed(seed)
    arch = "scratch" if kind == "scratch" else C.MAIN
    lr = lr or C.LR[kind]
    epochs = epochs or C.EPOCHS[kind]
    dl = loader(C.TRAIN_DIRS, aug, seed, shuffle=True)
    val = loader(C.VAL)
    net = build(arch).to(DEVICE)
    if freeze:  # train only the new head; batchnorm statistics stay as pretrained
        head = net.fc if arch == "resnet18" else net.classifier
        for p in net.parameters():
            p.requires_grad = False
        for p in head.parameters():
            p.requires_grad = True
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=lr,
                            weight_decay=C.WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = nn.CrossEntropyLoss()
    amp = use_amp()
    scaler = torch.amp.GradScaler(enabled=amp)
    C.CKPT.mkdir(exist_ok=True)
    best, t0 = (-1.0, 0.0, 0), time.time()
    for ep in range(1, epochs + 1):
        net.train()
        if freeze:
            net.eval()
        total = 0.0
        for x, y in dl:
            x, y = x.to(DEVICE), y.to(DEVICE)
            opt.zero_grad()
            with torch.autocast(DEVICE, enabled=amp):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
        if not np.isfinite(total) and tag not in C.NEGATIVE:
            raise RuntimeError(f"{tag} seed={seed}: loss is NaN/inf at epoch {ep}")
        sched.step()
        logits, ys = predict(net, val)
        f1, acc = scores(ys, logits.argmax(1))
        print(f"{tag} seed={seed} epoch {ep}/{epochs} loss={total / len(dl.dataset):.3f} val_f1={f1:.4f}")
        if f1 > best[0]:
            best = (f1, acc, ep)
            torch.save({"state": net.state_dict(), "arch": arch, "classes": C.CLASSES,
                        "img": C.IMG}, ckpt_path(tag, seed))
    log_run({
        "run_id": f"{time.strftime('%Y%m%d-%H%M%S')}_{tag}_{seed}", "model": tag, "seed": seed,
        "hyperparams": f"arch={arch};lr={lr};wd={C.WD};epochs={epochs};batch={C.BATCH};"
                       f"img={C.IMG};aug={aug};freeze={freeze};amp={amp}",
        "val_macro_f1": best[0], "phone_macro_f1": np.nan, "val_acc": best[1],
        "phone_acc": np.nan, "best_epoch": best[2], "minutes": round((time.time() - t0) / 60, 1),
        "git_commit": git_commit(), "notes": notes,
    })


def load_net(tag, seed):
    ck = torch.load(ckpt_path(tag, seed), map_location=DEVICE, weights_only=True)
    net = build(ck["arch"], pretrained=False)
    net.load_state_dict(ck["state"])
    return net.to(DEVICE).eval()


def runs():
    """Every (tag, kind, seed, options) of the project."""
    kinds = ["scratch", "finetune"]
    for kind in kinds[::-1] if C.RUN else kinds:  # v2: the main model first
        for seed in C.SEEDS:
            yield kind, kind, seed, {}
    for tag, opts in C.NEGATIVE.items():
        yield tag, "finetune", C.SEEDS[0], {**opts, "notes": "negative experiment"}


def train_all(force=False):
    """Trains what has no checkpoint yet, so an interrupted session can be continued."""
    for tag, kind, seed, opts in runs():
        done = ckpt_path(tag, seed).exists() and LOG.exists() and (
            pd.read_csv(LOG)[["model", "seed"]] == [tag, seed]).all(axis=1).any()
        if force or not done:
            train(tag, kind, seed, **opts)
