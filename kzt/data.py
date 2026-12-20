"""Datasets, transforms, class counts and leakage check."""
import hashlib
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config as C

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
EXT = {".jpg", ".jpeg", ".png"}


def files(folder):
    """[(path, class_index)] in a fixed order. Unknown class folders are an error."""
    if not folder.is_dir():
        raise FileNotFoundError(f"No folder {folder}")
    extra = {p.name for p in folder.iterdir() if p.is_dir()} - set(C.CLASSES)
    if extra:
        raise ValueError(f"Unknown class folders in {folder}: {sorted(extra)}")
    return [(p, i) for i, c in enumerate(C.CLASSES)
            for p in sorted((folder / c).glob("*")) if p.suffix.lower() in EXT]


def load(path):
    im = Image.open(path)
    im.draft("RGB", (640, 640))  # fast JPEG decode, still larger than the input size
    return ImageOps.exif_transpose(im).convert("RGB")


def transform(kind):
    norm = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if kind == "eval":
        return T.Compose([T.Resize(C.IMG), T.CenterCrop(C.IMG), *norm])
    if kind == "weak":
        return T.Compose([T.Resize(C.IMG), T.RandomCrop(C.IMG), *norm])
    # no flips: a mirrored digit never happens in real life
    return T.Compose([
        T.RandomResizedCrop(C.IMG, scale=(0.5, 1.0)),
        T.RandomRotation(25),
        T.ColorJitter(0.3, 0.3, 0.2, 0.02),
        T.RandomPerspective(0.2, p=0.5),
        *norm,
    ])


class Money(Dataset):
    def __init__(self, folder, kind="eval"):
        folders = folder if isinstance(folder, list) else [folder]
        self.items = [item for f in folders for item in files(f)]
        self.tf = transform(kind)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        return self.tf(load(path)), y


def seed_worker(_):
    s = torch.initial_seed() % 2**32
    random.seed(s)
    np.random.seed(s)


def loader(folder, kind="eval", seed=0, shuffle=False):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(Money(folder, kind), batch_size=C.BATCH, shuffle=shuffle,
                      num_workers=C.WORKERS, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=g)


def counts():
    splits = {"train": C.TRAIN_DIRS, "val": [C.VAL], "phone_test": [C.PHONE]}
    t = pd.DataFrame(index=C.CLASSES)
    for name, folders in splits.items():
        y = [i for f in folders if f.is_dir() for _, i in files(f)]
        t[name] = np.bincount(np.array(y, dtype=int), minlength=len(C.CLASSES))
    t.loc["TOTAL"] = t.sum()
    return t


def dhash(path):
    """64-bit difference hash of the picture."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("L").resize((9, 8), Image.BOX)
    p = np.asarray(im, dtype=np.int16)
    return int("".join("1" if b else "0" for b in (p[:, 1:] > p[:, :-1]).ravel()), 2)


def leakage():
    """Pairs of identical (md5) or identical-looking (dhash) files in different splits."""
    rows = []
    splits = [("train", f) for f in C.TRAIN_DIRS] + [("val", C.VAL), ("phone_test", C.PHONE)]
    for split, folder in splits:
        for p, _ in files(folder):
            rows.append((split, p.relative_to(C.ROOT).as_posix(),
                         hashlib.md5(p.read_bytes()).hexdigest(), dhash(p)))
    d = pd.DataFrame(rows, columns=["split", "file", "md5", "dhash"])
    found = []
    for key in ["md5", "dhash"]:
        for _, g in d.groupby(key):
            if g.split.nunique() > 1:
                found.append({"match": key, "files": " | ".join(g.file)})
    return pd.DataFrame(found, columns=["match", "files"])
