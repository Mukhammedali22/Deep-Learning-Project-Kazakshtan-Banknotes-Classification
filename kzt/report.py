"""Final evaluation. Every metric here is computed from the saved prediction files."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay

from . import config as C
from .data import files, load, loader
from .train import LOG, load_net, predict, runs, scores

MODELS = ["scratch", "finetune"]


def softmax(z, t=1.0):
    return torch.softmax(torch.tensor(z) / t, 1).numpy()


def pred_path(split, tag, seed):
    name = f"preds_{tag}_seed{seed}.csv" if split == "phone" else f"valpreds_{tag}_seed{seed}.csv"
    return C.RESULTS / name


def save_predictions():
    """The one pass over phone_test: run all trained models and write their outputs."""
    for split, folder in {"val": C.VAL, "phone": C.PHONE}.items():
        dl = loader(folder)
        names = [p.relative_to(folder).as_posix() for p, _ in files(folder)]
        for tag, _, seed, _ in runs():
            logits, y = predict(load_net(tag, seed), dl)
            d = pd.DataFrame({"filename": names,
                              "true_label": [C.CLASSES[i] for i in y],
                              "pred_label": [C.CLASSES[i] for i in logits.argmax(1)]})
            z = pd.DataFrame(logits, columns=[f"logit_{c}" for c in C.CLASSES])
            p = pd.DataFrame(softmax(logits), columns=[f"prob_{c}" for c in C.CLASSES])
            pd.concat([d, z, p], axis=1).to_csv(pred_path(split, tag, seed), index=False)
    log = pd.read_csv(LOG)
    for i, r in log.iterrows():
        path = pred_path("phone", r.model, r.seed)
        latest = i == log[(log.model == r.model) & (log.seed == r.seed)].index[-1]
        if path.exists() and latest:
            y, z, _ = read("phone", r.model, r.seed)
            log.loc[i, ["phone_macro_f1", "phone_acc"]] = scores(y, z.argmax(1))
    log.to_csv(LOG, index=False)


def read(split, tag, seed):
    d = pd.read_csv(pred_path(split, tag, seed))
    y = d.true_label.map(C.CLASSES.index).to_numpy()
    z = d[[f"logit_{c}" for c in C.CLASSES]].to_numpy(np.float32)
    return y, z, d.filename.tolist()


def f1_fast(y, pred, k):
    """Macro-F1 over k classes; same value as sklearn, much faster inside a bootstrap."""
    cm = np.bincount(y * k + pred, minlength=k * k).reshape(k, k)
    den = cm.sum(0) + cm.sum(1)
    return float(np.mean(2 * np.diag(cm) / np.maximum(den, 1)))


def stack(split, tag):
    ys, preds = None, []
    for seed in C.SEEDS:
        y, z, _ = read(split, tag, seed)
        ys = y
        preds.append(z.argmax(1))
    return ys, preds


def mean_f1(y, preds, idx):
    return np.mean([f1_fast(y[idx], p[idx], len(C.CLASSES)) for p in preds])


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def seeds_table():
    rows = []
    for tag in MODELS:
        for split in ["val", "phone"]:
            v = [scores(y, z.argmax(1))[0] for y, z, _ in (read(split, tag, s) for s in C.SEEDS)]
            rows.append({"model": tag, "split": split, "mean_macro_f1": np.mean(v),
                         "std": np.std(v, ddof=1) if len(v) > 1 else 0.0,
                         "per_seed": " ".join(f"{x:.4f}" for x in v)})
    return pd.DataFrame(rows)


def paired_bootstrap():
    """finetune - scratch on the same resampled phone photos, averaged over seeds."""
    y, a = stack("phone", "finetune")
    _, b = stack("phone", "scratch")
    rng, n = np.random.default_rng(0), len(y)
    diff = []
    for _ in range(C.BOOT):
        i = rng.integers(0, n, n)
        diff.append(mean_f1(y, a, i) - mean_f1(y, b, i))
    everything = np.arange(n)
    lo, hi = ci(diff)
    return {"diff": mean_f1(y, a, everything) - mean_f1(y, b, everything), "lo": lo, "hi": hi}


def domain_drop(tag):
    """val - phone macro-F1; val and phone are resampled independently."""
    yv, pv = stack("val", tag)
    yp, pp = stack("phone", tag)
    rng = np.random.default_rng(0)
    drop = [mean_f1(yv, pv, rng.integers(0, len(yv), len(yv)))
            - mean_f1(yp, pp, rng.integers(0, len(yp), len(yp))) for _ in range(C.BOOT)]
    lo, hi = ci(drop)
    point = mean_f1(yv, pv, np.arange(len(yv))) - mean_f1(yp, pp, np.arange(len(yp)))
    return {"model": tag, "drop": point, "lo": lo, "hi": hi}


def best_seed(tag="finetune"):
    """Chosen by val only."""
    def f1(s):
        y, z, _ = read("val", tag, s)
        return scores(y, z.argmax(1))[0]
    return max(C.SEEDS, key=f1)


def temperature(seed):
    """T minimising NLL on val."""
    y, z, _ = read("val", "finetune", seed)
    z, y = torch.tensor(z), torch.tensor(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(z / log_t.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.exp().detach())


def bins(y, p):
    conf, ok = p.max(1), p.argmax(1) == y
    ids = np.clip(np.ceil(conf * C.ECE_BINS).astype(int) - 1, 0, C.ECE_BINS - 1)
    out = [(i, (ids == i).mean(), ok[ids == i].mean(), conf[ids == i].mean())
           for i in range(C.ECE_BINS) if (ids == i).any()]
    return out, sum(w * abs(a - c) for _, w, a, c in out)


def calibration():
    rows = []
    for seed in C.SEEDS:
        y, z, _ = read("phone", "finetune", seed)
        t = temperature(seed)
        rows.append({"seed": seed, "T": t, "ece_before": bins(y, softmax(z))[1],
                     "ece_after": bins(y, softmax(z, t))[1]})
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / "calibration.csv", index=False)
    seed = best_seed()
    y, z, _ = read("phone", "finetune", seed)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, t, title in zip(axes, [1.0, temperature(seed)], ["before", "after"]):
        out, ece = bins(y, softmax(z, t))
        ax.bar([(i + 0.5) / C.ECE_BINS for i, *_ in out], [a for _, _, a, _ in out],
               width=1 / C.ECE_BINS, edgecolor="black", label="accuracy")
        ax.plot([0, 1], [0, 1], "k--", label="perfect")
        ax.set(title=f"{title} temperature scaling, ECE={ece:.3f}", xlabel="confidence",
               ylabel="accuracy", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    fig.tight_layout()
    fig.savefig(C.RESULTS / "reliability.png", dpi=150)
    return table


def at_threshold(y, p, thr):
    keep = p.max(1) >= thr
    acc = float((p.argmax(1)[keep] == y[keep]).mean()) if keep.any() else float("nan")
    return {"threshold": thr, "coverage": float(keep.mean()), "accuracy": acc,
            "answered": int(keep.sum())}


def pick_threshold(seed):
    y, z, _ = read("val", "finetune", seed)
    p = softmax(z, temperature(seed))
    for thr in C.THRESHOLDS:
        if at_threshold(y, p, thr)["accuracy"] >= C.TARGET_ACC:
            return thr
    return C.THRESHOLDS[-1]


def selective():
    seed = best_seed()
    t = temperature(seed)
    rows = []
    for split in ["val", "phone"]:
        y, z, _ = read(split, "finetune", seed)
        rows += [{"split": split, **at_threshold(y, softmax(z, t), thr)} for thr in C.THRESHOLDS]
    table = pd.DataFrame(rows)
    table.to_csv(C.RESULTS / "selective.csv", index=False)
    y, z, _ = read("phone", "finetune", seed)
    p = softmax(z, t)
    curve = [at_threshold(y, p, thr) for thr in np.sort(p.max(1))]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([c["coverage"] for c in curve], [c["accuracy"] for c in curve])
    for r in table[table.split == "phone"].itertuples():
        ax.plot(r.coverage, r.accuracy, "o", color="black")
        ax.annotate(f"{r.threshold}", (r.coverage, r.accuracy))
    ax.set(xlabel="coverage", ylabel="accuracy on answered", title="phone_test")
    fig.tight_layout()
    fig.savefig(C.RESULTS / "coverage_accuracy.png", dpi=150)
    return table


def confusion():
    seed = best_seed()
    y, z, _ = read("phone", "finetune", seed)
    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(y, z.argmax(1), labels=range(len(C.CLASSES)),
                                            display_labels=C.CLASSES, xticks_rotation=45,
                                            ax=ax, colorbar=False)
    ax.set_title(f"phone_test, finetune seed {seed}")
    fig.tight_layout()
    fig.savefig(C.RESULTS / "confusion_phone.png", dpi=150)


def failures(n=16):
    """Errors of the best seed first; other seeds fill up the grid if there are fewer than n."""
    first = best_seed()
    rows, seen = [], set()
    for seed in [first] + [s for s in C.SEEDS if s != first]:
        y, z, names = read("phone", "finetune", seed)
        raw, cal = softmax(z), softmax(z, temperature(seed))
        wrong = [i for i in np.argsort(-raw.max(1)) if raw[i].argmax() != y[i]]
        for i in wrong:
            if names[i] not in seen and (seed == first or len(rows) < n):
                seen.add(names[i])
                rows.append({"file": names[i], "seed": seed, "true": C.CLASSES[y[i]],
                             "pred": C.CLASSES[raw[i].argmax()], "conf_raw": raw[i].max(),
                             "conf_cal": cal[i].max(), "cause": ""})
    d = pd.DataFrame(rows, columns=["file", "seed", "true", "pred", "conf_raw", "conf_cal", "cause"])
    path = C.RESULTS / "errors.csv"
    if path.exists():  # keep the causes already written by hand
        old = pd.read_csv(path).dropna(subset=["cause"])
        d["cause"] = d.file.map(dict(zip(old.file, old.cause))).fillna("")
    d.to_csv(path, index=False)
    if len(d):
        shown = d.head(n)
        k = int(np.ceil(len(shown) / 4))
        fig, axes = plt.subplots(k, 4, figsize=(16, 4.3 * k), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, r in zip(axes.ravel(), shown.itertuples()):
            ax.imshow(load(C.PHONE / r.file))
            ax.set_title(f"{r.file}\n{r.true} -> {r.pred} | {r.conf_raw:.2f} / {r.conf_cal:.2f}",
                         fontsize=9)
        fig.tight_layout()
        fig.savefig(C.RESULTS / "failures.png", dpi=120)
    return d


def negatives():
    log = pd.read_csv(LOG)
    seed = C.SEEDS[0]
    d = log[(log.seed == seed) & log.model.isin(["finetune", *C.NEGATIVE])]
    d = d.drop_duplicates("model", keep="last")
    return d[["model", "hyperparams", "val_macro_f1", "phone_macro_f1"]]


def evaluate():
    C.RESULTS.mkdir(exist_ok=True)
    save_predictions()
    seeds = seeds_table()
    boot = paired_bootstrap()
    drops = pd.DataFrame([domain_drop(t) for t in MODELS])
    calib = calibration()
    select = selective()
    confusion()
    errors = failures()
    neg = negatives()
    seed = best_seed()
    thr = pick_threshold(seed)
    (C.RESULTS / "inference.json").write_text(json.dumps(
        {"checkpoint": f"finetune_seed{seed}.pt", "T": temperature(seed), "threshold": thr}, indent=2))
    mean, std = calib.mean(), calib.std()
    text = "\n\n".join([
        "macro-F1 by seed\n" + seeds.to_string(index=False),
        f"paired bootstrap, finetune - scratch on phone_test: {boot['diff']:+.4f} "
        f"[95% CI {boot['lo']:+.4f}, {boot['hi']:+.4f}]",
        "domain drop, val - phone_test (95% CI)\n" + drops.to_string(index=False),
        f"ECE on phone_test: before {mean.ece_before:.4f} ± {std.ece_before:.4f}, "
        f"after {mean.ece_after:.4f} ± {std.ece_after:.4f}",
        f"threshold picked on val: {thr} (seed {seed})\n" + select.to_string(index=False),
        "negative experiments (same seed)\n" + neg.to_string(index=False),
    ])
    (C.RESULTS / "summary.txt").write_text(text, encoding="utf-8")
    print(text)
    return errors
