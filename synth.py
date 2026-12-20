"""Build data/web_ready for run "v2": cut coins out and paste them on generated backgrounds.

Coins come from the kept web photos and from the boxed coins of the public TRAIN
split (never val or phone_test). Run once: python synth.py
"""
import random
import zlib
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from kzt import config as C

OUT = C.DATA / "web_ready"
WEB = C.DATA / "web"
COINS = [1, 5, 10, 20, 50, 100, 200]
N = 150          # synthetic images per coin class
SHORT = 768      # short side of a synthetic image
SKIP = {"100_tenge/0041.jpg", "100_tenge/0043.jpg", "200_tenge/0016.jpg"}  # partial cut-outs


def circles(rgb):
    """Coins in a web photo as (x, y, r): one, or two for a front + back pair."""
    h, w = rgb.shape[:2]
    k = 600 / max(h, w)
    g = cv2.cvtColor(cv2.resize(rgb, None, fx=k, fy=k), cv2.COLOR_RGB2GRAY)
    g = cv2.copyMakeBorder(g, 40, 40, 40, 40, cv2.BORDER_REPLICATE)  # coins touch the edges
    g = cv2.medianBlur(g, 5)
    short = min(h, w) * k
    pair = max(h, w) > 1.4 * min(h, w)
    for p2 in (60, 45, 30, 20, 12):
        found = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.5, minDist=short * 0.7,
                                 param1=100, param2=p2, minRadius=int(short * (0.25 if pair else 0.2)),
                                 maxRadius=int(short * 0.53))
        if found is not None and len(found[0]) >= (2 if pair else 1):
            return [((x - 40) / k, (y - 40) / k, r / k) for x, y, r in found[0][:2 if pair else 1]]
    return []


def cut(rgb, box):
    """RGBA crop with an elliptic alpha mask. box = (x0, y0, x1, y1) in pixels."""
    x0, y0, x1, y1 = box
    crop = Image.fromarray(rgb).crop((round(x0), round(y0), round(x1), round(y1)))
    w, h = crop.size
    mask = np.zeros((h * 4, w * 4), np.uint8)
    cv2.ellipse(mask, (w * 2, h * 2), (int(w * 1.97), int(h * 1.97)), 0, 0, 360, 255, -1)
    crop.putalpha(Image.fromarray(mask).resize((w, h), Image.LANCZOS))
    return crop


def web_coins(value):
    out = []
    for p in sorted((WEB / f"{value}_tenge").glob("*.jpg")):
        name = f"{value}_tenge/{p.name}"
        if name in SKIP:
            continue
        rgb = np.array(Image.open(p).convert("RGB"))
        out += [(name, cut(rgb, (x - r, y - r, x + r, y + r))) for x, y, r in circles(rgb)]
    return out


def public_coins(value, rng):
    m = pd.read_csv(C.DATA / "public" / "manifest.csv")
    m = m[(m.split == "train") & (m.value == value) & m.box_w.notna()]
    out = []
    for r in m.sample(min(N // 2, len(m)), random_state=rng.randrange(10**6)).itertuples():
        rgb = np.array(Image.open(C.DATA / "public" / r.path).convert("RGB"))
        h, w = rgb.shape[:2]
        out.append((r.path, cut(rgb, ((r.box_x - r.box_w / 2) * w, (r.box_y - r.box_h / 2) * h,
                                      (r.box_x + r.box_w / 2) * w, (r.box_y + r.box_h / 2) * h))))
    return out


# ---------- backgrounds ----------
def noise(g, h, w, cells_y, cells_x):
    small = g.random((max(2, cells_y), max(2, cells_x))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) - 0.5


def colour(g):
    """A random surface colour: often dull, sometimes vivid."""
    hsv = np.uint8([[[g.integers(180), g.integers(0, 90 if g.random() < 0.7 else 230),
                      g.integers(20, 240)]]])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0].astype(np.float32)


def background(g, h, w):
    kind = g.choice(["paper", "fabric", "wood", "stone", "checks", "tiles", "blobs", "skin"])
    base, other = colour(g), colour(g)
    if kind == "paper":
        t = noise(g, h, w, h // 3, w // 3) * 0.15
    elif kind == "fabric":
        cell = int(g.integers(2, 9))
        t = noise(g, h, w, h // cell, w // cell) * g.uniform(0.4, 1.2)
        t += noise(g, h, w, h // 60, w // 60) * 0.4
    elif kind == "wood":
        base = np.float32([g.integers(90, 215), 0, 0])
        base[1], base[2] = base[0] * g.uniform(0.62, 0.82), base[0] * g.uniform(0.35, 0.65)
        other = base * g.uniform(0.45, 0.75)
        t = noise(g, h, w, int(g.integers(40, 160)), 4) + noise(g, h, w, 300, 12) * 0.4
    elif kind == "stone":
        t = sum(noise(g, h, w, c, c) * a for c, a in ((6, 0.5), (40, 0.4), (250, 0.7)))
    elif kind in ("checks", "tiles"):
        step = int(g.integers(30, 220))
        yy, xx = np.mgrid[0:h, 0:w]
        if kind == "checks":
            t = (((xx // step) % 2) + ((yy // step) % 2)).astype(np.float32) / 2 - 0.5
            t *= g.uniform(0.3, 1.0)
        else:
            line = int(g.integers(2, 7))
            t = (((xx % step) < line) | ((yy % step) < line)).astype(np.float32) * 0.8
        t += noise(g, h, w, h // 4, w // 4) * 0.2
    elif kind == "blobs":
        t = noise(g, h, w, 5, 4) + noise(g, h, w, 14, 11) * 0.6
    else:  # palm-like: warm, smooth, a few creases
        v = g.uniform(0.45, 1.05)
        base = np.float32([225, 170, 140]) * v
        other = base * 0.75
        t = noise(g, h, w, 9, 7) * 0.7 + noise(g, h, w, 200, 150) * 0.15
        crease = np.zeros((h, w), np.float32)
        for _ in range(int(g.integers(3, 12))):
            pts = g.integers(0, [w, h], size=(3, 2)).astype(np.int32)
            cv2.polylines(crease, [pts], False, 0.5, int(g.integers(2, 6)))
        t += cv2.GaussianBlur(crease, (0, 0), 4)
    mix = np.clip(t + 0.3, 0, 1)[..., None]
    img = base + (other - base) * mix + (t * 30)[..., None]
    if g.random() < 0.5:  # turn the pattern by a random angle
        m = cv2.getRotationMatrix2D((w / 2, h / 2), float(g.uniform(0, 180)), 1.45)
        img = cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REFLECT)
    return img.astype(np.float32)


# ---------- composition ----------
def compose(coin, seed):
    g = np.random.default_rng(seed)
    h, w = (SHORT, SHORT * 4 // 3) if g.random() < 0.5 else (SHORT * 4 // 3, SHORT)
    img = background(g, h, w)

    d = int(SHORT * np.exp(g.uniform(np.log(0.12), np.log(0.55))))
    c = coin.resize((d, d), Image.LANCZOS).rotate(g.uniform(0, 360), Image.BICUBIC, expand=False)
    c = c.resize((d, int(d * g.uniform(0.8, 1.0))), Image.LANCZOS)      # camera tilt
    c = c.rotate(g.uniform(-40, 40), Image.BICUBIC, expand=True)
    a = np.array(c, np.float32)
    rgb, alpha = a[..., :3], a[..., 3] / 255
    rgb = rgb * g.uniform(0.75, 1.15) * g.uniform(0.92, 1.08, 3)        # exposure, colour cast

    ch, cw = alpha.shape
    # keep the coin near the middle so that the centre crop never loses it
    x = int((w - cw) / 2 + g.uniform(-0.3, 0.3) * (min(h, w) - cw))
    y = int((h - ch) / 2 + g.uniform(-0.3, 0.3) * (min(h, w) - ch))

    shadow = np.zeros((h, w), np.float32)
    dx, dy = (g.uniform(-0.08, 0.08, 2) * d).astype(int)
    sx, sy = np.clip(x + dx, 0, w - cw), np.clip(y + dy, 0, h - ch)
    shadow[sy:sy + ch, sx:sx + cw] = alpha
    shadow = cv2.GaussianBlur(shadow, (0, 0), d * 0.05 + 1)
    img *= 1 - shadow[..., None] * g.uniform(0.15, 0.6)

    part = img[y:y + ch, x:x + cw]
    part += (rgb - part) * alpha[..., None]

    # uneven light over the whole scene
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    ang = g.uniform(0, 2 * np.pi)
    ramp = (xx / w - 0.5) * np.cos(ang) + (yy / h - 0.5) * np.sin(ang)
    img *= (g.uniform(0.7, 1.15) * (1 + ramp * g.uniform(0, 0.7)))[..., None]
    if g.random() < 0.3:
        img *= (1 + np.clip(noise(g, h, w, 3, 3), -0.5, 0))[..., None]

    if g.random() < 0.6:
        img = cv2.GaussianBlur(img, (0, 0), float(g.uniform(0.3, 1.4)))
    img += g.normal(0, g.uniform(1, 7), img.shape)
    out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    buf = BytesIO()
    out.save(buf, "JPEG", quality=int(g.integers(60, 95)))
    return buf.getvalue()


def build(value):
    rng = random.Random(value)
    web, public = web_coins(value), public_coins(value, rng)
    folder = OUT / f"{value}_tenge"
    folder.mkdir(parents=True)
    rows = []
    for source, pool, n in (("web", web, N - N // 2), ("public", public, N // 2)):
        rng.shuffle(pool)
        for i in range(n):
            origin, coin = pool[i % len(pool)]
            name = f"{source}_{i:03d}.jpg"
            (folder / name).write_bytes(compose(coin, zlib.crc32(f"{value}/{name}".encode())))
            rows.append((f"{value}_tenge/{name}", source, origin))
    print(f"{value} tg: {len(web)} web cut-outs, {len(public)} public cut-outs, {len(rows)} images")
    return rows


def main():
    assert not OUT.exists(), f"{OUT} already exists"
    with ProcessPoolExecutor(4) as ex:
        rows = [r for part in ex.map(build, COINS) for r in part]
    pd.DataFrame(rows, columns=["file", "source", "origin"]).to_csv(OUT / "manifest.csv", index=False)


if __name__ == "__main__":
    main()
