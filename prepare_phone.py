"""test/<class>/* (HEIC, JPG, PNG) -> data/phone_test/<class>/<class>_NNN.jpg

Rotates by EXIF, shrinks to 1024 px and drops all metadata, including GPS.
"""
import sys

from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

from kzt import config as C

register_heif_opener()
EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

if C.PHONE.exists() and any(C.PHONE.rglob("*.jpg")):
    sys.exit(f"{C.PHONE} already has photos. Delete it to rebuild (only before training).")
total = 0
for c in C.CLASSES:
    src = sorted(p for p in (C.ROOT / "test" / c).glob("*") if p.suffix.lower() in EXT)
    out = C.PHONE / c
    out.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(src, 1):
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((1024, 1024), Image.LANCZOS)
        clean = Image.new("RGB", im.size)
        clean.paste(im)
        clean.save(out / f"{c}_{i:03d}.jpg", quality=92)
    total += len(src)
    print(f"{c}: {len(src)}")
print("total:", total)
