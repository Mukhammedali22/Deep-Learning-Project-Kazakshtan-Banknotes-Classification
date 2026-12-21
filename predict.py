"""One-command inference: python predict.py [--v1] photo.jpg [more photos]

Default model: v2 (trained with generated backgrounds, phone macro-F1 0.732).
--v1 uses the main run (phone macro-F1 0.576)."""
import json
import os
import sys

args = [a for a in sys.argv[1:] if a != "--v1"]
os.environ["KZT_RUN"] = "" if "--v1" in sys.argv else "v2"

import torch  # noqa: E402

from kzt import config as C  # noqa: E402
from kzt.data import load, transform  # noqa: E402
from kzt.train import load_net  # noqa: E402

if not args:
    sys.exit(__doc__)
cfg = json.loads((C.RESULTS / "inference.json").read_text())
tag, seed = cfg["checkpoint"].removesuffix(".pt").split("_seed")
net = load_net(tag, int(seed)).cpu()
tf = transform("eval")
for path in args:
    with torch.no_grad():
        p = torch.softmax(net(tf(load(path)).unsqueeze(0))[0] / cfg["T"], 0)
    conf, i = p.max(0)
    answer = C.CLASSES[i] if conf >= cfg["threshold"] else "abstain (not sure)"
    print(f"{path}: {answer} | confidence {conf:.3f} | top class {C.CLASSES[i]}")
