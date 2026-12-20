"""One-command inference: python predict.py photo.jpg [more photos]"""
import json
import sys

import torch

from kzt import config as C
from kzt.data import load, transform
from kzt.train import load_net

if len(sys.argv) < 2:
    sys.exit(__doc__)
cfg = json.loads((C.RESULTS / "inference.json").read_text())
tag, seed = cfg["checkpoint"].removesuffix(".pt").split("_seed")
net = load_net(tag, int(seed)).cpu()
tf = transform("eval")
for path in sys.argv[1:]:
    with torch.no_grad():
        p = torch.softmax(net(tf(load(path)).unsqueeze(0))[0] / cfg["T"], 0)
    conf, i = p.max(0)
    answer = C.CLASSES[i] if conf >= cfg["threshold"] else "abstain (not sure)"
    print(f"{path}: {answer} | confidence {conf:.3f} | top class {C.CLASSES[i]}")
