"""sheet.py MODEL.pt OUT.npz MANY: pages the reader never learnt from, with their answers and its readings."""

import sys

import numpy as np
import torch
from hairbook import page
from read import load, look

net, kept = load(sys.argv[1]), {}
for s in range(int(sys.argv[3])):
    one = page(s)
    said = look(net, one["rgb"].cpu().numpy())
    kept |= {f"{s}.{k}": v.astype(np.float16) for k, v in said.items()}
    kept |= {f"{s}.true.{k}": v.cpu().numpy().astype(np.float32) for k, v in one.items()}
np.savez(sys.argv[2], **kept)
torch.cuda.empty_cache()
