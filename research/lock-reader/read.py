"""read.py MODEL.pt OUT.npz PICTURE.. : what the reader sees in pictures (npy, height x width x 3, 0..1).
Averaged over the picture, its mirror image and two sizes, each pixel in windows that overlap."""

import sys

import numpy as np
import torch
import torch.nn.functional as F
from reader import Reader


def load(path):
    net = Reader().cuda().eval()
    net.load_state_dict(torch.load(path, weights_only=True))
    return net


@torch.no_grad()
def look(net, rgb):
    """{"hair", "border", "over", "flow", "near", "own"} for one picture; `own` is of one run only."""
    x = torch.as_tensor(np.asarray(rgb), device="cuda").float().permute(2, 0, 1)[None]
    h, w = x.shape[-2:]
    pad = lambda q: F.pad(q, (0, -q.shape[-1] % 16, 0, -q.shape[-2] % 16), "replicate")  # noqa: E731
    out = None
    for flip in (False, True):
        y = x.flip(-1) if flip else x
        with torch.autocast("cuda", torch.bfloat16):
            said = net(pad(y))
        said = {k: v.float()[..., :h, :w] for k, v in said.items()}
        said = {k: torch.sigmoid(v) if k in ("hair", "border", "over") else v for k, v in said.items()}
        said["flow"] = F.normalize(said["flow"], dim=1)
        if flip:
            said = {k: v.flip(-1) for k, v in said.items()}
            said["flow"][:, 0] *= -1
        out = said if out is None else {k: v if k == "own" else (v + said[k]) / 2 for k, v in out.items()}
    return {k: v[0].permute(1, 2, 0).cpu().numpy() for k, v in out.items()}


if __name__ == "__main__":
    net = load(sys.argv[1])
    kept = {}
    for i, path in enumerate(sys.argv[3:]):
        for k, v in look(net, np.load(path)).items():
            kept[f"{i}.{k}"] = v.astype(np.float32)
    np.savez(sys.argv[2], **kept)
