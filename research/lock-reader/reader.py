"""The reader: a small U-shaped network from a drawing to what a hair modeller sees in it."""

import torch
import torch.nn.functional as F
from torch import nn

SPACE = 16  # numbers a pixel gets; pixels of one lock get the same ones
PARTS = {"hair": 1, "border": 1, "over": 2, "flow": 2, "near": 1, "own": SPACE}


class Block(nn.Module):
    def __init__(self, a, b, wide=1):
        super().__init__()
        self.one = nn.Conv2d(a, b, 3, padding=wide, dilation=wide)
        self.two = nn.Conv2d(b, b, 3, padding=wide, dilation=wide)
        self.n1, self.n2 = nn.GroupNorm(8, b), nn.GroupNorm(8, b)
        self.by = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x):
        y = F.silu(self.n1(self.one(x)))
        return F.silu(self.by(x) + self.n2(self.two(y)))


class Reader(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        size = [c, 2 * c, 4 * c, 6 * c, 8 * c]
        self.down = nn.ModuleList([Block(a, b) for a, b in zip([3, *size[:-1]], size, strict=True)])
        self.deep = nn.Sequential(
            Block(size[-1], size[-1], 2), Block(size[-1], size[-1], 4), Block(size[-1], size[-1])
        )
        self.up = nn.ModuleList([Block(a + b, b) for a, b in zip(size[:0:-1], size[-2::-1], strict=True)])
        self.out = nn.Conv2d(c, sum(PARTS.values()), 1)

    def forward(self, x):
        kept, y = [], x * 2 - 1
        for i, block in enumerate(self.down):
            y = block(F.max_pool2d(y, 2) if i else y)
            kept.append(y)
        y = self.deep(y)
        for block, k in zip(self.up, kept[-2::-1], strict=True):
            y = block(torch.cat([F.interpolate(y, scale_factor=2, mode="bilinear"), k], 1))
        return dict(zip(PARTS, self.out(y).float().split(list(PARTS.values()), 1), strict=True))


def answers(lock, near):
    """Borders and which side of them lies in front, out of the numbers of the locks and the depth."""
    k = lock.float()[:, None]
    most, least = F.max_pool2d(k, 3, 1, 1), -F.max_pool2d(-k, 3, 1, 1)
    border = (most != least) & (F.max_pool2d((k >= 0).float(), 3, 1, 1) > 0)
    hair = k >= 0
    z = torch.where(hair, near[:, None], torch.tensor(-9.0, device=near.device))
    beside = F.max_pool2d(border.float(), 7, 1, 3) > 0
    high, low = F.max_pool2d(z, 7, 1, 3), -F.max_pool2d(-z, 7, 1, 3)
    over = torch.cat([z - low > 0.03, high - z > 0.03], 1) & hair & beside
    return {"hair": hair, "border": border, "over": over, "known": hair & beside}


def loss(said, lock, near, flow):
    a = answers(lock, near)
    hair = a["hair"].float()
    out = {"hair": F.binary_cross_entropy_with_logits(said["hair"], hair)}
    b = a["border"].float()
    p = torch.sigmoid(said["border"])
    out["border"] = F.binary_cross_entropy_with_logits(
        said["border"], b, pos_weight=torch.tensor(3.0, device=b.device)
    )
    out["border"] = out["border"] + 1 - (2 * (p * b).sum() + 1) / (p.sum() + b.sum() + 1)
    w = a["known"].float()
    each = F.binary_cross_entropy_with_logits(said["over"], a["over"].float(), reduction="none")
    out["over"] = (each * w).sum() / (2 * w.sum() + 1)
    run = F.normalize(said["flow"], dim=1)
    out["flow"] = ((1 - (run * flow).sum(1, keepdim=True)) * hair).sum() / (hair.sum() + 1)
    n = hair.flatten(1).sum(1) + 1
    z, s = near[:, None], said["near"]
    mean = lambda m: ((m * hair).flatten(1).sum(1) / n)[:, None, None, None]  # noqa: E731
    out["near"] = (((s - mean(s)) - (z - mean(z))).abs() * hair).sum() / n.sum()
    out["own"] = together(said["own"], lock)
    weight = {"hair": 1, "border": 1, "over": 0.5, "flow": 0.5, "near": 1, "own": 1}
    return sum(weight[k] * v for k, v in out.items()), {k: float(v.detach()) for k, v in out.items()}


def together(own, lock, near=0.3, far=1.5):
    """Pixels of one lock close to their middle, the middles of two locks far apart."""
    total = own.new_zeros(())
    for e, k in zip(own, lock, strict=True):
        on = k >= 0
        if on.sum() < 50:
            continue
        ids, which, many = torch.unique(k[on], return_inverse=True, return_counts=True)
        q = e[:, on].T
        middle = torch.zeros(len(ids), q.shape[1], device=q.device).index_add_(0, which, q) / many[:, None]
        keep = many >= 25
        miss = (torch.linalg.norm(q - middle[which] + 1e-6, dim=1) - near).clamp(min=0) ** 2
        pull = (
            (torch.zeros(len(ids), device=q.device).index_add_(0, which, miss) / many)[keep].mean()
            if keep.any()
            else 0
        )
        m = middle[keep]
        push = 0
        if len(m) > 1:
            d = torch.linalg.norm(m[:, None] - m[None] + 1e-6, dim=2)
            push = ((2 * far - d).clamp(min=0) ** 2)[
                ~torch.eye(len(m), dtype=torch.bool, device=q.device)
            ].mean()
        total = total + pull + push + 0.001 * torch.linalg.norm(m, dim=1).mean() if len(m) else total
    return total / len(own)
