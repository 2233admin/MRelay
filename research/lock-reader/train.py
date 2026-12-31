"""train.py OUT.pt STEPS: teaches the reader with pages drawn while it learns."""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from hairbook import page
from reader import Reader, loss

out, steps = Path(sys.argv[1]), int(sys.argv[2])
torch.backends.cudnn.benchmark = True
r = np.random.default_rng(0)
net = Reader().cuda().to(memory_format=torch.channels_last)
print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M numbers", flush=True)
good = torch.optim.AdamW(net.parameters(), 6e-4, weight_decay=0.02)
rate = torch.optim.lr_scheduler.OneCycleLR(good, 6e-4, total_steps=steps, pct_start=0.05)
slow = {k: v.detach().clone() for k, v in net.state_dict().items()}


BATCH, HOLD, NEW = (
    8,
    900,
    3,
)  # pages are used some times over, for drawing one takes as long as learning from it
hold = {
    "rgb": torch.zeros((HOLD, 384, 384, 3), dtype=torch.uint8),
    "lock": torch.zeros((HOLD, 384, 384), dtype=torch.int16),
    "near": torch.zeros((HOLD, 384, 384), dtype=torch.half),
    "flow": torch.zeros((HOLD, 384, 384, 2), dtype=torch.half),
}
hold = {k: v.cuda() for k, v in hold.items()}
begin, seen, drawn = time.time(), {}, 0


def more(many):
    global drawn
    for _ in range(many):
        one = page(drawn + 1000)  # the first thousand are never learnt from
        one["rgb"] = (one["rgb"] * 255).round()
        for k, v in hold.items():
            v[drawn % HOLD] = one[k].to(v.dtype)
        drawn += 1


more(150)
for step in range(steps):
    more(NEW)
    at = torch.from_numpy(r.integers(0, min(drawn, HOLD), BATCH)).cuda()
    x, lock, near, flow = (hold[k][at] for k in ("rgb", "lock", "near", "flow"))
    x, near, flow = x.permute(0, 3, 1, 2).float() / 255, near.float(), flow.permute(0, 3, 1, 2).float()
    lock = lock.long()
    a, b = r.integers(0, 384 - 288 + 1, 2)
    x, flow, lock, near = (
        x[..., a : a + 288, b : b + 288],
        flow[..., a : a + 288, b : b + 288],
        lock[:, a : a + 288, b : b + 288],
        near[:, a : a + 288, b : b + 288],
    )
    if r.random() < 0.5:
        x, flow, lock, near = (
            x.flip(-1),
            flow.flip(-1) * torch.tensor([-1.0, 1], device="cuda")[None, :, None, None],
            lock.flip(-1),
            near.flip(-1),
        )
    x = x[:, torch.from_numpy(r.permutation(3)).cuda()]  # colour says nothing about form
    if r.random() < 0.15:
        x = x.mean(1, keepdim=True).expand(-1, 3, -1, -1)
    with torch.autocast("cuda", torch.bfloat16):
        said = net(x.contiguous(memory_format=torch.channels_last))
    all_, each = loss({k: v.float() for k, v in said.items()}, lock, near, flow)
    good.zero_grad(set_to_none=True)
    all_.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    good.step()
    rate.step()
    with torch.no_grad():
        for k, v in net.state_dict().items():
            slow[k].lerp_(v, min(0.002 + 1 / (step + 1), 1)) if v.is_floating_point() else slow[k].copy_(v)
    for k, v in each.items():
        seen[k] = 0.98 * seen.get(k, v) + 0.02 * v
    if step % 200 == 0 or step == steps - 1:
        print(
            step, f"{time.time() - begin:.0f}s", " ".join(f"{k} {v:.3f}" for k, v in seen.items()), flush=True
        )
        torch.save(slow, out)
