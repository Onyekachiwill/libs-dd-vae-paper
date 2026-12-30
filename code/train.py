"""
train.py
Train the dual-decoder VAE (beta > 0) or the deterministic DAE ablation (--beta 0).

Training data: clean line spectra L and backgrounds B are generated once
(make_data.py); a fresh realisation of detector noise is drawn every epoch.
Each input spectrum is divided by its own maximum s = max(y); the targets L/s
and B/s use the same factor, so outputs can be mapped back to counts.

Objective (per spectrum, N pixels):
    loss = [ ||L_hat - L/s||^2 + ||B_hat - B/s||^2 ] / (2 sigma_d^2)  +  beta * KL(q(z|y) || N(0,I))
divided by N for numerical scale. beta is linearly warmed up over the first
`warmup` epochs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
import torch

from libs_sim import add_noise_batch
from models import DualDecoderVAE, kl_gaussian, n_params

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def normalise(y: np.ndarray) -> np.ndarray:
    return np.maximum(y.max(axis=1, keepdims=True), 1.0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--sigma_d", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n_train", type=int, default=16000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--name", type=str, required=True)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    torch.set_flush_denormal(True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(1000 + a.seed)

    tr = np.load(os.path.join(ROOT, "data", "train.npz"))
    va = np.load(os.path.join(ROOT, "data", "val.npz"))
    Ltr, Btr, Ptr = tr["L"][: a.n_train], tr["B"][: a.n_train], tr["peak"][: a.n_train]
    yva = va["y"]; sva = normalise(yva)
    yva_t = torch.from_numpy(yva / sva)[:, None]
    Lva_t = torch.from_numpy(va["L"] / sva)

    model = DualDecoderVAE()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = a.n_train // a.batch
    total = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.005 + 0.995 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    N = Ltr.shape[1]
    inv2s2 = 1.0 / (2 * a.sigma_d ** 2)
    hist = []
    best = float("inf")
    os.makedirs(os.path.join(ROOT, "results", "models"), exist_ok=True)
    ckpt = os.path.join(ROOT, "results", "models", f"{a.name}.pt")
    print(f"{a.name}: params={n_params(model)} beta={a.beta} epochs={a.epochs}", flush=True)

    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        y = add_noise_batch(rng, Ltr + Btr, Ptr)
        s = normalise(y)
        X = torch.from_numpy(y / s)[:, None]
        TL = torch.from_numpy(Ltr / s)
        TB = torch.from_numpy(Btr / s)
        perm = torch.randperm(a.n_train)
        sums = np.zeros(3)
        for it in range(steps_per_epoch):
            idx = perm[it * a.batch:(it + 1) * a.batch]
            frac = (ep + it / steps_per_epoch) / max(a.warmup, 1e-9)
            beta_t = a.beta * min(1.0, frac) if a.warmup > 0 else a.beta
            Lh, Bh, mu, lv = model(X[idx], sample=a.beta > 0)
            rec = (((Lh[:, 0] - TL[idx]) ** 2).sum(-1) + ((Bh[:, 0] - TB[idx]) ** 2).sum(-1)) * inv2s2
            kl = kl_gaussian(mu, lv).sum((1, 2))
            loss = (rec + beta_t * kl).mean() / N
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            sums += [loss.item(), rec.mean().item() / N, kl.mean().item()]
        sums /= steps_per_epoch

        model.eval()
        with torch.no_grad():
            Lh = torch.cat([model(yva_t[i:i + 250], sample=False)[0] for i in range(0, len(yva_t), 250)])[:, 0]
            rel = ((Lh - Lva_t).norm(dim=1) / Lva_t.norm(dim=1)).median().item()
        rec_ = dict(epoch=ep + 1, loss=sums[0], rec=sums[1], kl_nats=sums[2], val_rel_err_L=rel,
                    sec=time.time() - t0)
        hist.append(rec_)
        print(json.dumps(rec_), flush=True)
        if rel < best:
            best = rel
            torch.save({"state": model.state_dict(), "args": vars(a)}, ckpt)
    with open(os.path.join(ROOT, "results", "models", f"{a.name}_history.json"), "w") as f:
        json.dump({"args": vars(a), "history": hist, "best_val_rel_err_L": best}, f, indent=1)


if __name__ == "__main__":
    main()
