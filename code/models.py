"""
models.py
Dual-decoder convolutional VAE for LIBS spectra.

Encoder q(z|y): 1-D convolutional network with residual blocks, four stride-2
down-sampling stages (2048 -> 128 positions) and a spatial Gaussian latent
z in R^{C_z x 128}.
Decoder: two heads that share z.
  * line head      : transposed-convolution up-sampling back to 2048 pixels,
                     softplus output (non-negative emission lines)
  * background head: K low-resolution knots (softplus), linearly interpolated to
                     2048 pixels, which makes the background smooth by construction.
Setting beta = 0 and using z = mu gives the deterministic denoising autoencoder
(DAE) used as an ablation.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Pre-activation residual block: x + Conv(GELU(Conv(GELU(x)))), kernel 5."""
    def __init__(self, ch: int, k: int = 5):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, k, padding=k // 2)
        self.c2 = nn.Conv1d(ch, ch, k, padding=k // 2)
        # Zero-initialise the second convolution so every block starts as the
        # identity map; this keeps activations bounded without normalisation.
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x):
        return x + self.c2(F.gelu(self.c1(F.gelu(x))))


class Encoder(nn.Module):
    def __init__(self, chs=(16, 32, 48, 64, 96), z_ch: int = 16):
        super().__init__()
        self.stem = nn.Conv1d(1, chs[0], 7, padding=3)
        layers = []
        for cin, cout in zip(chs[:-1], chs[1:]):
            layers += [ResBlock(cin), nn.Conv1d(cin, cout, 4, stride=2, padding=1)]
        layers += [ResBlock(chs[-1])]
        self.body = nn.Sequential(*layers)
        self.mu = nn.Conv1d(chs[-1], z_ch, 1)
        self.logvar = nn.Conv1d(chs[-1], z_ch, 1)
        # Start with a narrow posterior (sigma ~ 0.05) so that early training is
        # not dominated by sampling noise; the KL term widens it where possible.
        nn.init.constant_(self.logvar.bias, -6.0)

    def forward(self, y):
        h = self.body(self.stem(y))
        return self.mu(h), self.logvar(h).clamp(-12.0, 6.0)


class LineDecoder(nn.Module):
    def __init__(self, chs=(96, 64, 48, 32, 16), z_ch: int = 16):
        super().__init__()
        self.inp = nn.Conv1d(z_ch, chs[0], 3, padding=1)
        layers = []
        for cin, cout in zip(chs[:-1], chs[1:]):
            layers += [ResBlock(cin), nn.ConvTranspose1d(cin, cout, 4, stride=2, padding=1)]
        layers += [ResBlock(chs[-1])]
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv1d(chs[-1], 1, 7, padding=3)
        nn.init.constant_(self.out.bias, -4.0)       # softplus(-4) ~ 0.018: start near zero

    def forward(self, z):
        return F.softplus(self.out(self.body(self.inp(z))))


class BackgroundDecoder(nn.Module):
    def __init__(self, z_ch: int = 16, n_knots: int = 64, n_out: int = 2048, ch: int = 64):
        super().__init__()
        self.n_knots, self.n_out = n_knots, n_out
        self.net = nn.Sequential(
            nn.Conv1d(z_ch, ch, 5, padding=2), nn.GELU(),
            nn.Conv1d(ch, ch, 5, padding=2), nn.GELU(),
        )
        self.out = nn.Conv1d(ch, 1, 5, padding=2)
        nn.init.constant_(self.out.bias, -1.0)

    def forward(self, z):
        h = self.net(z)
        h = F.adaptive_avg_pool1d(h, self.n_knots)
        knots = F.softplus(self.out(h))
        return F.interpolate(knots, size=self.n_out, mode="linear", align_corners=True)


class DualDecoderVAE(nn.Module):
    def __init__(self, z_ch: int = 16, n_knots: int = 64, n_pix: int = 2048):
        super().__init__()
        self.enc = Encoder(z_ch=z_ch)
        self.dec_L = LineDecoder(z_ch=z_ch)
        self.dec_B = BackgroundDecoder(z_ch=z_ch, n_knots=n_knots, n_out=n_pix)

    def forward(self, y, sample: bool = True):
        mu, logvar = self.enc(y)
        if sample:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        else:
            z = mu
        return self.dec_L(z), self.dec_B(z), mu, logvar


def kl_gaussian(mu, logvar):
    """KL( N(mu, diag exp(logvar)) || N(0, I) ), per element."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    import time
    m = DualDecoderVAE()
    print("parameters:", n_params(m))
    x = torch.randn(64, 1, 2048)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    t = time.time()
    for _ in range(3):
        L, B, mu, lv = m(x)
        loss = L.mean() + B.mean() + kl_gaussian(mu, lv).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print("sec/iter (batch 64):", (time.time() - t) / 3, "latent", tuple(mu.shape))
