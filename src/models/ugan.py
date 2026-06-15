"""
UGAN — Underwater GAN (pix2pix tabanlı)
Paper : arxiv.org/pdf/1801.04011.pdf
Author: xahidbuffon / cameronfabbri (original), adapted for this project.

Not: UGAN'ın generator'ı pix2pix UNet mimarisini kullanır.
     Ağırlıklar yüklenirse inference çalışır; yoksa stub döner.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── pix2pix UNet Generator (UGAN base) ───────────────────────────────────────

class _UNetDown(nn.Module):
    def __init__(self, in_size, out_size, normalize=True, dropout=0.0):
        super().__init__()
        layers = [nn.Conv2d(in_size, out_size, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.InstanceNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class _UNetUp(nn.Module):
    def __init__(self, in_size, out_size, dropout=0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_size, out_size, 4, 2, 1, bias=False),
            nn.InstanceNorm2d(out_size),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip):
        return torch.cat((self.model(x), skip), 1)


class GeneratorUGAN(nn.Module):
    """pix2pix UNet generator — 8 katlı encoder/decoder, skip connections."""

    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.d1 = _UNetDown(in_channels, 64, normalize=False)
        self.d2 = _UNetDown(64, 128)
        self.d3 = _UNetDown(128, 256)
        self.d4 = _UNetDown(256, 512, dropout=0.5)
        self.d5 = _UNetDown(512, 512, dropout=0.5)
        self.d6 = _UNetDown(512, 512, dropout=0.5)
        self.d7 = _UNetDown(512, 512, normalize=False, dropout=0.5)

        self.u1 = _UNetUp(512,  512, dropout=0.5)
        self.u2 = _UNetUp(1024, 512, dropout=0.5)
        self.u3 = _UNetUp(1024, 512, dropout=0.5)
        self.u4 = _UNetUp(1024, 256)
        self.u5 = _UNetUp(512,  128)
        self.u6 = _UNetUp(256,  64)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(128, out_channels, 4, padding=1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.d1(x)
        d2 = self.d2(d1)
        d3 = self.d3(d2)
        d4 = self.d4(d3)
        d5 = self.d5(d4)
        d6 = self.d6(d5)
        d7 = self.d7(d6)
        u1 = self.u1(d7, d6)
        u2 = self.u2(u1, d5)
        u3 = self.u3(u2, d4)
        u4 = self.u4(u3, d3)
        u5 = self.u5(u4, d2)
        u6 = self.u6(u5, d1)
        return self.final(u6)


# ── Discriminator ─────────────────────────────────────────────────────────────

class DiscriminatorUGAN(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()

        def block(in_f, out_f, norm=True):
            layers = [nn.Conv2d(in_f, out_f, 4, stride=2, padding=1)]
            if norm:
                layers.append(nn.InstanceNorm2d(out_f))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *block(in_channels, 64, norm=False),
            *block(64, 128),
            *block(128, 256),
            *block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, 4, padding=1, bias=False),
        )

    def forward(self, img):
        return self.model(img)


# ── Gradient Difference Loss ──────────────────────────────────────────────────

class GradientDifferenceLoss(nn.Module):
    """GDL = 0.5 * mean(|∇true| - |∇pred|^α)"""

    def __init__(self, alpha=1, chans=3, cuda=True):
        super().__init__()
        self.alpha = alpha
        self.chans = chans
        Tensor = torch.cuda.FloatTensor if (cuda and torch.cuda.is_available()) else torch.FloatTensor
        self.Kx = Tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).expand(chans, 1, 3, 3)
        self.Ky = Tensor([[1, 2, -1], [0, 0, 0], [1, 2, -1]]).expand(chans, 1, 3, 3)

    def _grad(self, im):
        gx = F.conv2d(im, self.Kx, stride=1, padding=1, groups=self.chans)
        gy = F.conv2d(im, self.Ky, stride=1, padding=1, groups=self.chans)
        return gx, gy

    def forward(self, pred, true):
        gx_t, gy_t = self._grad(true)
        grad_t = torch.abs(gx_t) + torch.abs(gy_t)
        gx_p, gy_p = self._grad(pred)
        grad_p = torch.abs(gx_p) ** self.alpha + torch.abs(gy_p) ** self.alpha
        return 0.5 * torch.mean(grad_t - grad_p)
