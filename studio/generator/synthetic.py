"""Draws the made-up people of FFHQ-UV-Interpolate from their codes: StyleGAN2's drawing half, on the processor, with plain torch.
They are mixtures between made-up faces, nobody's portrait. Usage: python synthetic.py codes_folder weights.pt out_folder id ..."""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

SIDES = ("left", "front", "right")


class Drawer:
    def __init__(self, path):
        s = torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
        self.w = {k[8:]: v.float().clone() for k, v in s.items() if k.startswith("decoder.")}
        k = torch.tensor([1., 3., 3., 1.]); k = k[None] * k[:, None]; self.k = k / k.sum()
        g = torch.Generator().manual_seed(0); self.noise = [torch.randn(1, 1, 4, 4, generator=g)] + [torch.randn(1, 1, 2 ** r, 2 ** r, generator=g) for r in range(3, 11) for _ in range(2)]

    def blur(self, x, up, pad):
        c = x.shape[1]
        if up > 1:
            y = x.new_zeros(x.shape[0], c, x.shape[2] * up, x.shape[3] * up); y[:, :, ::up, ::up] = x; x = y
        return F.conv2d(F.pad(x, (pad[0], pad[1], pad[0], pad[1])), (self.k * up * up)[None, None].repeat(c, 1, 1, 1), groups=c)

    def modulated(self, name, x, style, demodulate=True, up=False):
        W = self.w[name + ".weight"][0]; o, i, k, _ = W.shape
        m = F.linear(style, self.w[name + ".modulation.weight"] / math.sqrt(style.shape[1]), self.w[name + ".modulation.bias"])[0]
        W = W / math.sqrt(i * k * k) * m[None, :, None, None]
        if demodulate:
            W = W * torch.rsqrt(W.pow(2).sum((1, 2, 3), keepdim=True) + 1e-8)
        if up:
            y = F.conv_transpose2d(x, W.transpose(0, 1), stride=2, padding=0); return F.conv2d(F.pad(y, (1, 1, 1, 1)), (self.k * 4)[None, None].repeat(o, 1, 1, 1), groups=o)
        return F.conv2d(x, W, padding=k // 2)

    def styled(self, name, x, style, noise, up=False):
        x = self.modulated(name + ".conv", x, style, up=up); x = x + self.w[name + ".noise.weight"] * noise
        return F.leaky_relu(x + self.w[name + ".activate.bias"][None, :, None, None], .2) * math.sqrt(2)

    def rgb(self, name, x, style, skip=None):
        y = self.modulated(name + ".conv", x, style, demodulate=False) + self.w[name + ".bias"]
        return y if skip is None else y + self.blur(skip, 2, (2, 1))

    @torch.no_grad()
    def __call__(self, latent):
        l = latent.reshape(1, 18, 512); x = self.styled("conv1", self.w["input.input"], l[:, 0], self.noise[0]); skip = self.rgb("to_rgb1", x, l[:, 1]); i = 1
        for n in range(8):
            x = self.styled("convs.%d" % (2 * n), x, l[:, i], self.noise[1 + 2 * n], up=True); x = self.styled("convs.%d" % (2 * n + 1), x, l[:, i + 1], self.noise[2 + 2 * n]); skip = self.rgb("to_rgbs.%d" % n, x, l[:, i + 2], skip); i += 2
        return ((skip[0].permute(1, 2, 0) * .5 + .5).clamp(0, 1) * 255).round().byte().numpy()


if __name__ == "__main__":
    from PIL import Image
    codes, weights, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True); draw = Drawer(weights)
    for i in sys.argv[4:]:
        for side in SIDES if "-front" not in os.environ.get("ONLY", "") else ("front",):
            f = os.path.join(out, "%s_%s.png" % (i, side))
            if not os.path.exists(f):
                a = torch.load(os.path.join(codes, i, "%s_%s_latent.pt" % (i, side)), map_location="cpu", weights_only=True)["latent"].float(); Image.fromarray(draw(a)).save(f)
