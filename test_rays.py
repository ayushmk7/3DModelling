"""Run: python test_rays.py"""
import torch
from src.rendering import get_rays, raw2outputs

# Non-square image, so swapped x/y cannot pass.
H, W, f = 3, 5, 2.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
rays_o, rays_d = get_rays(H, W, K, torch.eye(4))
assert rays_d.shape == (H, W, 3) and rays_o.shape == (H, W, 3)
row, col = 2, 4
assert torch.allclose(rays_d[row, col], torch.tensor([(col - W / 2) / f, -(row - H / 2) / f, -1.0]))

# An all-empty scene must still get a gradient, or training can never start.
raw = torch.full((1, 8, 4), -5.0, requires_grad=True)
raw2outputs(raw, torch.linspace(2, 6, 8), torch.tensor([[0., 0., -1.]]), white_bkgd=True)[0].sum().backward()
assert raw.grad[..., 3].abs().sum() > 0
print("ok")
