"""Run: python test_rays.py. Non-square image, so swapped x/y cannot pass."""
import torch
from src.rendering import get_rays

H, W, f = 3, 5, 2.0
K = torch.tensor([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
rays_o, rays_d = get_rays(H, W, K, torch.eye(4))
assert rays_d.shape == (H, W, 3) and rays_o.shape == (H, W, 3)
row, col = 2, 4
assert torch.allclose(rays_d[row, col], torch.tensor([(col - W / 2) / f, -(row - H / 2) / f, -1.0]))
print("ok")
