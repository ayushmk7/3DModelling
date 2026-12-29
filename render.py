#!/usr/bin/env python3
"""Render held-out camera poses from a trained NeRF and report PSNR against the real photos."""
import argparse
import os
import numpy as np
import torch
from PIL import Image
from src.dataset import NeRFDataset
from src.pipeline import build_model
from src.rendering import get_rays, render_rays


def main():
    p = argparse.ArgumentParser(description="Render novel views")
    p.add_argument("--ckpt", type=str, default="outputs/nerf.pt")
    p.add_argument("--basedir", type=str, default="data/lego")
    p.add_argument("--split", type=str, default="test", help="Uses transforms_<split>.json")
    p.add_argument("--n", type=int, default=5, help="Number of views to render")
    p.add_argument("--chunk", type=int, default=4096, help="Rays per batch; lower it if out of memory")
    p.add_argument("--outdir", type=str, default="outputs/renders")
    cli = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(cli.ckpt, map_location=device)
    args = argparse.Namespace(**ckpt["args"])
    model, query = build_model(args, device)
    model.load_state_dict(ckpt["model"])

    data = NeRFDataset(cli.basedir, split=cli.split)
    H, W, f = data.H, data.W, data.focal
    K = torch.tensor([[f, 0, 0.5 * W], [0, f, 0.5 * H], [0, 0, 1]], dtype=torch.float32, device=device)
    os.makedirs(cli.outdir, exist_ok=True)

    psnrs = []
    for k in range(min(cli.n, len(data))):
        rays_o, rays_d = get_rays(H, W, K, torch.tensor(data.poses[k], device=device))
        with torch.no_grad():
            rgb = torch.cat([
                render_rays(o, d, args.near, args.far, args.N_samples, model, query, white_bkgd=ckpt["white_bkgd"])[0]
                for o, d in zip(rays_o.reshape(-1, 3).split(cli.chunk), rays_d.reshape(-1, 3).split(cli.chunk))
            ]).reshape(H, W, 3).cpu().numpy()
        psnrs.append(-10. * np.log10(np.mean((rgb - data.imgs[k]) ** 2)))
        Image.fromarray((rgb.clip(0, 1) * 255).astype(np.uint8)).save(os.path.join(cli.outdir, f"{cli.split}_{k:03d}.png"))
        print(f"view {k}: PSNR {psnrs[-1]:.2f} dB")
    print(f"mean PSNR over {len(psnrs)} views: {np.mean(psnrs):.2f} dB")


if __name__ == "__main__":
    main()
