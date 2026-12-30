import os
import torch
import torch.optim as optim
import numpy as np
from src.model import NeRF
from src.encoding import PositionalEncoding
from src.rendering import render_rays, get_rays
from src.dataset import NeRFDataset

def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def build_model(args, device):
    embed_fn = PositionalEncoding(args.multires).to(device)
    embeddirs_fn = PositionalEncoding(args.multires_views).to(device)
    model = NeRF(D=8, W=256, input_ch=embed_fn.out_dim, input_ch_views=embeddirs_fn.out_dim, output_ch=4).to(device)

    def network_query_fn(pts, viewdirs, network):
        # pts: [..., N_samples, 3], viewdirs: [..., 3] (same for all samples on a ray)
        flat = pts.reshape(-1, 3)
        viewdirs = viewdirs / torch.norm(viewdirs, dim=-1, keepdim=True)
        viewdirs_expanded = viewdirs.unsqueeze(-2).expand_as(pts).reshape(-1, 3)
        raw = network(torch.cat([embed_fn(flat), embeddirs_fn(viewdirs_expanded)], -1))
        return raw.reshape(*pts.shape[:-1], 4)

    return model, network_query_fn

def train_pipeline(args):
    device = pick_device()
    
    dataset = NeRFDataset(args.basedir, split='train')
    H, W, focal = dataset.H, dataset.W, dataset.focal
    K = torch.tensor([
        [focal, 0, 0.5*W],
        [0, focal, 0.5*H],
        [0, 0, 1]
    ], dtype=torch.float32, device=device)

    model, network_query_fn = build_model(args, device)
    optimizer = optim.Adam(model.parameters(), lr=args.lrate)

    N_rand = args.N_rand

    for i in range(args.N_iters):
        img_i = np.random.choice(len(dataset))
        target = dataset.imgs[img_i]
        pose = dataset.poses[img_i]
        target = torch.Tensor(target).to(device)
        pose = torch.Tensor(pose).to(device)

        rays_o, rays_d = get_rays(H, W, K, pose)
        
        coords = torch.stack(torch.meshgrid(torch.linspace(0, H-1, H), torch.linspace(0, W-1, W), indexing='ij'), -1)
        if i < args.precrop_iters:
            # Center crop first, or mostly-empty scenes can collapse to blank background.
            coords = coords[H//4:H - H//4, W//4:W - W//4]
        coords = torch.reshape(coords, [-1,2])
        select_inds = np.random.choice(coords.shape[0], size=[N_rand], replace=False)
        select_coords = coords[select_inds].long()
        
        rays_o = rays_o[select_coords[:,0], select_coords[:,1]]
        rays_d = rays_d[select_coords[:,0], select_coords[:,1]]
        target_s = target[select_coords[:,0], select_coords[:,1]]

        rgb, _, _ = render_rays(rays_o, rays_d, args.near, args.far, args.N_samples, model, network_query_fn, perturb=1., white_bkgd=dataset.white_bkgd)

        loss = torch.mean((rgb - target_s)**2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (i + 1) % 1000 == 0 or i == 0:
            print(f"iter {i+1}/{args.N_iters} loss={loss.item():.6f}")

    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "args": vars(args), "white_bkgd": dataset.white_bkgd}, args.ckpt)
    print(f"saved {args.ckpt}")

