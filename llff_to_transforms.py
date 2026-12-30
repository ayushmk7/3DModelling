#!/usr/bin/env python3
"""Convert a real-photo LLFF scene (e.g. Fern: poses_bounds.npy + images_8/*.png) to transforms_{train,test}.json.

Every 8th photo is held out for testing.
"""
import argparse
import glob
import json
import os
import numpy as np
from PIL import Image

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("basedir")
p.add_argument("--images", default="images_8", help="Image folder inside basedir")
a = p.parse_args()

files = sorted(glob.glob(os.path.join(a.basedir, a.images, "*.png")))
data = np.load(os.path.join(a.basedir, "poses_bounds.npy"))
assert len(files) == len(data), f"{len(files)} images but {len(data)} poses"
poses, bounds = data[:, :15].reshape(-1, 3, 5), data[:, 15:]
_, W_full, f_full = poses[0, :, 4]
W = Image.open(files[0]).width
focal = f_full * W / W_full

# LLFF axes are [down, right, back]; NeRF wants [right, up, back].
c2w = np.stack([poses[:, :, 1], -poses[:, :, 0], poses[:, :, 2], poses[:, :, 3]], -1)
assert np.allclose(np.linalg.det(c2w[:, :, :3]), 1, atol=1e-3)
# Center the cameras and scale the nearest depth to 1.
scale = 1 / bounds.min()
c2w[:, :, 3] = (c2w[:, :, 3] - c2w[:, :, 3].mean(0)) * scale

frames = [{"file_path": os.path.splitext(os.path.relpath(f, a.basedir))[0],
           "transform_matrix": m.tolist() + [[0, 0, 0, 1]]} for f, m in zip(files, c2w)]
for split, keep in (("train", lambda i: i % 8), ("test", lambda i: not i % 8)):
    with open(os.path.join(a.basedir, f"transforms_{split}.json"), "w") as fp:
        json.dump({"camera_angle_x": 2 * float(np.arctan(0.5 * W / focal)),
                   "frames": [fr for i, fr in enumerate(frames) if keep(i)]}, fp)
print(f"use: --near 0.9 --far {bounds.max() * scale + 0.05:.1f}")
