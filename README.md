This is a complete implementation of Neural Radiance Fields (NeRF) for 3D reconstruction.

Results

![Held-out views: ground truth next to NeRF render, for Lego and Fern](assets/results.jpg)

Each pair is the held-out image (left) and the render from the same camera (right). None of these views were used in training.

| Scene | Training images | Steps | Held-out views | Mean PSNR |
|---|---|---|---|---|
| Lego (synthetic, 800x800) | 100 | 20,000 | 25 (every 8th test view) | 23.16 dB |
| Fern (real photos, 504x378) | 17 | 15,000 | 3 (every 8th photo) | 22.45 dB |

These are short runs on an Apple M5 Pro GPU with 64 samples per ray and a single network (no coarse/fine pair), so fine detail is still soft. The original paper trains for 100k-300k steps. Both scenes come from the original NeRF authors' [released data](https://www.matthewtancik.com/nerf).

Put your data in a folder (e.g. data/lego) with:

- transforms_train.json - NeRF-style metadata with:
  - camera_angle_x (float): horizontal field of view in radians
  - frames: list of objects, each with:
    - file_path: path to the image without extension (e.g. train/r_0)
    - transform_matrix: 4x4 camera-to-world matrix (list of 4 lists of 4 floats)

- Images - PNG files at the paths given in file_path plus .png (e.g. train/r_0.png).

You can use the original NeRF Blender scenes (e.g. Lego) directly. Real-photo LLFF scenes (e.g. Fern) need `llff_to_transforms.py` first, shown below.

Hardware requirements

- Use an NVIDIA GPU with at least 6GB of VRAM (e.g. a 1660) or an Apple Silicon Mac. It falls back to CPU, which is very slow. It also requires 16GB or above of RAM.
- If you do not have that, use external hardware acceleration (e.g. Thunder).
- I personally used Google's Colab notebook as it provides a few hours of free GPU usage. You can also get the pro version which gets you more access to the GPU, thus helping in training and running the model.
- Other options to run this could be cloud computing services.

Train and render

```bash
pip install -r requirements.txt
python train.py --basedir data/lego            # saves outputs/nerf.pt
python render.py --basedir data/lego           # renders held-out test views, prints PSNR
python test_rays.py                            # checks ray geometry and gradients

# real photos (Fern)
python llff_to_transforms.py data/fern         # holds out every 8th photo, prints near/far
python train.py --basedir data/fern --near 0.9 --far 4.8 --precrop_iters 0 --N_iters 15000 --ckpt outputs/fern.pt
python render.py --basedir data/fern --ckpt outputs/fern.pt
```
