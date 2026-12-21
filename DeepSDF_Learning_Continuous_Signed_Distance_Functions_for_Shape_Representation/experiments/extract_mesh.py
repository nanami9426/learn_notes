from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parent.parent

torch.set_num_threads(2)

# 定义与训练时相同的网络结构
model = nn.Sequential(
    nn.Linear(3, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 1)
)

# 加载训练好的权重
weights = ROOT / "checkpoints" / "sphere_mlp.pth"

model.load_state_dict(
    torch.load(
        weights,
        map_location="cpu",
        weights_only=True
    )
)

model.eval()


N = 64

axis = torch.linspace(-1.5, 1.5, N)

points = torch.cartesian_prod(
    axis,
    axis,
    axis
)

print("points shape:", points.shape)


with torch.no_grad():

    predictions = []

    for batch in points.split(16384):

        pred = model(batch)

        predictions.append(pred)

    sdf = torch.cat(predictions, dim=0)

print("sdf shape:", sdf.shape)

volume = sdf.reshape(N, N, N).numpy()

print("volume shape:", volume.shape)


step = 3.0 / (N - 1)

verts, faces, normals, values = marching_cubes(
    volume,
    level=0,
    spacing=(step, step, step)
)

verts -= 1.5

print("Vertices:", verts.shape)
print("Faces:", faces.shape)
print("Normals:", normals.shape)


fig = plt.figure(figsize=(6, 6))

ax = fig.add_subplot(projection="3d")

ax.plot_trisurf(
    verts[:, 0],
    verts[:, 1],
    verts[:, 2],
    triangles=faces,
    color="steelblue",
    linewidth=0.08,
    edgecolor="#24364a"
)

ax.set_box_aspect((1, 1, 1))

ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

ax.set_title("Reconstructed Sphere")

fig.savefig(
    ROOT / "results" / f"sphere_{N}.png",
    dpi=150
)

plt.close(fig)


radii = np.linalg.norm(verts, axis=1)

print("Mean radius:", radii.mean())
print("Min radius:", radii.min())
print("Max radius:", radii.max())

error = np.abs(radii - 1.0).mean()

print("Radius MAE:", error)