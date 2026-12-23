from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch

from skimage.measure import marching_cubes

from decoder import DeepSDFDecoder


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# 加载模型文件
checkpoint = torch.load(
    CHECKPOINTS / "chair_no_dropout.pth",
    map_location=device,
    weights_only=True
)

print("Checkpoint keys:", checkpoint.keys())

latent_dim = checkpoint["latent_dim"]

print("Latent dimension:", latent_dim)
print("Training steps:", checkpoint["steps"])


# 创建网络
model = DeepSDFDecoder(
    latent_dim=latent_dim
).to(device)

# 加载网络参数
model.load_state_dict(
    checkpoint["model"]
)

model.eval()


# 取出训练好的椅子编码
latent = checkpoint["latent_codes"]["weight"]

print("Latent shape:", latent.shape)
print("Latent norm:", torch.norm(latent).item())

print("First 10 latent values:")
print(latent[0, :10])


N = 256

axis = torch.linspace(
    -1.0,
    1.0,
    N,
    device=device
)

points = torch.cartesian_prod(
    axis,
    axis,
    axis
)

print("Grid resolution:", N)

print("Points shape:", points.shape)

print("First 5 points:")
print(points[:5])


batch_size = 16384

predictions = []

with torch.no_grad():

    for i, xyz in enumerate(
        points.split(batch_size)
    ):

        # 为每一个空间点提供相同的椅子编码
        z = latent.expand(len(xyz), -1)

        # 拼接 latent code 和坐标
        inputs = torch.cat(
            [z, xyz],
            dim=1
        )

        # 预测 SDF
        pred_sdf = model(inputs)

        predictions.append(
            pred_sdf.cpu()
        )

        if i == 0:

            print("XYZ:", xyz.shape)
            print("Latent:", z.shape)
            print("Inputs:", inputs.shape)
            print("Pred SDF:", pred_sdf.shape)

        if (i + 1) % 32 == 0:

            print(f"Processed batches: {i + 1}")


sdf = torch.cat(
    predictions,
    dim=0
)

print("SDF shape:", sdf.shape)

print("SDF min:", sdf.min().item())
print("SDF max:", sdf.max().item())


volume = sdf.reshape(
    N, N, N
).numpy()

print("Volume shape:", volume.shape)

print("Inside grid points:", (volume < 0).sum())

print("Outside grid points:", (volume > 0).sum())

assert np.isfinite(volume).all()

assert volume.min() < 0 < volume.max()


step = 2.0 / (N - 1)

verts, faces, normals, values = marching_cubes(
    volume,
    level=0.0,
    spacing=(step, step, step),
    gradient_direction="ascent"
)

# 恢复到 [-1, 1] 坐标空间
verts -= 1.0


print("Vertices:", verts.shape)

print("Faces:", faces.shape)

print("Normals:", normals.shape)

print("Min coordinates:", verts.min(axis=0))

print("Max coordinates:", verts.max(axis=0))


obj_path = RESULTS / f"chair_no_dropout_{N}.obj"

with open(obj_path, "w") as f:

    # 写入顶点
    for v in verts:

        f.write(
            f"v {v[0]} {v[1]} {v[2]}\n"
        )

    # 写入三角面
    for face in faces:

        f.write(
            f"f {face[0]+1} "
            f"{face[1]+1} "
            f"{face[2]+1}\n"
        )

print("OBJ saved to:", obj_path)


original = np.load(
    RESULTS / "chair_mesh.npz"
)

original_verts = original["vertices"]

original_faces = original["faces"]


fig = plt.figure(figsize=(14, 7))


def plot_mesh(ax, vertices, triangles, title, color):

    ax.plot_trisurf(
        vertices[:, 0],
        -vertices[:, 2],
        vertices[:, 1],
        triangles=triangles,
        color=color,
        linewidth=0,
        antialiased=True,
        shade=True
    )

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=45)

    ax.set_title(title, fontsize=14)

    ax.set_axis_off()


# 原始椅子
ax1 = fig.add_subplot(
    121,
    projection="3d"
)

plot_mesh(
    ax1,
    original_verts,
    original_faces,
    "Original ShapeNet Mesh",
    "lightgray"
)


# 重建椅子
ax2 = fig.add_subplot(
    122,
    projection="3d"
)

plot_mesh(
    ax2,
    verts,
    faces,
    f"DeepSDF Reconstruction ({N}³)",
    "steelblue"
)


plt.tight_layout()

image_path = RESULTS / f"chair_no_dropout_{N}.png"

plt.savefig(
    image_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("Image saved to:", image_path)


# 固定椅背中部的高度
y_slice = 0.35

resolution = 600

x = torch.linspace(
    -0.55, 0.55,
    resolution,
    device=device
)

z = torch.linspace(
    0.30, 0.65,
    resolution,
    device=device
)

X, Z = torch.meshgrid(
    x, z,
    indexing="xy"
)

Y = torch.full_like(X, y_slice)

slice_points = torch.stack(
    [X, Y, Z],
    dim=-1
)

slice_points = slice_points.reshape(-1, 3)

print("Slice points:", slice_points.shape)


slice_predictions = []

with torch.no_grad():

    for xyz in slice_points.split(16384):

        latent_batch = latent.expand(
            len(xyz), -1
        )

        inputs = torch.cat(
            [latent_batch, xyz],
            dim=1
        )

        pred = model(inputs)

        slice_predictions.append(
            pred.cpu()
        )


slice_sdf = torch.cat(
    slice_predictions,
    dim=0
)

slice_sdf = slice_sdf.reshape(
    resolution,
    resolution
).numpy()

print("Slice SDF min:", slice_sdf.min())
print("Slice SDF max:", slice_sdf.max())


fig, ax = plt.subplots(figsize=(14, 5))

image = ax.imshow(
    slice_sdf,
    origin="lower",
    extent=[-0.55, 0.55, 0.30, 0.65],
    cmap="RdBu_r",
    vmin=-0.03,
    vmax=0.03,
    aspect="equal"
)

# 绘制 SDF=0 的轮廓
ax.contour(
    X.cpu().numpy(),
    Z.cpu().numpy(),
    slice_sdf,
    levels=[0],
    colors="black",
    linewidths=1.5
)

fig.colorbar(
    image,
    ax=ax,
    label="Predicted SDF"
)

ax.set_xlabel("X")
ax.set_ylabel("Z")

ax.set_title(
    "DeepSDF Horizontal Slice (Y = 0.35)"
)

plt.tight_layout()

slice_path = RESULTS / "chair_slice_no_dropout.png"

plt.savefig(
    slice_path,
    dpi=180,
    bbox_inches="tight"
)

plt.close()

print("Slice saved to:", slice_path)