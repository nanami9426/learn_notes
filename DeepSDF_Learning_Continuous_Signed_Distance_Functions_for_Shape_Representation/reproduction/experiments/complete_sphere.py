from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)
torch.set_num_threads(2)

# 潜在编码维度
D = 4

# 20 个不同半径的球体
radii = torch.linspace(0.4, 1.0, 20)

print(radii)

codes = nn.Embedding(
    num_embeddings=20,
    embedding_dim=4
)

nn.init.normal_(
    codes.weight,
    mean=0.0,
    std=0.01
)

print(codes.weight)
print(codes.weight.shape)

ids = torch.tensor([0, 3, 3, 5])

z = codes(ids)

print(z)
print(z.shape)

decoder = nn.Sequential(
    nn.Linear(D + 3, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 1)
)


optimizer = torch.optim.Adam([
    {
        "params": decoder.parameters(),
        "lr": 0.001
    },
    {
        "params": codes.parameters(),
        "lr": 0.003
    }
])


for step in range(1, 2001):

    # 1. 随机选择物体 ID
    ids = torch.randint(20, (1024,))

    # 2. 随机生成三维空间坐标
    xyz = torch.rand(1024, 3) * 3 - 1.5

    # 3. 获取对应物体的半径
    radius = radii[ids, None]

    # 4. 计算真实 SDF
    target = xyz.norm(dim=1, keepdim=True) - radius

    # 5. 获取对应物体的潜在编码
    z = codes(ids)

    # 6. 拼接潜在编码与空间坐标
    inputs = torch.cat([z, xyz], dim=1)

    # 7. 预测 SDF
    pred = decoder(inputs)

    # 8. 计算重建误差
    sdf_loss = F.l1_loss(pred, target)

    # 9. 潜在向量正则化
    reg_loss = z.square().sum(dim=1).mean()

    loss = sdf_loss + 0.0001 * reg_loss

    # 10. 联合优化
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 1 or step % 500 == 0:

        print(
            f"step {step:4d} | "
            f"SDF MAE {sdf_loss.item():.6f}"
        )


def upper_surface(radius, n=512):

    # 随机生成单位方向向量
    normals = F.normalize(
        torch.randn(n, 3),
        dim=1
    )

    # 将所有方向限制在上半球
    normals[:, 2] = normals[:, 2].abs()

    # 生成球体表面坐标
    surface = radius * normals

    return surface, normals

test_radius = 0.83

surface, normals = upper_surface(test_radius)

print(surface.shape)
print(normals.shape)



# 构建上半球的 SDF 观测数据
eta = 0.03

# 沿表面法向量向外采样
outside = surface + eta * normals

# 沿表面法向量向内采样
inside = surface - eta * normals

# 拼接内外采样点
xyz = torch.cat([outside, inside], dim=0)

# 构造对应的 SDF 标签
positive = torch.full((len(surface), 1), eta)
negative = torch.full((len(surface), 1), -eta)

target = torch.cat([positive, negative], dim=0)

print("Observed xyz:", xyz.shape)
print("Observed target:", target.shape)

# 确认所有观测点都位于上半球
assert (xyz[:, 2] >= 0).all()

decoder.eval()

decoder.requires_grad_(False)

new_code = nn.Parameter(
    torch.randn(1, D) * 0.01
)

print("初始编码", new_code)

optimizer_z = torch.optim.Adam(
    [new_code],
    lr=0.005
)

for step in range(1, 301):

    # 所有观测点属于同一个物体
    z = new_code.expand(len(xyz), -1)

    inputs = torch.cat([z, xyz], dim=1)

    pred = decoder(inputs)

    sdf_loss = F.l1_loss(pred, target)

    reg_loss = new_code.square().sum()

    loss = sdf_loss + 0.0001 * reg_loss

    optimizer_z.zero_grad()
    loss.backward()
    optimizer_z.step()

    if step == 1 or step % 100 == 0:

        print(
            f"step {step:4d} | "
            f"loss {sdf_loss.item():.6f}"
        )

print("优化后的编码", new_code)


N = 64

axis = torch.linspace(-1.5, 1.5, N)

points = torch.cartesian_prod(
    axis, axis, axis
)

with torch.no_grad():

    predictions = []

    for batch in points.split(16384):

        z = new_code.expand(len(batch), -1)

        inputs = torch.cat(
            [z, batch],
            dim=1
        )

        pred = decoder(inputs)

        predictions.append(pred)

    sdf = torch.cat(predictions, dim=0)

volume = sdf.reshape(N, N, N).numpy()


step = 3.0 / (N - 1)

verts, faces, _, _ = marching_cubes(
    volume,
    level=0,
    spacing=(step, step, step)
)

verts -= 1.5

r = np.linalg.norm(verts, axis=1)

error = np.abs(r - 0.83)

upper = verts[:, 2] >= 0

lower = verts[:, 2] < 0

print("Mean radius:", r.mean())

print("Upper MAE:", error[upper].mean())

print("Lower MAE:", error[lower].mean())



# ==============================
# 可视化形状补全结果
# ==============================

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)

fig = plt.figure(figsize=(16, 5))

# 1. 输入的上半球点云
ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    surface[:, 0].numpy(),
    surface[:, 1].numpy(),
    surface[:, 2].numpy(),
    s=5,
    c="steelblue"
)

ax1.set_title("Input: Upper Hemisphere")
ax1.set_box_aspect((1, 1, 1))


# 2. 重建的完整球体
ax2 = fig.add_subplot(132, projection="3d")

ax2.plot_trisurf(
    verts[:, 0],
    verts[:, 1],
    verts[:, 2],
    triangles=faces,
    color="steelblue",
    edgecolor="#24364a",
    linewidth=0.08
)

ax2.set_title("Reconstructed Sphere")
ax2.set_box_aspect((1, 1, 1))


# 3. 区分已知区域和补全区域
ax3 = fig.add_subplot(133, projection="3d")

ax3.scatter(
    verts[upper, 0],
    verts[upper, 1],
    verts[upper, 2],
    c="steelblue",
    s=2,
    label="Observed region"
)

ax3.scatter(
    verts[lower, 0],
    verts[lower, 1],
    verts[lower, 2],
    c="orange",
    s=2,
    label="Completed region"
)

ax3.set_title("Observed vs Completed")
ax3.set_box_aspect((1, 1, 1))

ax3.legend()

# 统一坐标范围
for ax in [ax1, ax2, ax3]:

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

plt.tight_layout()

save_path = output_dir / "complete_sphere.png"

plt.savefig(save_path, dpi=150)

plt.close()

print("Image saved to:", save_path)


checkpoint_dir = ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

torch.save(
    {
        "decoder": decoder.state_dict(),
        "latent_codes": codes.state_dict(),
        "radii": radii,
        "new_code": new_code.detach(),
        "latent_dim": D
    },
    checkpoint_dir / "multi_sphere.pth"
)

print("Model saved successfully.")