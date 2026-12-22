from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from DeepSDF_Learning_Continuous_Signed_Distance_Functions_for_Shape_Representation.reproduction.experiments.sdf_visualization import sphere_sdf


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)
torch.set_num_threads(2)

radius = 1.0

model = nn.Sequential(
    nn.Linear(3, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 128),
    nn.ReLU(),

    nn.Linear(128, 1)
)

print(model)

# 在一个边长为 3 的立方体空间中随机生成了 1024 个三维坐标
# xyz = torch.rand(1024, 3) * 3 - 1.5

# 每个点的SDF
# target = xyz.norm(dim=1, keepdim=True) - radius

criterion = nn.L1Loss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

for step in range(1, 1001):

    # 1. 随机生成空间采样点
    xyz = torch.rand(1024, 3) * 3 - 1.5

    # 2. 根据数学公式计算真实 SDF
    target = xyz.norm(dim=1, keepdim=True) - radius

    # 3. 神经网络预测 SDF
    pred = model(xyz)

    # 4. 计算损失
    loss = criterion(pred, target)

    # 5. 清空梯度
    optimizer.zero_grad()

    # 6. 反向传播
    loss.backward()

    # 7. 更新网络参数
    optimizer.step()

    if step == 1 or step % 200 == 0:
        print(f"step {step:4d}  loss = {loss.item():.6f}")

Z = 0.6

axis = np.linspace(-1.5, 1.5, 301)

X, Y = np.meshgrid(axis, axis)

truth = sphere_sdf(X, Y, Z, radius)

grid = np.stack(
    [X, Y, np.full_like(X, Z)],
    axis=-1
)

print("grid shape:", grid.shape)

points = torch.tensor(
    grid,
    dtype=torch.float32
).reshape(-1, 3)

print("points shape:", points.shape)

model.eval()

with torch.no_grad():

    estimate = model(points)

    estimate = estimate.reshape(X.shape).numpy()

# 计算平均绝对误差
mae = np.abs(estimate - truth).mean()

print(f"Slice MAE = {mae:.6f}")

# 绘制对比图
fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4.5),
    layout="constrained"
)

for ax, values, title in zip(
    axes,
    [truth, estimate],
    ["True SDF", "MLP prediction"]
):

    field = ax.contourf(
        X, Y, values,
        levels=np.linspace(-1.5, 1.5, 101),
        cmap="RdBu_r"
    )

    ax.contour(
        X, Y, values,
        levels=[0],
        colors="black"
    )

    ax.set(
        aspect="equal",
        title=title,
        xlabel="X",
        ylabel="Y"
    )

fig.colorbar(field, ax=axes, label="SDF")

output_dir = ROOT / "results"
output_dir.mkdir(exist_ok=True)

fig.savefig(output_dir / "fit_sphere.png", dpi=150)

plt.close(fig)

checkpoint_dir = ROOT / "checkpoints"
checkpoint_dir.mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    checkpoint_dir / "sphere_mlp.pth"
)