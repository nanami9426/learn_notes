import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from models.pointnet_v2 import PointNetV2
from train_v2 import create_datasets


ROOT = Path(__file__).resolve().parent

MODEL_DIR = (
    ROOT / "results" /
    "pointnet_v2_step_20261220_155427"
)

SAVE_DIR = ROOT / "results" / "tnet_analysis"

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


model = PointNetV2(
    num_classes=40
).to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_DIR / "best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()


train_dataset, val_dataset = create_datasets()

class_names = train_dataset.dataset.class_names

del train_dataset


val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

all_matrices = []
all_labels = []


with torch.no_grad():

    for points, labels in val_loader:

        points = points.to(DEVICE)

        # 直接调用 Input T-Net
        T = model.input_transform(points)

        all_matrices.append(T.cpu())

        all_labels.append(labels)


all_matrices = torch.cat(all_matrices)

all_labels = torch.cat(all_labels)


print("\n===== 变换矩阵信息 =====")

print("矩阵维度", all_matrices.shape)

print("标签维度", all_labels.shape)

T = all_matrices


# 奇异值
singular_values = torch.linalg.svdvals(T)


# 行列式
determinants = torch.linalg.det(T)


# 正交误差
orthogonal_errors = torch.linalg.matrix_norm(
    T @ T.transpose(1, 2) - torch.eye(3)
)


# 条件数
condition_numbers = (
    singular_values[:, 0]
    / singular_values[:, 2]
)


# 三个坐标轴分别被放大的倍数
axis_scales = torch.linalg.vector_norm(
    T,
    dim=1
)


print("\n===== 奇异值统计 =====")

print(
    "平均奇异值",
    singular_values.mean(dim=0)
)

print(
    "奇异值标准差",
    singular_values.std(dim=0)
)


print("\n===== 坐标轴缩放统计 =====")

print(
    "XYZ轴平均缩放倍数",
    axis_scales.mean(dim=0)
)

print(
    "XYZ轴缩放标准差",
    axis_scales.std(dim=0)
)


def print_statistics(name, data):

    print(f"\n===== {name} =====")

    print(f"平均值 {data.mean().item():.4f}")

    print(f"标准差 {data.std().item():.4f}")

    print(f"最小值 {data.min().item():.4f}")

    print(f"最大值 {data.max().item():.4f}")

    print(f"中位数 {data.median().item():.4f}")


print_statistics(
    "行列式",
    determinants
)

print_statistics(
    "正交误差",
    orthogonal_errors
)

print_statistics(
    "条件数",
    condition_numbers
)


print("\n===== 矩阵方向统计 =====")

print(
    "正行列式数量",
    (determinants > 0).sum().item()
)

print(
    "负行列式数量",
    (determinants < 0).sum().item()
)

print(
    "秩小于3的矩阵数量",
    (torch.linalg.matrix_rank(T) < 3).sum().item()
)

print("\n===== 不同类别的变换特性 =====")

print(
    f"{'Class':<15}"
    f"{'S1':>8}"
    f"{'S2':>8}"
    f"{'S3':>8}"
    f"{'Det':>10}"
    f"{'Cond':>8}"
)


for class_id, name in enumerate(class_names):

    mask = all_labels == class_id

    if not mask.any():
        continue

    s = singular_values[mask].mean(dim=0)

    det = determinants[mask].mean()

    cond = condition_numbers[mask].mean()


    print(
        f"{name:<15}"
        f"{s[0].item():>8.2f}"
        f"{s[1].item():>8.2f}"
        f"{s[2].item():>8.2f}"
        f"{det.item():>10.2f}"
        f"{cond.item():>8.2f}"
    )

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)


# 奇异值分布
for i in range(3):

    axes[0, i].hist(
        singular_values[:, i].numpy(),
        bins=40,
        color="steelblue",
        edgecolor="white"
    )

    axes[0, i].set_title(
        f"Singular Value {i + 1}"
    )


# 行列式分布
axes[1, 0].hist(
    determinants.numpy(),
    bins=40,
    color="darkorange",
    edgecolor="white"
)

axes[1, 0].set_title("Determinant")


# 正交误差分布
axes[1, 1].hist(
    orthogonal_errors.numpy(),
    bins=40,
    color="seagreen",
    edgecolor="white"
)

axes[1, 1].set_title("Orthogonality Error")


# 条件数分布
finite_cond = condition_numbers[
    torch.isfinite(condition_numbers)
]

axes[1, 2].hist(
    finite_cond.numpy(),
    bins=40,
    color="mediumpurple",
    edgecolor="white"
)

axes[1, 2].set_title("Condition Number")


for ax in axes.flat:

    ax.set_ylabel("Sample Count")
    ax.grid(alpha=0.2)


fig.suptitle(
    "Input T-Net Transformation Analysis",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "tnet_statistics.png",
    dpi=200
)

plt.close()


# 保存矩阵，方便后续分析
np.savez(
    SAVE_DIR / "tnet_statistics.npz",
    matrices=T.numpy(),
    labels=all_labels.numpy(),
    singular_values=singular_values.numpy(),
    determinants=determinants.numpy(),
    orthogonal_errors=orthogonal_errors.numpy(),
    condition_numbers=condition_numbers.numpy(),
    axis_scales=axis_scales.numpy()
)

print("\n统计结果已保存")


print("\n===== 点云形状归一化实验 =====")


# 获取全部验证点云
points = val_dataset.tensors[0]

print("原始点云维度", points.shape)


# 应用 T-Net 预测的变换矩阵
aligned_points = torch.bmm(
    all_matrices,
    points
)

print("变换后点云维度", aligned_points.shape)

def shape_ratio(points):

    # points: (B, 3, N)

    # 计算质心
    center = points.mean(
        dim=2,
        keepdim=True
    )

    # 中心化
    centered = points - center

    # 奇异值分解
    values = torch.linalg.svdvals(
        centered
    )

    # 最大奇异值 / 最小奇异值
    ratio = (
        values[:, 0]
        / values[:, 2].clamp_min(1e-8)
    )

    return ratio

ratio_before = shape_ratio(points)

ratio_after = shape_ratio(aligned_points)


print_statistics(
    "变换前形状比例",
    ratio_before
)

print_statistics(
    "变换后形状比例",
    ratio_after
)


# 统计空间分布更加均衡的样本
improved = ratio_after < ratio_before


print(
    "\n形状比例减小的样本数量",
    improved.sum().item()
)

print(
    "形状比例增大的样本数量",
    (ratio_after > ratio_before).sum().item()
)

print(
    "形状比例减小的样本占比",
    f"{improved.float().mean().item() * 100:.2f}%"
)

print("\n===== 不同类别的形状变化 =====")

print(
    f"{'Class':<15}"
    f"{'Before':>10}"
    f"{'After':>10}"
    f"{'Decrease':>12}"
)


for class_id, name in enumerate(class_names):

    mask = all_labels == class_id

    if not mask.any():
        continue

    before = ratio_before[mask].mean()

    after = ratio_after[mask].mean()

    decrease = (
        (before - after)
        / before
        * 100
    )


    print(
        f"{name:<15}"
        f"{before.item():>10.3f}"
        f"{after.item():>10.3f}"
        f"{decrease.item():>11.2f}%"
    )

fig, ax = plt.subplots(
    figsize=(8, 8)
)


# 排除退化点云
centered = points - points.mean(
    dim=2,
    keepdim=True
)

singular = torch.linalg.svdvals(
    centered.double()
)

valid_mask = (
    singular[:, 2] > 1e-6 * singular[:, 0]
)

before_valid = ratio_before[valid_mask]
after_valid = ratio_after[valid_mask]

print("有效样本数量", valid_mask.sum().item())


ax.scatter(
    before_valid.numpy(),
    after_valid.numpy(),
    s=15,
    alpha=0.5,
    color="royalblue"
)

# 使用对数坐标
ax.set_xscale("log")
ax.set_yscale("log")


# 绘制 y=x 参考线
max_value = max(
    before_valid.max().item(),
    after_valid.max().item()
)

ax.plot(
    [1, max_value],
    [1, max_value],
    "r--",
    label="y = x"
)


ax.set_xlabel("Shape Ratio Before T-Net")

ax.set_ylabel("Shape Ratio After T-Net")

ax.set_title(
    "Effect of Input T-Net on Point Cloud Shape"
)

ax.set_aspect("equal", adjustable="box")

ax.grid(alpha=0.3)

ax.legend()

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "shape_ratio_comparison.png",
    dpi=200
)

plt.close()

print("\n形状对比图已保存")