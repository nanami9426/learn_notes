import math
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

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


# 加载模型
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

print("模型加载完成")


# 加载数据集
train_dataset, val_dataset = create_datasets()

class_names = train_dataset.dataset.class_names

del train_dataset

# 选择类别
target_class = "airplane"

class_id = class_names.index(target_class)


# 获取验证集标签
val_labels = val_dataset.tensors[1]

# 找到对应类别的所有样本
indices = torch.where(
    val_labels == class_id
)[0]

# 选择第一个样本
sample_index = indices[0].item()


points, label = val_dataset[sample_index]

# 添加 Batch 维度
points = points.unsqueeze(0).to(DEVICE)


print("\n===== 样本信息 =====")

print("样本索引", sample_index)
print("物体类别", class_names[label.item()])
print("点云维度", points.shape)


def rotation_y(angle):

    theta = math.radians(angle)

    c = math.cos(theta)
    s = math.sin(theta)

    R = torch.tensor([
        [c,  0, s],
        [0,  1, 0],
        [-s, 0, c]
    ],
        dtype=torch.float32,
        device=DEVICE
    )

    return R

angles = [0, 45, 90, 120, 180, 270]

original_list = []
aligned_list = []
matrix_list = []
prediction_list = []


with torch.no_grad():

    for angle in angles:

        # 创建旋转矩阵
        R = rotation_y(angle)

        # 旋转输入点云
        rotated_points = R @ points

        # 获取分类结果和变换矩阵
        outputs, T = model(
            rotated_points,
            return_transform=True
        )

        # 使用 T-Net 预测的矩阵对齐
        aligned_points = T @ rotated_points

        # 获取预测类别
        prediction = outputs.argmax(
            dim=1
        ).item()


        print(f"\n===== 旋转角度 {angle}° =====")

        print(
            "预测类别",
            class_names[prediction]
        )

        print("T-Net 变换矩阵")

        print(T[0])


        # 保存结果
        original_list.append(
            rotated_points[0].cpu().numpy()
        )

        aligned_list.append(
            aligned_points[0].cpu().numpy()
        )

        matrix_list.append(
            T[0].cpu()
        )

        prediction_list.append(
            class_names[prediction]
        )

fig, axes = plt.subplots(
    2,
    len(angles),
    figsize=(22, 8)
)


# 统一每一行的坐标范围
original_limit = max(
    np.abs(p).max()
    for p in original_list
) * 1.1

aligned_limit = max(
    np.abs(p).max()
    for p in aligned_list
) * 1.1


for i, angle in enumerate(angles):

    original = original_list[i]

    aligned = aligned_list[i]


    # 原始点云
    axes[0, i].scatter(
        original[0],
        original[2],
        s=2,
        c="royalblue"
    )

    axes[0, i].set_xlim(
        -original_limit,
        original_limit
    )

    axes[0, i].set_ylim(
        -original_limit,
        original_limit
    )

    axes[0, i].set_title(
        f"Input {angle}°"
    )


    # 变换后的点云
    axes[1, i].scatter(
        aligned[0],
        aligned[2],
        s=2,
        c="orangered"
    )

    axes[1, i].set_xlim(
        -aligned_limit,
        aligned_limit
    )

    axes[1, i].set_ylim(
        -aligned_limit,
        aligned_limit
    )

    axes[1, i].set_title(
        f"Aligned {angle}°\n"
        f"{prediction_list[i]}"
    )


    for row in range(2):

        axes[row, i].set_aspect("equal")

        axes[row, i].set_xticks([])
        axes[row, i].set_yticks([])


fig.suptitle(
    "Input T-Net Alignment - Airplane",
    fontsize=18
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "airplane_alignment.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n点云对齐图片已保存")

print("\n===== 空间对齐误差分析 =====")

# 原始点云对应的变换矩阵
T0 = matrix_list[0]

for i, angle in enumerate(angles):

    R = rotation_y(angle).cpu()

    T = matrix_list[i]

    # 计算对齐矩阵误差
    error = torch.linalg.matrix_norm(
        T @ R - T0
    )

    # 计算正交误差
    orthogonal_error = torch.linalg.matrix_norm(
        T @ T.T - torch.eye(3)
    )

    # 计算行列式
    determinant = torch.linalg.det(T)

    # 计算奇异值
    singular_values = torch.linalg.svdvals(T)


    print(f"\n旋转角度 {angle}°")

    print(
        f"对齐矩阵误差 {error.item():.6f}"
    )

    print(
        f"正交误差 {orthogonal_error.item():.6f}"
    )

    print(
        f"行列式 {determinant.item():.6f}"
    )

    print(
        "奇异值",
        singular_values.numpy()
    )