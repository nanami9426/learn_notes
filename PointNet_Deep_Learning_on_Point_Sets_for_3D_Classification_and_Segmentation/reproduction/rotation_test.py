import math
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from modelnet40 import ModelNet40Dataset
from models.pointnet import PointNetClassifier


ROOT = Path(__file__).resolve().parent

RUN_NAME = "pointnet_v1_rotation_jitter_20261219_184550"

MODEL_PATH = (
    ROOT / "checkpoints" / RUN_NAME / "epoch_020.pth"
)

RESULT_DIR = ROOT / "results" / RUN_NAME

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", device)

# 加载测试集
test_dataset = ModelNet40Dataset(
    split="test",
    num_points=1024
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

# 创建并加载模型
model = PointNetClassifier(
    num_classes=40
).to(device)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("模型加载完成")


def rotate_y(points, angle):

    # 角度转换为弧度
    theta = math.radians(angle)

    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)

    # 构建旋转矩阵
    R = torch.tensor([
        [cos_theta, 0, sin_theta],
        [0,         1, 0],
        [-sin_theta, 0, cos_theta]
    ],
        dtype=points.dtype,
        device=points.device
    )

    # 矩阵乘法
    rotated_points = R @ points

    return rotated_points


@torch.no_grad()
def evaluate_rotation(model, loader, angle):

    model.eval()

    correct = 0
    total = 0

    for points, labels in loader:

        points = points.to(device)
        labels = labels.to(device)

        # 旋转点云
        rotated_points = rotate_y(points, angle)

        # 前向传播
        outputs = model(rotated_points)

        # 获取预测结果
        predictions = outputs.argmax(dim=1)

        # 统计正确数量
        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    accuracy = 100 * correct / total

    return accuracy

angles = list(range(0, 361, 15))

accuracies = []

print("\n===== 旋转鲁棒性测试 =====")

for angle in angles:

    accuracy = evaluate_rotation(
        model,
        test_loader,
        angle
    )

    accuracies.append(accuracy)

    print(
        f"Angle: {angle:3d}° | "
        f"Accuracy: {accuracy:.2f}%"
    )

# 保存结果
np.savez(
    RESULT_DIR / "rotation_results.npz",
    angles=angles,
    accuracies=accuracies
)

print("\n===== 统计结果 =====")

print(f"原始准确率: {accuracies[0]:.2f}%")

print(f"最低准确率: {min(accuracies):.2f}%")

print(
    f"最低准确率对应角度: "
    f"{angles[np.argmin(accuracies)]}°"
)

print(
    f"平均准确率: "
    f"{np.mean(accuracies[:-1]):.2f}%"
)



fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(
    angles,
    accuracies,
    color="royalblue",
    linewidth=2,
    marker="o",
    label="Vanilla PointNet"
)

# 原始准确率参考线
ax.axhline(
    accuracies[0],
    color="red",
    linestyle="--",
    label=f"Original Accuracy: {accuracies[0]:.2f}%"
)

ax.set_xlabel("Rotation Angle (degrees)", fontsize=12)

ax.set_ylabel("Classification Accuracy (%)", fontsize=12)

ax.set_title(
    "PointNet - Rotation Robustness",
    fontsize=16
)

ax.set_xticks(range(0, 361, 30))

ax.set_xlim(0, 360)
ax.set_ylim(0, 100)

ax.grid(alpha=0.3)

ax.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "rotation_robustness.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\n旋转测试曲线保存完成")