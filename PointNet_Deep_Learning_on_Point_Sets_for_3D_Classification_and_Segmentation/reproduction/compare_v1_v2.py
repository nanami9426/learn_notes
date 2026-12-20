import math
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from models.pointnet import PointNetClassifier
from models.pointnet_v2 import PointNetV2

from train_v2 import create_datasets


ROOT = Path(__file__).resolve().parent

RESULT_DIR = ROOT / "results"

SAVE_DIR = RESULT_DIR / "v1_v2_comparison"

SAVE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", DEVICE)


V1_DIR = RESULT_DIR / "lr_step_20261219_205851"

V2_DIR = RESULT_DIR / "pointnet_v2_step_20261220_155427"


# 创建模型
model_v1 = PointNetClassifier(
    num_classes=40
).to(DEVICE)

model_v2 = PointNetV2(
    num_classes=40
).to(DEVICE)


# 加载最佳权重
model_v1.load_state_dict(
    torch.load(
        V1_DIR / "best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model_v2.load_state_dict(
    torch.load(
        V2_DIR / "best.pth",
        map_location=DEVICE,
        weights_only=True
    )
)


model_v1.eval()
model_v2.eval()

print("V1 模型加载完成")
print("V2 模型加载完成")

train_dataset, val_dataset = create_datasets()

# 释放不需要的训练集
del train_dataset


val_loader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)


print("验证集数量", len(val_dataset))

def rotate_y(points, angle):

    theta = math.radians(angle)

    c = math.cos(theta)
    s = math.sin(theta)

    R = torch.tensor([
        [c,  0, s],
        [0,  1, 0],
        [-s, 0, c]
    ],
        dtype=points.dtype,
        device=points.device
    )

    return R @ points

@torch.no_grad()
def predict(model, loader, angle):

    model.eval()

    all_predictions = []
    all_labels = []

    for points, labels in loader:

        points = points.to(DEVICE)

        # 旋转点云
        rotated_points = rotate_y(
            points,
            angle
        )

        # 模型预测
        outputs = model(rotated_points)

        predictions = outputs.argmax(dim=1)

        all_predictions.append(
            predictions.cpu()
        )

        all_labels.append(labels)

    all_predictions = torch.cat(
        all_predictions
    )

    all_labels = torch.cat(
        all_labels
    )

    return all_predictions, all_labels

angles = list(range(0, 360, 15))

models = {
    "V1": model_v1,
    "V2": model_v2
}

results = {}


for name, model in models.items():

    print(f"\n===== {name} 旋转测试 =====")

    # 获取原始预测
    original_predictions, labels = predict(
        model,
        val_loader,
        0
    )

    accuracies = []
    consistencies = []

    for angle in angles:

        if angle == 0:

            predictions = original_predictions

        else:

            predictions, _ = predict(
                model,
                val_loader,
                angle
            )

        # 分类准确率
        accuracy = (
            predictions == labels
        ).float().mean().item() * 100

        # 预测一致率
        consistency = (
            predictions == original_predictions
        ).float().mean().item() * 100

        accuracies.append(accuracy)
        consistencies.append(consistency)

        print(
            f"Angle {angle:3d}° | "
            f"Accuracy {accuracy:.2f}% | "
            f"Consistency {consistency:.2f}%"
        )

    results[name] = {
        "accuracy": np.array(accuracies),
        "consistency": np.array(consistencies)
    }


print("\n========== 实验汇总 ==========")


for name, result in results.items():

    acc = result["accuracy"]
    consistency = result["consistency"]

    print(f"\n===== {name} =====")

    print(
        f"原始准确率 {acc[0]:.2f}%"
    )

    print(
        f"平均准确率 {acc.mean():.2f}%"
    )

    print(
        f"最高准确率 {acc.max():.2f}%"
    )

    print(
        f"最低准确率 {acc.min():.2f}%"
    )

    print(
        f"准确率标准差 {acc.std():.4f}"
    )

    print(
        f"准确率极差 "
        f"{acc.max() - acc.min():.2f}"
    )

    print(
        f"平均预测一致率 "
        f"{consistency[1:].mean():.2f}%"
    )

    print(
        f"最低预测一致率 "
        f"{consistency[1:].min():.2f}%"
    )

# 保存 CSV

with open(
    SAVE_DIR / "rotation_comparison.csv",
    "w",
    newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "angle",
        "v1_accuracy",
        "v2_accuracy",
        "v1_consistency",
        "v2_consistency"
    ])

    for i, angle in enumerate(angles):

        writer.writerow([
            angle,
            results["V1"]["accuracy"][i],
            results["V2"]["accuracy"][i],
            results["V1"]["consistency"][i],
            results["V2"]["consistency"][i]
        ])


# 绘制对比图
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

colors = {
    "V1": "tab:blue",
    "V2": "tab:orange"
}


for name, result in results.items():

    axes[0].plot(
        angles,
        result["accuracy"],
        marker="o",
        color=colors[name],
        label=name
    )

    axes[1].plot(
        angles,
        result["consistency"],
        marker="o",
        color=colors[name],
        label=name
    )


axes[0].set_title("Rotation Accuracy")
axes[0].set_ylabel("Accuracy (%)")

axes[1].set_title("Prediction Consistency")
axes[1].set_ylabel("Consistency (%)")


for ax in axes:

    ax.set_xlabel("Rotation Angle (degrees)")
    ax.set_xticks(range(0, 360, 30))
    ax.grid(alpha=0.3)
    ax.legend()


fig.suptitle(
    "PointNet V1 vs V2 - Rotation Robustness",
    fontsize=16
)

plt.tight_layout()

plt.savefig(
    SAVE_DIR / "rotation_comparison.png",
    dpi=200
)

plt.close()

print("\n结果保存目录", SAVE_DIR)