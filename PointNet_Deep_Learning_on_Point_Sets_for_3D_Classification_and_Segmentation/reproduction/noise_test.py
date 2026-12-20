import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from models.pointnet import PointNetClassifier
from modelnet40 import ModelNet40Dataset


ROOT = Path(__file__).resolve().parent

RESULT_DIR = ROOT / "results" / "robustness_comparison"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", device)

# 四组模型
RUNS = {
    "Baseline": "pointnet_v1_20261219_173859",

    "Rotation":
        "pointnet_v1_rotation_20261219_182737",

    "Jitter":
        "pointnet_v1_jitter_20261219_184310",

    "Rotation + Jitter":
        "pointnet_v1_rotation_jitter_20261219_184550"
}

# 噪声强度
SIGMAS = [
    0.0,
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.08,
    0.10
]

# 重复实验次数
REPEATS = 3

# 测试集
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

models = {}

for name, run_name in RUNS.items():

    model_path = (
        ROOT / "checkpoints"
        / run_name / "epoch_020.pth"
    )

    model = PointNetClassifier(
        num_classes=40
    ).to(device)

    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    models[name] = model

    print(f"{name} 加载完成")


@torch.no_grad()
def evaluate_noise(models, loader, sigma, seed):

    # 创建独立的随机数生成器
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    # 统计各个模型的正确预测数量
    correct = {
        name: 0 for name in models
    }

    total = 0

    for points, labels in loader:

        # 添加高斯噪声
        if sigma > 0:

            noise = torch.randn(
                points.shape,
                dtype=points.dtype,
                generator=generator
            ) * sigma

            points = points + noise

        points = points.to(device)
        labels = labels.to(device)

        # 四个模型使用完全相同的输入
        for name, model in models.items():

            outputs = model(points)

            predictions = outputs.argmax(dim=1)

            correct[name] += (
                predictions == labels
            ).sum().item()

        total += labels.size(0)

    # 计算准确率
    accuracies = {
        name: 100 * count / total
        for name, count in correct.items()
    }

    return accuracies


# 保存准确率均值
results = {
    name: [] for name in models
}

# 保存准确率标准差
std_results = {
    name: [] for name in models
}

print("\n===== 开始噪声鲁棒性测试 =====")

for sigma in SIGMAS:

    print(f"\nNoise Sigma = {sigma}")

    repeat_results = {
        name: [] for name in models
    }

    # 无噪声时只需要测试一次
    repeats = 1 if sigma == 0 else REPEATS

    for repeat in range(repeats):

        accuracies = evaluate_noise(
            models,
            test_loader,
            sigma,
            seed=1000 + repeat
        )

        for name, accuracy in accuracies.items():

            repeat_results[name].append(accuracy)

    # 统计均值和标准差
    for name in models:

        mean_acc = np.mean(repeat_results[name])

        std_acc = np.std(repeat_results[name])

        results[name].append(mean_acc)

        std_results[name].append(std_acc)

        print(
            f"{name:20s} "
            f"{mean_acc:.2f}% ± {std_acc:.2f}"
        )


csv_path = RESULT_DIR / "noise_results.csv"

with open(csv_path, "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow(
        ["sigma", "model", "mean_accuracy", "std_accuracy"]
    )

    for i, sigma in enumerate(SIGMAS):

        for name in models:

            writer.writerow([
                sigma,
                name,
                results[name][i],
                std_results[name][i]
            ])

print("\n测试数据已保存")

fig, ax = plt.subplots(figsize=(12, 7))

colors = [
    "royalblue",
    "darkorange",
    "seagreen",
    "crimson"
]

markers = ["o", "s", "^", "D"]

for i, name in enumerate(models):

    means = np.array(results[name])

    stds = np.array(std_results[name])

    # 绘制平均准确率
    ax.plot(
        SIGMAS,
        means,
        color=colors[i],
        marker=markers[i],
        linewidth=2,
        markersize=6,
        label=name
    )

    # 绘制标准差区间
    ax.fill_between(
        SIGMAS,
        means - stds,
        means + stds,
        color=colors[i],
        alpha=0.12
    )

# 标记训练时使用的噪声强度
ax.axvline(
    0.02,
    color="gray",
    linestyle="--",
    label="Training noise sigma = 0.02"
)

ax.set_title(
    "PointNet - Noise Robustness Comparison",
    fontsize=16
)

ax.set_xlabel(
    "Gaussian Noise Standard Deviation",
    fontsize=12
)

ax.set_ylabel(
    "Classification Accuracy (%)",
    fontsize=12
)

ax.set_xticks(SIGMAS)

ax.set_ylim(0, 100)

ax.grid(alpha=0.3)

ax.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "noise_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("噪声鲁棒性曲线已保存")

fig, ax = plt.subplots(figsize=(12, 7))

for i, (name, run_name) in enumerate(RUNS.items()):

    path = (
        ROOT / "results"
        / run_name / "rotation_results.npz"
    )

    data = np.load(path)

    angles = data["angles"]

    accuracies = data["accuracies"]

    mean_acc = np.mean(accuracies[:-1])

    ax.plot(
        angles,
        accuracies,
        color=colors[i],
        marker=markers[i],
        linewidth=2,
        markersize=5,
        label=f"{name} ({mean_acc:.2f}%)"
    )

ax.set_title(
    "PointNet - Rotation Robustness Comparison",
    fontsize=16
)

ax.set_xlabel("Rotation Angle (degrees)")

ax.set_ylabel("Classification Accuracy (%)")

ax.set_xticks(range(0, 361, 30))

ax.set_xlim(0, 360)
ax.set_ylim(0, 100)

ax.grid(alpha=0.3)

ax.legend()

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "rotation_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("旋转鲁棒性对比曲线已保存")