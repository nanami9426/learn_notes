import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from models.pointnet import PointNetClassifier
from modelnet40 import ModelNet40Dataset


ROOT = Path(__file__).resolve().parent

# 本次训练实验名称
RUN_NAME = "pointnet_v1_20261219_173859"

# 模型路径
MODEL_PATH = (
    ROOT / "checkpoints" / RUN_NAME / "epoch_020.pth"
)

# 结果保存目录
RESULT_DIR = ROOT / "results" / RUN_NAME
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 计算设备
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

# 获取类别名称
class_names = test_dataset.class_names

# 创建模型
model = PointNetClassifier(
    num_classes=40
).to(device)

# 加载训练好的权重
state_dict = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)

model.load_state_dict(state_dict)

# 切换到评估模式
model.eval()

print("模型权重加载成功")

# 初始化混淆矩阵
confusion_matrix = np.zeros(
    (40, 40),
    dtype=np.int64
)

# 保存预测错误的样本
wrong_samples = []

sample_index = 0

with torch.no_grad():

    for points, labels in test_loader:

        points = points.to(device)
        labels = labels.to(device)

        # 前向传播
        outputs = model(points)

        # 获取各类别概率
        probabilities = torch.softmax(outputs, dim=1)

        # 获取预测类别及其置信度
        confidence, predictions = probabilities.max(dim=1)

        # 转换到 CPU
        labels = labels.cpu().numpy()
        predictions = predictions.cpu().numpy()
        confidence = confidence.cpu().numpy()

        # 统计每个样本
        for true, pred, conf in zip(
            labels, predictions, confidence
        ):

            confusion_matrix[true, pred] += 1

            # 保存错误分类样本
            if true != pred:

                wrong_samples.append({
                    "index": sample_index,
                    "true": class_names[true],
                    "pred": class_names[pred],
                    "confidence": float(conf)
                })

            sample_index += 1

print("\n混淆矩阵维度", confusion_matrix.shape)

print("测试样本总数", confusion_matrix.sum())

print("错误分类数量", len(wrong_samples))



# 每个类别的正确预测数量
correct_per_class = np.diag(confusion_matrix)

# 每个类别的真实样本数量
total_per_class = confusion_matrix.sum(axis=1)

# 每个类别的准确率
class_accuracy = (
    correct_per_class / total_per_class
)

# 总体准确率
overall_accuracy = (
    correct_per_class.sum()
    / confusion_matrix.sum()
)

# 平均类别准确率
mean_class_accuracy = np.mean(class_accuracy)

print("\n===== 总体评估结果 =====")

print(
    f"Overall Accuracy: "
    f"{overall_accuracy * 100:.2f}%"
)

print(
    f"Mean Class Accuracy: "
    f"{mean_class_accuracy * 100:.2f}%"
)

print("正确数量", correct_per_class.sum())
print("错误数量", len(wrong_samples))

print("\n===== 各类别准确率 =====")

for i, name in enumerate(class_names):

    print(
        f"{i:02d} | "
        f"{name:15s} | "
        f"{correct_per_class[i]:3d}/"
        f"{total_per_class[i]:3d} | "
        f"{class_accuracy[i] * 100:6.2f}%"
    )


# 按准确率从低到高排序
sorted_indices = np.argsort(class_accuracy)

print("\n===== 准确率最低的10个类别 =====")

for idx in sorted_indices[:10]:

    # 获取当前类别的预测分布
    row = confusion_matrix[idx].copy()

    # 排除正确分类
    row[idx] = 0

    # 找到最常混淆的类别
    confused_idx = np.argmax(row)

    print(
        f"{class_names[idx]:15s} | "
        f"准确率 {class_accuracy[idx] * 100:6.2f}% | "
        f"最常误判为 {class_names[confused_idx]:15s} | "
        f"误判 {row[confused_idx]} 次"
    )

wrong_samples.sort(
    key=lambda item: item["confidence"],
    reverse=True
)

print("\n===== 置信度最高的10个错误预测 =====")

for item in wrong_samples[:10]:

    print(
        f"样本 {item['index']:4d} | "
        f"真实 {item['true']:15s} | "
        f"预测 {item['pred']:15s} | "
        f"置信度 {item['confidence'] * 100:.2f}%"
    )

# 保存全部错误样本
with open(
    RESULT_DIR / "wrong_samples.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "index",
            "true",
            "pred",
            "confidence"
        ]
    )

    writer.writeheader()
    writer.writerows(wrong_samples)

# 按真实类别进行归一化
normalized_matrix = (
    confusion_matrix
    / total_per_class[:, None]
)

# 创建画布
fig, ax = plt.subplots(
    figsize=(16, 14)
)

# 绘制热力图
im = ax.imshow(
    normalized_matrix,
    cmap="Blues",
    vmin=0,
    vmax=1
)

# 设置坐标轴
ax.set_xticks(np.arange(40))
ax.set_yticks(np.arange(40))

ax.set_xticklabels(
    class_names,
    rotation=90,
    fontsize=9
)

ax.set_yticklabels(
    class_names,
    fontsize=9
)

ax.set_xlabel("Predicted Class", fontsize=13)
ax.set_ylabel("True Class", fontsize=13)

ax.set_title(
    f"PointNet - ModelNet40 Confusion Matrix\n"
    f"OA: {overall_accuracy * 100:.2f}% | "
    f"mAcc: {mean_class_accuracy * 100:.2f}%",
    fontsize=16
)

# 添加颜色条
fig.colorbar(
    im,
    ax=ax,
    shrink=0.8,
    label="Classification Ratio"
)

# 对角线及明显的错误分类标注百分比
for i in range(40):
    for j in range(40):

        value = normalized_matrix[i, j]

        if i == j or value >= 0.10:

            ax.text(
                j,
                i,
                f"{value * 100:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.5 else "black"
            )

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

fig, ax = plt.subplots(
    figsize=(12, 14)
)

names = [
    class_names[i] for i in sorted_indices
]

values = class_accuracy[sorted_indices] * 100

colors = plt.cm.RdYlGn(values / 100)

bars = ax.barh(
    names,
    values,
    color=colors
)

# 添加具体数值
ax.bar_label(
    bars,
    fmt="%.1f%%",
    padding=4,
    fontsize=9
)

# 平均类别准确率参考线
ax.axvline(
    mean_class_accuracy * 100,
    color="navy",
    linestyle="--",
    label=f"Mean Class Accuracy: "
          f"{mean_class_accuracy * 100:.2f}%"
)

ax.set_xlim(0, 110)

ax.set_xlabel("Accuracy (%)")

ax.set_title(
    "PointNet - Per-Class Accuracy on ModelNet40",
    fontsize=15
)

ax.grid(axis="x", alpha=0.25)

ax.legend(loc="lower right")

plt.tight_layout()

plt.savefig(
    RESULT_DIR / "class_accuracy.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\n评估结果保存完成")
print(RESULT_DIR)