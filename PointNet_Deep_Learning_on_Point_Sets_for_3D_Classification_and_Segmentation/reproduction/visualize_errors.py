import csv
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from modelnet40 import ModelNet40Dataset


ROOT = Path(__file__).resolve().parent

RUN_NAME = "pointnet_v1_20261219_173859"

RESULT_DIR = ROOT / "results" / RUN_NAME

# 加载测试集
dataset = ModelNet40Dataset(
    split="test",
    num_points=1024
)

class_names = dataset.class_names

# 读取错误分类记录
with open(
    RESULT_DIR / "wrong_samples.csv",
    "r"
) as f:

    wrong_samples = list(csv.DictReader(f))

# 建立错误样本索引集合
wrong_indices = {
    int(item["index"])
    for item in wrong_samples
}

print("错误样本数量", len(wrong_indices))

def find_correct_sample(class_name):

    class_id = class_names.index(class_name)

    # 找到该类别的所有样本索引
    indices = np.where(
        dataset.labels == class_id
    )[0]

    # 找到第一个预测正确的样本
    for idx in indices:

        if int(idx) not in wrong_indices:
            return int(idx)

    raise ValueError(
        f"没有找到正确分类的 {class_name} 样本"
    )

def draw_cloud(ax, index, title, cmap):

    points, label = dataset[index]

    # (3, 1024) → (1024, 3)
    points = points.transpose(0, 1).numpy()

    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]

    ax.scatter(
        x,
        y,
        z,
        c=y,
        cmap=cmap,
        s=5
    )

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(
        elev=25,
        azim=45,
        vertical_axis="y"
    )

    ax.set_title(title, fontsize=12)

    # 隐藏坐标轴，方便观察物体形状
    ax.set_axis_off()

# 选择四个具有代表性的错误样本
selected_indices = [2022, 266, 828, 1383]

# 根据索引建立查询字典
wrong_dict = {
    int(item["index"]): item
    for item in wrong_samples
}

fig = plt.figure(figsize=(15, 18))

for row, index in enumerate(selected_indices):

    item = wrong_dict[index]

    true_name = item["true"]
    pred_name = item["pred"]

    confidence = float(item["confidence"])

    # 找到真实类别中预测正确的样本
    true_index = find_correct_sample(true_name)

    # 找到预测类别中预测正确的样本
    pred_index = find_correct_sample(pred_name)

    print(
        f"样本 {index} | "
        f"{true_name} → {pred_name} | "
        f"置信度 {confidence * 100:.2f}%"
    )

    # 左图：真实类别对照
    ax1 = fig.add_subplot(
        4, 3, row * 3 + 1,
        projection="3d"
    )

    draw_cloud(
        ax1,
        true_index,
        f"Correct: {true_name}\nIndex {true_index}",
        "viridis"
    )

    # 中图：误判样本
    ax2 = fig.add_subplot(
        4, 3, row * 3 + 2,
        projection="3d"
    )

    draw_cloud(
        ax2,
        index,
        f"True: {true_name} | Pred: {pred_name}\n"
        f"Index {index} | Confidence: {confidence * 100:.2f}%",
        "autumn"
    )

    # 右图：预测类别对照
    ax3 = fig.add_subplot(
        4, 3, row * 3 + 3,
        projection="3d"
    )

    draw_cloud(
        ax3,
        pred_index,
        f"Correct: {pred_name}\nIndex {pred_index}",
        "viridis"
    )

fig.suptitle(
    "PointNet - Misclassification Analysis",
    fontsize=20
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

plt.savefig(
    RESULT_DIR / "error_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("错误样本对比图保存完成")