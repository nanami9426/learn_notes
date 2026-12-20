from modelnet40 import ModelNet40Dataset
from models.pointnet import PointNetClassifier

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader

from modelnet40 import ModelNet40Dataset
from models.pointnet import PointNetClassifier


# 项目根目录
ROOT = Path(__file__).resolve().parent

# 固定随机种子
torch.manual_seed(42)
np.random.seed(42)

# 计算设备
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", device)

# 超参数
BATCH_SIZE = 32
NUM_POINTS = 1024
LEARNING_RATE = 0.001
NUM_STEPS = 200

# 加载训练集
train_dataset = ModelNet40Dataset(
    split="train",
    num_points=NUM_POINTS
)

# 创建 DataLoader
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

# 只取一个 Batch
points, labels = next(iter(train_loader))

# 将数据送入 GPU
points = points.to(device)
labels = labels.to(device)

print("\n===== 固定训练数据 =====")

print("输入维度", points.shape)
print("标签维度", labels.shape)
print("真实标签", labels)

# 创建模型
model = PointNetClassifier(
    num_classes=40
).to(device)

# 单批次过拟合实验暂时关闭 Dropout
for module in model.modules():
    if isinstance(module, nn.Dropout):
        module.p = 0.0

# 损失函数
criterion = nn.CrossEntropyLoss()

# 优化器
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# 保存训练前第一层的权重
initial_weight = (
    model.encoder[0].weight.detach().clone()
)

# 记录训练过程
loss_history = []
accuracy_history = []

print("\n===== 开始训练 =====")

# 切换到训练模式
model.train()

for step in range(NUM_STEPS):

    # 1. 清空上一轮梯度
    optimizer.zero_grad()

    # 2. 前向传播
    output = model(points)

    # 3. 计算损失
    loss = criterion(output, labels)

    # 检查损失是否正常
    if not torch.isfinite(loss):
        raise RuntimeError("Loss 出现 NaN 或 Inf")

    # 4. 反向传播
    loss.backward()

    # 5. 更新模型参数
    optimizer.step()

    # 6. 获取预测类别
    predictions = output.argmax(dim=1)

    # 7. 计算准确率
    accuracy = (
        predictions == labels
    ).float().mean().item() * 100

    # 8. 记录训练数据
    loss_history.append(loss.item())
    accuracy_history.append(accuracy)

    # 9. 打印训练信息
    if step == 0 or (step + 1) % 10 == 0:

        print(
            f"Step [{step + 1:03d}/{NUM_STEPS}] "
            f"Loss: {loss.item():.6f}  "
            f"Accuracy: {accuracy:.2f}%"
        )

print("\n===== 参数更新验证 =====")

# 获取训练后的第一层权重
final_weight = model.encoder[0].weight.detach()

# 计算权重变化量
weight_change = torch.abs(
    final_weight - initial_weight
)

print("权重平均变化量",
      weight_change.mean().item())

print("权重最大变化量",
      weight_change.max().item())

print("参数是否发生变化",
      torch.any(weight_change > 0).item())

print("\n===== 训练完成后的评估 =====")

model.eval()

with torch.no_grad():

    output = model(points)

    final_loss = criterion(output, labels)

    predictions = output.argmax(dim=1)

    correct = (predictions == labels).sum().item()

    accuracy = correct / len(labels) * 100

    print("最终损失", final_loss.item())
    print("正确预测数量", correct)
    print("最终准确率", f"{accuracy:.2f}%")

    print("\n真实标签")
    print(labels)

    print("\n预测标签")
    print(predictions)

print("\n===== 分类结果对比 =====")

for i in range(len(labels)):

    true_name = train_dataset.class_names[
        labels[i].item()
    ]

    pred_name = train_dataset.class_names[
        predictions[i].item()
    ]

    result = "正确" if true_name == pred_name else "错误"

    print(
        f"样本 {i + 1:02d} | "
        f"真实类别 {true_name:15s} | "
        f"预测类别 {pred_name:15s} | "
        f"{result}"
    )

# 创建画布
fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

steps = range(1, NUM_STEPS + 1)

# 损失曲线
axes[0].plot(
    steps,
    loss_history,
    color="royalblue",
    linewidth=2
)

axes[0].set_title("Training Loss")
axes[0].set_xlabel("Step")
axes[0].set_ylabel("Cross Entropy Loss")
axes[0].grid(alpha=0.3)

# 准确率曲线
axes[1].plot(
    steps,
    accuracy_history,
    color="seagreen",
    linewidth=2
)

axes[1].set_title("Training Accuracy")
axes[1].set_xlabel("Step")
axes[1].set_ylabel("Accuracy (%)")
axes[1].set_ylim(0, 105)
axes[1].grid(alpha=0.3)

fig.suptitle(
    "PointNet - Overfit One Batch",
    fontsize=16
)

plt.tight_layout()

# 保存图片
(ROOT / "results").mkdir(exist_ok=True)

plt.savefig(
    ROOT / "results" / "overfit_one_batch.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("\n训练曲线已保存")