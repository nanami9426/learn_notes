import csv
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from datetime import datetime
from pathlib import Path
from torch.utils.data import DataLoader

from modelnet40 import ModelNet40Dataset
from models.pointnet import PointNetClassifier


# 项目根目录
ROOT = Path(__file__).resolve().parent

# 超参数
BATCH_SIZE = 32
NUM_POINTS = 1024
NUM_CLASSES = 40
NUM_EPOCHS = 20
LEARNING_RATE = 0.001
NUM_WORKERS = 0
SEED = 42
ROTATE = True
JITTER = True
JITTER_SIGMA = 0.02
# 计算设备
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):

    # 切换到训练模式
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (points, labels) in enumerate(
        train_loader
    ):

        # 将数据送入 GPU
        points = points.to(device)
        labels = labels.to(device)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(points)

        # 计算损失
        loss = criterion(outputs, labels)

        # 检查损失是否正常
        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Batch {batch_idx + 1} 出现 NaN 或 Inf"
            )

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

        # 预测类别
        predictions = outputs.argmax(dim=1)

        # 当前 Batch 大小
        batch_size = labels.size(0)

        # 累计统计
        total_loss += loss.item() * batch_size

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

        # 打印进度
        if (batch_idx + 1) % 50 == 0:

            print(
                f"  Batch [{batch_idx + 1:03d}/"
                f"{len(train_loader)}] "
                f"Loss: {total_loss / total_samples:.4f} "
                f"Acc: {100 * total_correct / total_samples:.2f}%"
            )

    # 计算整个 Epoch 的指标
    epoch_loss = total_loss / total_samples

    epoch_accuracy = (
        100 * total_correct / total_samples
    )

    return epoch_loss, epoch_accuracy

@torch.no_grad()
def evaluate(
    model,
    data_loader,
    criterion,
    device
):

    # 切换到评估模式
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for points, labels in data_loader:

        points = points.to(device)
        labels = labels.to(device)

        outputs = model(points)

        loss = criterion(outputs, labels)

        predictions = outputs.argmax(dim=1)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    avg_loss = total_loss / total_samples

    accuracy = 100 * total_correct / total_samples

    return avg_loss, accuracy

def main():

    # 固定随机种子
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("=" * 60)
    print("PointNet ModelNet40 Training")
    print("=" * 60)

    print("计算设备", DEVICE)

    if DEVICE.type == "cuda":
        print("GPU", torch.cuda.get_device_name(0))

    # 创建本次实验名称
    version = "pointnet_v1"

    if ROTATE:
        version += "_rotation"

    if JITTER:
        version += "_jitter"

    run_name = datetime.now().strftime(
        f"{version}_%Y%m%d_%H%M%S"
    )

    # 创建输出目录
    checkpoint_dir = ROOT / "checkpoints" / run_name
    log_dir = ROOT / "logs" / run_name
    result_dir = ROOT / "results" / run_name

    for directory in [
        checkpoint_dir,
        log_dir,
        result_dir
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    print("实验名称", run_name)

    # 创建训练集和测试集
    train_dataset = ModelNet40Dataset(
        split="train",
        num_points=NUM_POINTS,
        rotate=ROTATE,
        rotation_seed=SEED,
        jitter=JITTER,
        jitter_sigma=JITTER_SIGMA,
        jitter_seed=SEED + 1
    )

    test_dataset = ModelNet40Dataset(
        split="test",
        num_points=NUM_POINTS
    )

    # 创建训练集 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    # 创建测试集 DataLoader
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        drop_last=False
    )

    # 创建模型
    model = PointNetClassifier(
        num_classes=NUM_CLASSES
    ).to(DEVICE)

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("\n===== 训练配置 =====")
    print("训练样本数量", len(train_dataset))
    print("测试样本数量", len(test_dataset))
    print("训练批次数量", len(train_loader))
    print("测试批次数量", len(test_loader))
    print("Batch Size", BATCH_SIZE)
    print("Epochs", NUM_EPOCHS)
    print("Learning Rate", LEARNING_RATE)
    print("Random Rotation", ROTATE)
    print("Jitter", JITTER)
    print("Jitter Sigma", JITTER_SIGMA)

    # 训练历史
    train_losses = []
    train_accuracies = []

    # 创建 CSV 日志
    log_path = log_dir / "train_log.csv"

    with open(log_path, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "train_loss",
            "train_accuracy",
            "learning_rate",
            "time_seconds"
        ])

    print("\n===== 开始正式训练 =====")

    start_time = time.perf_counter()

    for epoch in range(NUM_EPOCHS):

        epoch_start = time.perf_counter()

        print("\n" + "=" * 60)

        print(
            f"Epoch [{epoch + 1:02d}/{NUM_EPOCHS}]"
        )

        print("=" * 60)

        # 训练一个 Epoch
        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            DEVICE
        )

        epoch_time = time.perf_counter() - epoch_start

        # 获取当前学习率
        current_lr = optimizer.param_groups[0]["lr"]

        # 记录历史数据
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # 打印当前轮结果
        print(
            f"Train Loss: {train_loss:.6f} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Time: {epoch_time:.2f}s"
        )

        # 写入训练日志
        with open(log_path, "a", newline="") as f:

            writer = csv.writer(f)

            writer.writerow([
                epoch + 1,
                train_loss,
                train_acc,
                current_lr,
                epoch_time
            ])

        # 保存当前 Epoch 的模型权重
        torch.save(
            model.state_dict(),
            checkpoint_dir /
            f"epoch_{epoch + 1:03d}.pth"
        )

        # 保存最新完整训练状态
        torch.save(
            {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "num_points": NUM_POINTS,
                "num_classes": NUM_CLASSES,
                "class_names": train_dataset.class_names
            },
            checkpoint_dir / "last.pth"
        )

    total_time = time.perf_counter() - start_time

    print("\n===== 训练完成 =====")

    print(f"总训练时间 {total_time / 60:.2f} 分钟")

    print("\n===== 测试集评估 =====")

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion,
        DEVICE
    )

    print(f"Test Loss: {test_loss:.6f}")

    print(f"Test Accuracy: {test_acc:.2f}%")

    # 保存测试结果
    with open(
        log_dir / "test_result.txt",
        "w",
        encoding="utf-8"
    ) as f:

        f.write(f"Test Loss: {test_loss:.6f}\n")
        f.write(f"Test Accuracy: {test_acc:.2f}%\n")

    # 绘制训练曲线
    epochs = range(1, NUM_EPOCHS + 1)

    fig, axes = plt.subplots(
        1, 2,
        figsize=(14, 5)
    )

    # Loss 曲线
    axes[0].plot(
        epochs,
        train_losses,
        marker="o",
        color="royalblue"
    )

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross Entropy Loss")
    axes[0].grid(alpha=0.3)

    # Accuracy 曲线
    axes[1].plot(
        epochs,
        train_accuracies,
        marker="o",
        color="seagreen"
    )

    axes[1].set_title("Training Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_ylim(0, 100)
    axes[1].grid(alpha=0.3)

    fig.suptitle(
        "Vanilla PointNet - ModelNet40",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        result_dir / "training_curve.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\n===== 实验结果保存完成 =====")

    print("模型目录", checkpoint_dir)
    print("日志目录", log_dir)
    print("图片目录", result_dir)


if __name__ == "__main__":
    main()