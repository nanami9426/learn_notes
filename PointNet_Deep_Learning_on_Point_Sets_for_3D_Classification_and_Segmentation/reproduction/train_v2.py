import csv
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime

from torch.utils.data import (
    DataLoader,
    Subset,
    TensorDataset
)

from modelnet40 import ModelNet40Dataset
from models.pointnet_v2 import PointNetV2

from train import train_one_epoch, evaluate


ROOT = Path(__file__).resolve().parent

BATCH_SIZE = 32
NUM_POINTS = 1024
NUM_CLASSES = 40
NUM_EPOCHS = 100
LEARNING_RATE = 0.001

SEED = 42

# 学习率策略
# fixed / step / cosine
LR_MODE = "step"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

def create_datasets():

    dataset = ModelNet40Dataset(
        split="train",
        num_points=NUM_POINTS,
        rotate=True,
        rotation_seed=SEED,
        jitter=True,
        jitter_sigma=0.02,
        jitter_seed=SEED + 1
    )

    rng = np.random.default_rng(SEED)

    train_indices = []
    val_indices = []

    # 对每个类别分别划分
    for class_id in range(NUM_CLASSES):

        indices = np.where(
            dataset.labels == class_id
        )[0]

        indices = rng.permutation(indices)

        val_count = round(len(indices) * 0.1)

        val_indices.extend(indices[:val_count])
        train_indices.extend(indices[val_count:])

    # 训练集保留随机采样和数据增强
    train_dataset = Subset(
        dataset,
        train_indices
    )

    # 验证集固定采样，不进行数据增强
    val_points = torch.from_numpy(
        dataset.points[val_indices, :NUM_POINTS, :]
    ).float()

    val_points = val_points.transpose(
        1, 2
    ).contiguous()

    val_labels = torch.from_numpy(
        dataset.labels[val_indices]
    ).long()

    val_dataset = TensorDataset(
        val_points,
        val_labels
    )

    print("\n===== 数据集划分 =====")
    print("训练集数量", len(train_dataset))
    print("验证集数量", len(val_dataset))

    print(
        "训练集与验证集的交集数量",
        len(set(train_indices) & set(val_indices))
    )

    return train_dataset, val_dataset

def create_scheduler(optimizer):

    if LR_MODE == "fixed":

        return None

    elif LR_MODE == "step":

        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=20,
            gamma=0.5
        )

    elif LR_MODE == "cosine":

        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=NUM_EPOCHS,
            eta_min=0.00001
        )

    else:

        raise ValueError("未知的学习率策略")


def plot_history(history, save_dir):

    history = np.array(history)

    epochs = history[:, 0]
    lr = history[:, 1]

    train_loss = history[:, 2]
    train_acc = history[:, 3]

    val_loss = history[:, 4]
    val_acc = history[:, 5]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5)
    )

    # Loss 曲线
    axes[0].plot(epochs, train_loss, label="Train")
    axes[0].plot(epochs, val_loss, label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    # Accuracy 曲线
    axes[1].plot(epochs, train_acc, label="Train")
    axes[1].plot(epochs, val_acc, label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()

    # 学习率曲线
    axes[2].plot(epochs, lr, color="red")
    axes[2].set_title("Learning Rate")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"PointNet V2 with Input T-Net - {LR_MODE}"
    )

    plt.tight_layout()

    plt.savefig(
        save_dir / "training_curves.png",
        dpi=200
    )

    plt.close()


def main():

    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print("计算设备", DEVICE)
    print("学习率策略", LR_MODE)

    # 创建实验目录
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    save_dir = (
        ROOT / "results" /
        f"pointnet_v2_{LR_MODE}_{timestamp}"
    )

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 创建数据集
    train_dataset, val_dataset = create_datasets()

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    # 创建模型
    model = PointNetV2(
        num_classes=NUM_CLASSES
    ).to(DEVICE)


    print("\n===== 模型信息 =====")

    print("模型名称 PointNet V2")

    print("Input T-Net: True")

    print("Feature T-Net: False")

    print(
        "模型参数数量",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )

    # 损失函数
    criterion = nn.CrossEntropyLoss()

    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # 学习率调度器
    scheduler = create_scheduler(optimizer)

    best_acc = -1.0
    best_epoch = 0

    history = []

    with open(
        save_dir / "history.csv",
        "w",
        newline=""
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "epoch",
            "lr",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc"
        ])

        for epoch in range(1, NUM_EPOCHS + 1):

            # 获取本轮实际使用的学习率
            current_lr = optimizer.param_groups[0]["lr"]

            print(
                f"\n===== Epoch "
                f"{epoch}/{NUM_EPOCHS} ====="
            )

            print(f"Learning Rate: {current_lr:.8f}")

            # 训练
            train_loss, train_acc = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                DEVICE
            )

            # 验证
            val_loss, val_acc = evaluate(
                model,
                val_loader,
                criterion,
                DEVICE
            )

            print(
                f"Train Loss: {train_loss:.4f} "
                f"Acc: {train_acc:.2f}%"
            )

            print(
                f"Val Loss: {val_loss:.4f} "
                f"Acc: {val_acc:.2f}%"
            )

            # 记录实验数据
            row = [
                epoch,
                current_lr,
                train_loss,
                train_acc,
                val_loss,
                val_acc
            ]

            history.append(row)

            writer.writerow(row)
            f.flush()

            # 保存验证集准确率最高的模型
            if val_acc > best_acc:

                best_acc = val_acc
                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    save_dir / "best.pth"
                )

                print("已保存最佳模型")

            # 保存第20轮模型
            if epoch == 20:

                torch.save(
                    model.state_dict(),
                    save_dir / "epoch_20.pth"
                )

            # 更新下一轮的学习率
            if scheduler is not None:

                scheduler.step()

    # 保存最后一轮模型
    torch.save(
        model.state_dict(),
        save_dir / "last.pth"
    )

    # 绘制曲线
    plot_history(history, save_dir)

    print("\n===== 实验结果 =====")

    print("学习率策略", LR_MODE)

    print(
        f"第20轮验证准确率 "
        f"{history[19][5]:.2f}%"
    )

    print(
        f"最终验证准确率 "
        f"{history[-1][5]:.2f}%"
    )

    print(f"最佳验证准确率 {best_acc:.2f}%")
    print("最佳 Epoch", best_epoch)

    print("保存目录", save_dir)


if __name__ == "__main__":
    main()