import csv
import time
import torch
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from datetime import datetime
from torch.utils.data import DataLoader

from models.pointnet_v3 import (
    PointNetV3,
    pointnet_loss
)

from train_v2 import create_datasets


ROOT = Path(__file__).resolve().parent

BATCH_SIZE = 32
NUM_CLASSES = 40
NUM_EPOCHS = 100
LEARNING_RATE = 0.001

# 正交正则化系数
REG_WEIGHT = 0.001

SEED = 42

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def run_epoch(
    model,
    loader,
    optimizer=None
):

    # 判断当前是否处于训练阶段
    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    total_cls = 0.0
    total_reg = 0.0

    total_correct = 0
    total_samples = 0

    with torch.set_grad_enabled(training):

        for batch_idx, (points, labels) in enumerate(
            loader
        ):

            points = points.to(DEVICE)
            labels = labels.to(DEVICE)

            if training:

                optimizer.zero_grad(
                    set_to_none=True
                )

            # 前向传播
            outputs, T_input, T_feature = model(
                points,
                return_transform=True
            )

            # 计算联合损失
            loss, loss_cls, loss_reg = pointnet_loss(
                outputs,
                labels,
                T_feature,
                reg_weight=REG_WEIGHT
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    f"Batch {batch_idx + 1} 出现 NaN 或 Inf"
                )

            # 仅训练阶段更新参数
            if training:

                loss.backward()

                optimizer.step()

            # 获取分类结果
            predictions = outputs.argmax(dim=1)

            batch_size = labels.size(0)

            # 累计损失
            total_loss += loss.item() * batch_size

            total_cls += loss_cls.item() * batch_size

            total_reg += loss_reg.item() * batch_size

            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            if training and (batch_idx + 1) % 50 == 0:

                print(
                    f"  Batch [{batch_idx + 1:03d}/"
                    f"{len(loader)}] "
                    f"Total: {total_loss / total_samples:.4f} "
                    f"Cls: {total_cls / total_samples:.4f} "
                    f"Reg: {total_reg / total_samples:.4f} "
                    f"Acc: {100 * total_correct / total_samples:.2f}%"
                )

    return {
        "loss": total_loss / total_samples,
        "cls": total_cls / total_samples,
        "reg": total_reg / total_samples,
        "acc": 100 * total_correct / total_samples
    }


def plot_history(history, save_dir):

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10)
    )

    epochs = [
        row["epoch"]
        for row in history
    ]

    metrics = [
        ("loss", "Total Loss"),
        ("cls", "Classification Loss"),
        ("reg", "Orthogonal Loss"),
        ("acc", "Accuracy (%)")
    ]

    for ax, (key, title) in zip(
        axes.flat,
        metrics
    ):

        train_values = [
            row[f"train_{key}"]
            for row in history
        ]

        val_values = [
            row[f"val_{key}"]
            for row in history
        ]

        ax.plot(
            epochs,
            train_values,
            label="Train"
        )

        ax.plot(
            epochs,
            val_values,
            label="Validation"
        )

        ax.set_title(title)

        ax.legend()


    # 加权正交损失
    axes[1, 1].plot(
        epochs,
        [
            REG_WEIGHT * row["train_reg"]
            for row in history
        ],
        label="Train"
    )

    axes[1, 1].plot(
        epochs,
        [
            REG_WEIGHT * row["val_reg"]
            for row in history
        ],
        label="Validation"
    )

    axes[1, 1].set_title(
        "Weighted Orthogonal Loss"
    )

    axes[1, 1].legend()


    # 学习率变化
    axes[1, 2].plot(
        epochs,
        [row["lr"] for row in history],
        color="red"
    )

    axes[1, 2].set_title("Learning Rate")


    for ax in axes.flat:

        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)


    fig.suptitle(
        f"PointNet V3 - Regularization {REG_WEIGHT}",
        fontsize=18
    )

    plt.tight_layout()

    plt.savefig(
        save_dir / "training_curves.png",
        dpi=200
    )

    plt.close()


def main():

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print("计算设备", DEVICE)

    print("模型 PointNet V3")

    print("正则化系数", REG_WEIGHT)


    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    save_dir = (
        ROOT / "results" /
        f"pointnet_v3_reg{REG_WEIGHT}_{timestamp}"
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


    # 创建完整模型
    model = PointNetV3(
        num_classes=NUM_CLASSES
    ).to(DEVICE)


    print(
        "模型参数数量",
        sum(
            p.numel()
            for p in model.parameters()
        )
    )


    # 优化器
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # 学习率调度器
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=20,
        gamma=0.5
    )


    best_acc = -1.0
    best_epoch = 0

    history = []

    start_time = time.perf_counter()


    with open(
        save_dir / "history.csv",
        "w",
        newline=""
    ) as f:

        fields = [
            "epoch",
            "lr",
            "reg_weight",
            "train_loss",
            "train_cls",
            "train_reg",
            "train_acc",
            "val_loss",
            "val_cls",
            "val_reg",
            "val_acc"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fields
        )

        writer.writeheader()


        for epoch in range(1, NUM_EPOCHS + 1):

            epoch_start = time.perf_counter()

            lr = optimizer.param_groups[0]["lr"]


            print(
                f"\n===== Epoch "
                f"{epoch}/{NUM_EPOCHS} ====="
            )

            print(f"Learning Rate: {lr:.8f}")


            # 训练
            train_result = run_epoch(
                model,
                train_loader,
                optimizer
            )


            # 验证
            val_result = run_epoch(
                model,
                val_loader
            )


            print(
                f"Train | "
                f"Total: {train_result['loss']:.4f} "
                f"Cls: {train_result['cls']:.4f} "
                f"Reg: {train_result['reg']:.4f} "
                f"Acc: {train_result['acc']:.2f}%"
            )

            print(
                f"Val   | "
                f"Total: {val_result['loss']:.4f} "
                f"Cls: {val_result['cls']:.4f} "
                f"Reg: {val_result['reg']:.4f} "
                f"Acc: {val_result['acc']:.2f}%"
            )


            # 保存实验数据
            row = {
                "epoch": epoch,
                "lr": lr,
                "reg_weight": REG_WEIGHT
            }

            for key, value in train_result.items():

                row[f"train_{key}"] = value

            for key, value in val_result.items():

                row[f"val_{key}"] = value


            history.append(row)

            writer.writerow(row)

            f.flush()


            # 保存最佳模型
            if val_result["acc"] > best_acc:

                best_acc = val_result["acc"]

                best_epoch = epoch

                torch.save(
                    model.state_dict(),
                    save_dir / "best.pth"
                )

                print("已保存最佳模型")


            # 更新学习率
            scheduler.step()


            epoch_time = (
                time.perf_counter() - epoch_start
            )

            print(f"本轮耗时 {epoch_time:.2f} 秒")


    # 保存最后一轮模型
    torch.save(
        model.state_dict(),
        save_dir / "last.pth"
    )


    # 保存训练曲线
    plot_history(history, save_dir)


    total_time = time.perf_counter() - start_time


    print("\n===== 训练完成 =====")

    print(f"最佳验证准确率 {best_acc:.2f}%")

    print("最佳 Epoch", best_epoch)

    print(
        f"最终验证准确率 "
        f"{history[-1]['val_acc']:.2f}%"
    )

    print(
        f"最终验证分类损失 "
        f"{history[-1]['val_cls']:.4f}"
    )

    print(
        f"最终验证正交损失 "
        f"{history[-1]['val_reg']:.4f}"
    )

    print(
        f"总训练耗时 {total_time / 60:.2f} 分钟"
    )

    print("实验保存目录", save_dir)


if __name__ == "__main__":
    main()