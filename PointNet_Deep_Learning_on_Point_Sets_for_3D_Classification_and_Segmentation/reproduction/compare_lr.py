import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


ROOT = Path(__file__).resolve().parent

RESULT_DIR = ROOT / "results"


# 三组实验目录
experiments = {
    "Fixed": "lr_fixed_20261219_203830",
    "StepLR": "lr_step_20261219_205851",
    "Cosine": "lr_cosine_20261219_214650"
}

colors = {
    "Fixed": "tab:blue",
    "StepLR": "tab:orange",
    "Cosine": "tab:green"
}


fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 10)
)


for name, folder in experiments.items():

    # 读取训练日志
    history = np.genfromtxt(
        RESULT_DIR / folder / "history.csv",
        delimiter=",",
        names=True
    )

    epochs = history["epoch"]

    lr = history["lr"]

    train_loss = history["train_loss"]
    train_acc = history["train_acc"]

    val_loss = history["val_loss"]
    val_acc = history["val_acc"]

    color = colors[name]

    # 学习率
    axes[0, 0].plot(
        epochs, lr,
        label=name,
        color=color
    )

    # 训练损失
    axes[0, 1].plot(
        epochs, train_loss,
        label=name,
        color=color
    )

    # 验证损失
    axes[0, 2].plot(
        epochs, val_loss,
        label=name,
        color=color
    )

    # 训练准确率
    axes[1, 0].plot(
        epochs, train_acc,
        label=name,
        color=color
    )

    # 验证准确率
    axes[1, 1].plot(
        epochs, val_acc,
        label=name,
        color=color
    )

    # 训练与验证准确率差距
    gap = train_acc - val_acc

    axes[1, 2].plot(
        epochs, gap,
        label=name,
        color=color
    )

    # 找到最佳验证准确率
    best_idx = np.argmax(val_acc)

    axes[1, 1].scatter(
        epochs[best_idx],
        val_acc[best_idx],
        color=color,
        s=80,
        marker="*",
        zorder=5
    )

    # 打印统计结果
    print(f"\n===== {name} =====")

    print(
        f"最佳验证准确率 "
        f"{val_acc[best_idx]:.2f}%"
    )

    print(
        f"最佳 Epoch "
        f"{int(epochs[best_idx])}"
    )

    print(
        f"最低验证损失 "
        f"{val_loss.min():.4f}"
    )

    print(
        f"最终训练准确率 "
        f"{train_acc[-1]:.2f}%"
    )

    print(
        f"最终验证准确率 "
        f"{val_acc[-1]:.2f}%"
    )

    print(
        f"最后10轮平均验证准确率 "
        f"{val_acc[-10:].mean():.2f}%"
    )

    print(
        f"最后10轮验证准确率标准差 "
        f"{val_acc[-10:].std():.4f}"
    )


titles = [
    "Learning Rate",
    "Training Loss",
    "Validation Loss",
    "Training Accuracy (%)",
    "Validation Accuracy (%)",
    "Train - Validation Accuracy (pp)"
]


for ax, title in zip(axes.flat, titles):

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.grid(alpha=0.3)
    ax.legend()


fig.suptitle(
    "PointNet Learning Rate Scheduler Comparison",
    fontsize=16
)

plt.tight_layout()


save_path = RESULT_DIR / "lr_comparison.png"

plt.savefig(
    save_path,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("\n对比图已保存")
print(save_path)