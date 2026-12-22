from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

def sphere_sdf(x, y, z, r=1.0):
    return np.sqrt(x**2 + y**2 + z**2) - r


if __name__ == "__main__":

    # 1. 生成空间采样点
    x = np.linspace(-1.5, 1.5, 301)
    y = np.linspace(-1.5, 1.5, 301)

    X, Y = np.meshgrid(x, y)

    # 2. 设置球体参数
    Z = 0.6
    radius = 1

    # 3. 计算 SDF
    sdf = sphere_sdf(X, Y, Z, radius)

    print("X shape:", X.shape)
    print("Y shape:", Y.shape)
    print("SDF shape:", sdf.shape)
    print("SDF min:", sdf.min())
    print("SDF max:", sdf.max())

    # 4. 可视化距离场
    plt.figure(figsize=(8, 7))

    plt.contourf(
        X, Y, sdf,
        levels=100,
        cmap="RdBu_r",
        vmin=-1.2,
        vmax=1.2
    )

    plt.colorbar(label="Signed Distance")

    # 5. 提取零水平集
    if sdf.min() < 0 < sdf.max():
        plt.contour(
            X, Y, sdf,
            levels=[0],
            colors="black",
            linewidths=2
        )

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title(f"Sphere SDF (Z={Z}, Radius={radius})")
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "sphere_sdf.png", dpi=150)
    plt.close()