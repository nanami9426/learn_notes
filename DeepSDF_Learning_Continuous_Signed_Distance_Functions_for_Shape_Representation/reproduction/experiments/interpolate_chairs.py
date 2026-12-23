from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch

from reconstruct_chairs import (
    model,
    latent_codes,
    points,
    N,
    reconstruct_mesh,
    save_obj,
    plot_mesh
)


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results" / "interpolation"

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)


print("Latent shape:", latent_codes.shape)

print("Resolution:", N)


# 计算任意两个形状编码之间的欧氏距离
distance_matrix = torch.cdist(
    latent_codes,
    latent_codes,
    p=2
)

print("Distance matrix shape:", distance_matrix.shape)

print("Distance matrix:")

np.set_printoptions(
    precision=4,
    suppress=True
)

print(distance_matrix.cpu().numpy())


fig, ax = plt.subplots(figsize=(8, 7))

distances = distance_matrix.cpu().numpy()

im = ax.imshow(
    distances,
    cmap="YlOrRd"
)

for i in range(len(distances)):

    for j in range(len(distances)):

        ax.text(
            j,
            i,
            f"{distances[i, j]:.3f}",
            ha="center",
            va="center",
            color=(
                "white"
                if distances[i, j] > 0.42
                else "black"
            )
        )

ax.set_xlabel("Chair ID")

ax.set_ylabel("Chair ID")

ax.set_title("Latent Code Distance Matrix")

fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    RESULTS / "latent_distance.png",
    dpi=150
)

plt.close()


def interpolate(z_a, z_b, alpha):

    z_new = (
        (1 - alpha) * z_a
        + alpha * z_b
    )

    return z_new


z_a = latent_codes[3:4]

z_b = latent_codes[5:6]

z_mid = interpolate(
    z_a,
    z_b,
    alpha=0.5
)

print("z_a:", z_a.shape)
print("z_b:", z_b.shape)
print("z_mid:", z_mid.shape)

print("z_a first 5:", z_a[0, :5])
print("z_b first 5:", z_b[0, :5])
print("z_mid first 5:", z_mid[0, :5])


print(
    "A to B:",
    torch.norm(z_a - z_b).item()
)

print(
    "A to Mid:",
    torch.norm(z_a - z_mid).item()
)

print(
    "Mid to B:",
    torch.norm(z_mid - z_b).item()
)


# 两组插值实验
pairs = [
    (3, 5),
    (1, 6)
]

# 插值系数
alphas = np.linspace(
    0.0,
    1.0,
    5
)

print("Alphas:", alphas)


fig = plt.figure(
    figsize=(22, 10)
)


for row, (id_a, id_b) in enumerate(pairs):

    print("\n" + "=" * 50)

    print(f"Chair {id_a} -> Chair {id_b}")

    # 获得两个端点的编码
    z_a = latent_codes[id_a:id_a+1]

    z_b = latent_codes[id_b:id_b+1]


    # 为每组实验建立单独的目录
    pair_dir = RESULTS / f"{id_a}_to_{id_b}"

    pair_dir.mkdir(
        parents=True,
        exist_ok=True
    )


    for col, alpha in enumerate(alphas):

        print(f"\nAlpha = {alpha:.2f}")


        # 1. 生成新的形状编码
        z_new = interpolate(
            z_a,
            z_b,
            float(alpha)
        )


        # 2. 打印编码信息
        print(
            "Latent norm:",
            torch.norm(z_new).item()
        )


        # 3. 创建绘图区域
        ax = fig.add_subplot(
            len(pairs),
            len(alphas),
            row * len(alphas) + col + 1,
            projection="3d"
        )


        # 4. 使用固定的 Decoder 重建
        try:

            vertices, faces = reconstruct_mesh(
                model,
                z_new,
                points,
                N
            )

        except ValueError as error:

            print("Reconstruction failed:", error)

            ax.set_title(f"Alpha = {alpha:.2f}")

            ax.text2D(
                0.25, 0.5,
                str(error),
                transform=ax.transAxes
            )

            ax.set_axis_off()

            continue


        print("Vertices:", vertices.shape)

        print("Faces:", faces.shape)


        # 5. 保存三维模型
        obj_path = pair_dir / f"alpha_{alpha:.2f}.obj"

        save_obj(
            obj_path,
            vertices,
            faces
        )


        # 6. 设置标题
        if col == 0:

            title = f"Chair {id_a} (0.00)"

        elif col == len(alphas) - 1:

            title = f"Chair {id_b} (1.00)"

        else:

            title = f"Alpha = {alpha:.2f}"


        # 7. 绘制重建形状
        plot_mesh(
            ax,
            vertices,
            faces,
            title,
            "steelblue"
        )


plt.tight_layout()

save_path = RESULTS / "chair_interpolation.png"

plt.savefig(
    save_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nImage saved to:", save_path)