from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"

surface_points = np.load(
    RESULTS / "chair_surface_points.npy"
)

print("Surface points:", surface_points.shape)

print("Min:", surface_points.min(axis=0))
print("Max:", surface_points.max(axis=0))



rng = np.random.default_rng(42)

num_samples = 40000

# 94% 近表面采样
num_near = int(num_samples * 0.94)

# 6% 均匀空间采样
num_random = num_samples - num_near

# 选择 18800 个表面点
indices = rng.choice(
    len(surface_points),
    size=num_near // 2,
    replace=False
)

base_points = surface_points[indices]

print("Base points:", base_points.shape)

# 第一种高斯扰动
noise1 = rng.normal(
    loc=0,
    scale=np.sqrt(0.005),
    size=base_points.shape
)

near_points1 = base_points + noise1


# 第二种高斯扰动
noise2 = rng.normal(
    loc=0,
    scale=np.sqrt(0.0005),
    size=base_points.shape
)

near_points2 = base_points + noise2

random_points = rng.uniform(
    low=-1.0,
    high=1.0,
    size=(num_random, 3)
)

query_points = np.concatenate(
    [
        near_points1,
        near_points2,
        random_points
    ],
    axis=0
)

print("Near points 1:", near_points1.shape)
print("Near points 2:", near_points2.shape)
print("Random points:", random_points.shape)
print("Query points:", query_points.shape)


tree = cKDTree(surface_points)
distances, nearest_indices = tree.query(
    query_points,
    k=1
)
# Distances： 每个查询点到最近表面采样点的距离
print("Distances:", distances.shape)
# Nearest indices: 最近表面采样点在原始点云中的索引
print("Nearest indices:", nearest_indices.shape)

nearest_points = surface_points[nearest_indices]

print("Nearest points:", nearest_points.shape)


i = 0

print("Query point:", query_points[i])

print("Nearest point:", nearest_points[i])

print("Distance:", distances[i])

manual_distance = np.linalg.norm(
    query_points[i] - nearest_points[i]
)

print("Manual distance:", manual_distance)


manual_distances = np.linalg.norm(
    query_points - nearest_points,
    axis=1
)

assert np.allclose(
    distances,
    manual_distances
)

print(30 * "=")

# 官方代码在判断 SDF 符号时，会查找最近的 11 个表面参考点
# 真实 Mesh 的某一个表面点可能存在法向量错误，通过多个邻居共同判断，可以减少错误标签。

distances_11, indices_11 = tree.query(
    query_points,
    k=11
)

print("11 distances:", distances_11.shape)
print("11 indices:", indices_11.shape)

neighbors = surface_points[indices_11]

print("Neighbors:", neighbors.shape)

# 可视化
fig = plt.figure(figsize=(18, 10))


def display_coords(points):

    return np.column_stack([
        points[:, 0],
        -points[:, 2],
        points[:, 1]
    ])


def plot_points(ax, points, title, color):

    p = display_coords(points)

    ax.scatter(
        p[:, 0],
        p[:, 1],
        p[:, 2],
        s=0.4,
        c=color,
        alpha=0.5
    )

    ax.set_title(title)


# 1. 原始表面点
ax1 = fig.add_subplot(231, projection="3d")

plot_points(
    ax1,
    surface_points,
    "Surface Points",
    "steelblue"
)


# 2. 较小范围高斯扰动
ax2 = fig.add_subplot(232, projection="3d")

plot_points(
    ax2,
    near_points2,
    "Small Gaussian Noise",
    "green"
)


# 3. 较大范围高斯扰动
ax3 = fig.add_subplot(233, projection="3d")

plot_points(
    ax3,
    near_points1,
    "Large Gaussian Noise",
    "orange"
)


# 4. 全空间随机采样
ax4 = fig.add_subplot(234, projection="3d")

plot_points(
    ax4,
    random_points,
    "Uniform Random Points",
    "purple"
)


# 5. 所有查询点
ax5 = fig.add_subplot(235, projection="3d")

plot_points(
    ax5,
    query_points,
    "All Query Points",
    "steelblue"
)


# 6. 根据 UDF 值着色
ax6 = fig.add_subplot(236, projection="3d")

p = display_coords(query_points)

scatter = ax6.scatter(
    p[:, 0],
    p[:, 1],
    p[:, 2],
    c=distances,
    cmap="turbo",
    s=0.5,
    vmin=0,
    vmax=0.2
)

ax6.set_title("Unsigned Distance Field")

fig.colorbar(
    scatter,
    ax=ax6,
    shrink=0.6,
    label="Distance"
)


# 统一视角
for ax in [ax1, ax2, ax3, ax4, ax5, ax6]:

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=45)


plt.tight_layout()

save_path = RESULTS / "chair_udf.png"

plt.savefig(
    save_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Image saved to:", save_path)

print("Min UDF:", distances.min())
print("Max UDF:", distances.max())
print("Mean UDF:", distances.mean())

print(
    "Points with UDF < 0.01:",
    np.sum(distances < 0.01)
)

print(
    "Points with UDF < 0.1:",
    np.sum(distances < 0.1)
)

np.savez(
    RESULTS / "chair_udf.npz",
    xyz=query_points.astype(np.float32),
    udf=distances.astype(np.float32)
)