import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "modelnet40_ply_hdf5_2048"

file_path = DATA_DIR / "ply_data_train0.h5"

with h5py.File(file_path, "r") as f:
    points = f["data"][0]

print("输入点云维度", points.shape)

# 固定随机种子
rng = np.random.default_rng(42)

def relu(x):
    return np.maximum(0, x)

# 第一层 3 → 64
W1 = rng.standard_normal((3, 64)) * np.sqrt(2 / 3)
b1 = np.zeros(64)

# 第二层 64 → 128
W2 = rng.standard_normal((64, 128)) * np.sqrt(2 / 64)
b2 = np.zeros(128)

# 第三层 128 → 1024
W3 = rng.standard_normal((128, 1024)) * np.sqrt(2 / 128)
b3 = np.zeros(1024)

def shared_mlp(x):

    # 第一层
    x = relu(x @ W1 + b1)
    print("第一层输出", x.shape)

    # 第二层
    x = relu(x @ W2 + b2)
    print("第二层输出", x.shape)

    # 第三层
    x = x @ W3 + b3
    print("第三层输出", x.shape)

    return x


# 提取逐点特征
features = shared_mlp(points)

print("最终特征矩阵", features.shape)

# 最大池化
global_feature = np.max(features, axis=0)

print("\n全局特征维度", global_feature.shape)

print("全局特征的前10个数值")
print(global_feature[:10])

# 获取每个特征通道的最大值索引
max_indices = np.argmax(features, axis=0)

print("\n最大值索引维度", max_indices.shape)

print("前20个特征通道的最大值索引")
print(max_indices[:20])

# 获取去重后的关键点索引
critical_indices = np.unique(max_indices)

# 从原始点云中提取关键点
critical_points = points[critical_indices]

print("\n原始点数量", len(points))
print("关键点数量", len(critical_points))

print("关键点占比",
      round(len(critical_points) / len(points) * 100, 2),
      "%")

print("\n===== 关键点集验证 =====")

# 仅使用关键点重新提取特征
critical_features = shared_mlp(critical_points)

# 最大池化
critical_global = np.max(critical_features, axis=0)

# 比较全局特征
print("全局特征是否一致",
      np.allclose(global_feature, critical_global))

# 计算最大绝对误差
error = np.max(np.abs(global_feature - critical_global))

print("最大绝对误差", error)

print("\n===== 置换不变性验证 =====")

# 打乱点的顺序
indices = rng.permutation(len(points))
shuffled_points = points[indices]

# 重新提取特征
shuffled_features = shared_mlp(shuffled_points)

# 最大池化
shuffled_global = np.max(shuffled_features, axis=0)

print("打乱前后全局特征是否一致",
      np.allclose(global_feature, shuffled_global))

# 创建画布
fig = plt.figure(figsize=(16, 8))

# 左图：原始点云
ax1 = fig.add_subplot(121, projection="3d")

ax1.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=points[:, 1],
    cmap="viridis",
    s=6
)

ax1.set_title(f"Original Points ({len(points)})")

# 右图：关键点
ax2 = fig.add_subplot(122, projection="3d")

# 绘制原始点云作为背景
ax2.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c="gray",
    s=4,
    alpha=0.15
)

# 高亮关键点
ax2.scatter(
    critical_points[:, 0],
    critical_points[:, 1],
    critical_points[:, 2],
    c="red",
    s=25,
    depthshade=False
)

ax2.set_title(f"Critical Points ({len(critical_points)})")

# 统一两个子图的视角和坐标范围
for ax in [ax1, ax2]:

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(
        elev=25,
        azim=45,
        vertical_axis="y"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

plt.tight_layout()

(ROOT / "results").mkdir(exist_ok=True)

plt.savefig(
    ROOT / "results" / "critical_points.png",
    dpi=200,
    bbox_inches="tight"
)

# plt.show()
plt.close(fig)