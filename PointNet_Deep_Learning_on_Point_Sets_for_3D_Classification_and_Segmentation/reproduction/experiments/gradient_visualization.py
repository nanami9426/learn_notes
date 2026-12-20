import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import torch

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


# 将 NumPy 特征矩阵转换为 PyTorch Tensor
features_tensor = torch.from_numpy(features)

# 开启梯度追踪
features_tensor.requires_grad_(True)

print("\n===== 特征矩阵信息 =====")

print("特征维度", features_tensor.shape)

print("数据类型", features_tensor.dtype)

print("是否需要梯度", features_tensor.requires_grad)

print("是否为叶子节点", features_tensor.is_leaf)

# 最大池化
global_feature, max_indices_torch = torch.max(
    features_tensor,
    dim=0
)

print("\n===== 前向传播 =====")

print("全局特征维度", global_feature.shape)

print("最大值索引维度", max_indices_torch.shape)

# 构造损失函数
loss = global_feature.sum()

print("损失值", loss.item())

# 反向传播
loss.backward()

# 获取梯度矩阵
gradients = features_tensor.grad

print("\n===== 反向传播 =====")

print("梯度矩阵维度", gradients.shape)

print("梯度最大值", gradients.max().item())

print("梯度最小值", gradients.min().item())

print("非零梯度元素数量",
      torch.count_nonzero(gradients).item())

# 统计每个点获得非零梯度的通道数量
gradient_counts = torch.count_nonzero(
    gradients,
    dim=1
)

print("\n每个点的梯度统计维度")
print(gradient_counts.shape)

# 找出至少有一个非零梯度的点
gradient_indices = torch.where(
    gradient_counts > 0
)[0]

# 转换为 NumPy 数组
gradient_indices = gradient_indices.numpy()

# 提取对应的空间点
gradient_points = points[gradient_indices]

print("\n===== 关键点与梯度对比 =====")

print("原始点数量", len(points))

print("关键点数量", len(critical_indices))

print("获得梯度的点数量", len(gradient_indices))

print("没有获得梯度的点数量",
      len(points) - len(gradient_indices))

# 比较两组索引
print("两组点的索引是否完全一致",
      np.array_equal(
          critical_indices,
          gradient_indices
      ))

# 找到被选中次数最多的10个点
top_counts, top_indices = torch.topk(
    gradient_counts,
    k=10
)

print("\n===== 被选中次数最多的10个点 =====")

for rank, (idx, count) in enumerate(
    zip(top_indices, top_counts),
    start=1
):

    print(
        f"排名 {rank:2d} | "
        f"点索引 {idx.item():4d} | "
        f"贡献通道数量 {count.item():3d}"
    )

print("\n总贡献通道数量",
      gradient_counts.sum().item())

print("单个点最多贡献通道数量",
      gradient_counts.max().item())

# 将梯度计数转换为 NumPy 数组
counts = gradient_counts.numpy()

# 创建画布
fig = plt.figure(figsize=(21, 7))

# 第一张图：原始点云
ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c=points[:, 1],
    cmap="viridis",
    s=6
)

ax1.set_title(f"Original Points ({len(points)})")

# 第二张图：前向传播关键点
ax2 = fig.add_subplot(132, projection="3d")

ax2.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c="gray",
    s=4,
    alpha=0.12
)

ax2.scatter(
    critical_points[:, 0],
    critical_points[:, 1],
    critical_points[:, 2],
    c="red",
    s=20,
    depthshade=False
)

ax2.set_title(
    f"Forward Critical Points ({len(critical_points)})"
)

# 第三张图：反向传播梯度分布
ax3 = fig.add_subplot(133, projection="3d")

ax3.scatter(
    points[:, 0],
    points[:, 1],
    points[:, 2],
    c="gray",
    s=4,
    alpha=0.12
)

# 每个关键点贡献的通道数量
active_counts = counts[gradient_indices]

scatter = ax3.scatter(
    gradient_points[:, 0],
    gradient_points[:, 1],
    gradient_points[:, 2],
    c=active_counts,
    cmap="plasma",
    s=10 + active_counts * 3,
    depthshade=False
)

ax3.set_title(
    f"Backward Gradient Points ({len(gradient_points)})"
)

# 添加颜色条
fig.colorbar(
    scatter,
    ax=ax3,
    shrink=0.6,
    label="Number of Selected Channels"
)

# 统一三个子图的显示参数
for ax in [ax1, ax2, ax3]:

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

# 保存图片
(ROOT / "results").mkdir(exist_ok=True)

plt.savefig(
    ROOT / "results" / "gradient_visualization.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)