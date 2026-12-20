import h5py
import numpy as np
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 数据集目录
DATA_DIR = ROOT / "data" / "modelnet40_ply_hdf5_2048"

file_path = DATA_DIR / "ply_data_train0.h5"

# 读取点云
with h5py.File(file_path, "r") as f:
    points = f["data"][0]

# 随机打乱点的顺序
rng = np.random.default_rng(42)

indices = rng.permutation(len(points))

shuffled_points = points[indices]

print("原始点云维度", points.shape)
print("打乱后点云维度", shuffled_points.shape)

print("\n原始点云的前5个点")
print(points[:5])

print("\n打乱后的前5个点")
print(shuffled_points[:5])

print("\n两个数组是否完全相同")
print(np.array_equal(points, shuffled_points))

# 对原始点云进行最大池化
max_original = np.max(points, axis=0)

# 对打乱后的点云进行最大池化
max_shuffled = np.max(shuffled_points, axis=0)

print("\n===== 最大池化实验 =====")

print("原始点云最大池化结果")
print(max_original)

print("打乱后最大池化结果")
print(max_shuffled)

print("最大池化结果是否相同")
print(np.array_equal(max_original, max_shuffled))

print("\n===== 不同聚合方法对比 =====")

# 最大值
print("Max Pooling:",
      np.allclose(
          np.max(points, axis=0),
          np.max(shuffled_points, axis=0)
      ))

# 最小值
print("Min Pooling:",
      np.allclose(
          np.min(points, axis=0),
          np.min(shuffled_points, axis=0)
      ))

# 平均值，使用双精度减少浮点累加误差
print("Average Pooling:",
      np.allclose(
          np.mean(points, axis=0, dtype=np.float64),
          np.mean(shuffled_points, axis=0, dtype=np.float64)
      ))

# 求和
print("Sum Pooling:",
      np.allclose(
          np.sum(points, axis=0, dtype=np.float64),
          np.sum(shuffled_points, axis=0, dtype=np.float64)
      ))

# 直接取第一个点
print("First Point:",
      np.allclose(
          points[0],
          shuffled_points[0]
      ))

# 直接展平
print("Flatten:",
      np.allclose(
          points.flatten(),
          shuffled_points.flatten()
      ))


# 找到每个坐标轴最大值对应的点索引
max_indices = np.argmax(points, axis=0)

print("\n最大值对应的点索引")
print(max_indices)

# 去除重复索引
critical_indices = np.unique(max_indices)

# 提取关键点
critical_points = points[critical_indices]

print("\n关键点坐标")
print(critical_points)

print("\n关键点数量")
print(len(critical_points))

# 仅使用关键点进行最大池化
max_critical = np.max(critical_points, axis=0)

print("\n原始点云池化结果")
print(max_original)

print("\n仅使用关键点的池化结果")
print(max_critical)

print("\n结果是否一致")
print(np.array_equal(max_original, max_critical))