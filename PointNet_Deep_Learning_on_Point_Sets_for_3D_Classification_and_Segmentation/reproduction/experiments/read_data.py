import h5py
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 数据集目录
DATA_DIR = ROOT / "data" / "modelnet40_ply_hdf5_2048"

# 第一个训练集文件
file_path = DATA_DIR / "ply_data_train0.h5"

with h5py.File(file_path, "r") as f:
    print("文件包含的数据集", list(f.keys()))

    for key in f.keys():
        print(key, f[key].shape, f[key].dtype)

    # 读取第一个物体的点云
    points = f["data"][0]

    # 读取第一个物体的标签
    label = f["label"][0].item()

    # 读取第一个物体的法向量
    normals = f["normal"][0]

    print("\n===== 第一个物体的信息 =====")

    print("点云维度", points.shape)
    print("法向量维度", normals.shape)
    print("类别编号", label)

    print("\n前5个点的坐标")
    print(points[:5])

    print("\n前5个点的法向量")
    print(normals[:5])

    print("\n各坐标轴最大值")
    print(np.max(points, axis=0))

    print("\n各坐标轴最小值")
    print(np.min(points, axis=0))

    print("\n点云中心")
    print(np.mean(points, axis=0))

# 读取所有类别名称
with open(DATA_DIR / "shape_names.txt", "r") as f:
    class_names = [line.strip() for line in f]

# 根据标签获取类别名称
class_name = class_names[label]

print("\n类别总数", len(class_names))
print("全部类别", class_names)
print("当前物体类别", class_name)

# 创建画布
fig = plt.figure(figsize=(8, 8))

# 创建三维坐标系
ax = fig.add_subplot(111, projection="3d")

# 分别提取 XYZ 坐标
x = points[:, 0]
y = points[:, 1]
z = points[:, 2]

# 绘制三维散点图
ax.scatter(
    x,
    y,
    z,
    c=y,
    cmap="viridis",
    s=5
)

# 设置坐标轴名称
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

# 设置坐标轴范围
ax.set_xlim(-1, 1)
ax.set_ylim(-1, 1)
ax.set_zlim(-1, 1)

# 保持三个坐标轴比例一致
ax.set_box_aspect((1, 1, 1))

# 设置观察角度，Y轴朝上
ax.view_init(elev=25, azim=45, vertical_axis="y")

# 设置标题
ax.set_title(f"{class_name} - {len(points)} points")

# 创建结果目录
(ROOT / "results").mkdir(exist_ok=True)

# 保存图片
plt.savefig(
    ROOT / "results" / "first_point_cloud.png",
    dpi=200,
    bbox_inches="tight"
)

# 显示图片
plt.show()


# 计算每个点到原点的欧氏距离
distances = np.linalg.norm(points, axis=1)

print("距离数组的维度", distances.shape)
print("最远距离", np.max(distances))
print("最近距离", np.min(distances))
print("平均距离", np.mean(distances))