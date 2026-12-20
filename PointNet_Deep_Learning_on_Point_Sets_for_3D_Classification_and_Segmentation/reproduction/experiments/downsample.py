import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 数据集目录
DATA_DIR = ROOT / "data" / "modelnet40_ply_hdf5_2048"

# 读取第一个训练集文件
file_path = DATA_DIR / "ply_data_train0.h5"

with h5py.File(file_path, "r") as f:
    points = f["data"][0]
    label = f["label"][0].item()

print("原始点云维度", points.shape)

# 创建随机数生成器
rng = np.random.default_rng(42)

# 随机打乱所有点的索引
indices = rng.permutation(len(points))

# 选取不同数量的点
points_1024 = points[indices[:1024]]
points_512 = points[indices[:512]]
points_128 = points[indices[:128]]

print("降采样后维度", points_1024.shape)
print("降采样后维度", points_512.shape)
print("降采样后维度", points_128.shape)

# 将四种点云放入列表
point_clouds = [
    points,
    points_1024,
    points_512,
    points_128
]

# 创建画布
fig = plt.figure(figsize=(12, 12))

# 获取原始点云的高度范围
y_min = points[:, 1].min()
y_max = points[:, 1].max()

# 遍历四种点云
for i, cloud in enumerate(point_clouds):

    # 创建2行2列的三维子图
    ax = fig.add_subplot(2, 2, i + 1, projection="3d")

    x = cloud[:, 0]
    y = cloud[:, 1]
    z = cloud[:, 2]

    ax.scatter(
        x,
        y,
        z,
        c=y,
        cmap="viridis",
        vmin=y_min,
        vmax=y_max,
        s=8
    )

    # 保持相同的坐标范围
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    # 保持相同的观察角度
    ax.view_init(
        elev=25,
        azim=45,
        vertical_axis="y"
    )

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    ax.set_title(f"{len(cloud)} Points", fontsize=16)

plt.tight_layout()

# 保存图片
(ROOT / "results").mkdir(exist_ok=True)

plt.savefig(
    ROOT / "results" / "downsample.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()