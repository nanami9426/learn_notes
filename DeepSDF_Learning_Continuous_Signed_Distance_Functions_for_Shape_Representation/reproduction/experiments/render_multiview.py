from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from skimage.draw import polygon


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"

data = np.load(RESULTS / "chair_mesh.npz")

vertices = data["vertices"].astype(np.float64)

faces = data["faces"]

triangles = vertices[faces]

print("Vertices:", vertices.shape)
print("Faces:", faces.shape)
print("Triangles:", triangles.shape)


A = triangles[:, 0, :]
B = triangles[:, 1, :]
C = triangles[:, 2, :]

normals = np.cross(B - A, C - A)

length = np.linalg.norm(
    normals,
    axis=1,
    keepdims=True
)

normals /= np.maximum(length, 1e-12)


camera_position = np.array([0.0, 0.0, 1.1])

view_direction = np.array([0.0, 0.0, 1.0])

resolution = 256

"""
             相机位于 Z 正方向

                  Camera
                    │
                    ↓
                 ●  A    z=0.8
                    │
                 ●  B    z=0.5
                    │
                 ●  C    z=0.2

    深度缓冲 Z-buffer
        如果三个点投影到同一个像素，那么相机只能看到 A
        因此我们只需要保留 Z 值最大的点
"""



def render_front(vertices, faces, normals, resolution=256):

    depth = np.full(
        (resolution, resolution),
        -np.inf
    )

    face_map = np.full(
        (resolution, resolution),
        -1,
        dtype=np.int32
    )

    scale = (resolution - 1) / 2

    triangles = vertices[faces]

    for i, triangle in enumerate(triangles):

        normal = normals[i]

        # 跳过与视线接近平行的三角面
        if abs(normal[2]) < 0.001:
            continue

        # 将 [-1, 1] 映射到像素坐标
        px = (triangle[:, 0] + 1) * scale
        py = (triangle[:, 1] + 1) * scale

        # 找到三角形覆盖的所有像素
        rows, cols = polygon(
            py,
            px,
            shape=depth.shape
        )

        # 恢复像素对应的空间 x、y 坐标
        x = cols / scale - 1
        y = rows / scale - 1

        # 根据三角形所在平面的方程计算 z
        a = triangle[0]

        z = (
            np.dot(normal, a)
            - normal[0] * x
            - normal[1] * y
        ) / normal[2]

        # 保留最靠近相机的表面
        visible = z > depth[rows, cols]

        r = rows[visible]
        c = cols[visible]

        depth[r, c] = z[visible]

        face_map[r, c] = i

    return depth, face_map


def generate_camera_positions(
    num_views=100,
    radius=1.1
):

    positions = []

    offset = 2.0 / num_views

    increment = np.pi * (3.0 - np.sqrt(5.0))

    for i in range(num_views):

        y = i * offset - 1 + offset / 2

        r = np.sqrt(1 - y * y)

        phi = (i + 1) * increment

        x = np.cos(phi) * r

        z = np.sin(phi) * r

        positions.append([x, y, z])

    return np.array(positions) * radius


camera_positions = generate_camera_positions(
    num_views=100,
    radius=1.1
)

print("Camera positions:", camera_positions.shape)

print(camera_positions[:5])

fig = plt.figure(figsize=(8, 8))

ax = fig.add_subplot(projection="3d")

# 绘制 Mesh 顶点，采用 Y 轴向上的显示方式
ax.scatter(
    vertices[:, 0],
    -vertices[:, 2],
    vertices[:, 1],
    s=1,
    color="steelblue",
    alpha=0.4
)

# 绘制相机位置
ax.scatter(
    camera_positions[:, 0],
    -camera_positions[:, 2],
    camera_positions[:, 1],
    color="red",
    s=25
)

# 绘制朝向原点的观察方向
p = camera_positions

ax.quiver(
    p[:, 0],
    -p[:, 2],
    p[:, 1],
    -p[:, 0],
    p[:, 2],
    -p[:, 1],
    length=0.12,
    normalize=True,
    color="red"
)

ax.set_box_aspect((1, 1, 1))

ax.set_title("Camera Positions")

plt.tight_layout()

plt.savefig(
    RESULTS / "camera_positions.png",
    dpi=150
)

plt.close()


def camera_rotation(camera_position):

    # 局部 Z 轴，指向相机
    z_axis = camera_position / np.linalg.norm(
        camera_position
    )

    # 世界坐标系向上方向
    up = np.array([0.0, 1.0, 0.0])

    # 避免两个向量平行
    if abs(np.dot(up, z_axis)) > 0.999:
        up = np.array([0.0, 0.0, 1.0])

    # 叉积计算局部 X 轴
    x_axis = np.cross(up, z_axis)

    x_axis /= np.linalg.norm(x_axis)

    # 计算局部 Y 轴
    y_axis = np.cross(z_axis, x_axis)

    # 构建旋转矩阵
    R = np.column_stack([
        x_axis,
        y_axis,
        z_axis
    ])

    return R


R = camera_rotation(camera_positions[0])

print("Rotation matrix:")
print(R)

print("R.T @ R:")
print(R.T @ R)

assert np.allclose(
    R.T @ R,
    np.eye(3)
)

assert np.allclose(
    vertices @ R @ R.T,
    vertices
)

def render_view(
    camera_position,
    vertices,
    faces,
    normals,
    resolution=256
):

    # 1. 构造旋转矩阵
    R = camera_rotation(camera_position)

    # 2. 将顶点和法向量旋转到相机朝向坐标系
    vertices_cam = vertices @ R

    normals_cam = normals @ R

    # 3. 复用之前实现的正交投影渲染器
    depth, face_map = render_front(
        vertices_cam,
        faces,
        normals_cam,
        resolution
    )

    # 4. 获取有效像素
    rows, cols = np.where(face_map >= 0)

    scale = (resolution - 1) / 2

    # 5. 恢复可见点坐标
    x = cols / scale - 1
    y = rows / scale - 1
    z = depth[rows, cols]

    points_cam = np.column_stack([x, y, z])

    # 6. 获得可见三角面的法向量
    visible_faces = face_map[rows, cols]

    visible_normals_cam = normals_cam[
        visible_faces
    ].copy()

    # 7. 朝向相机修正法向量
    flip = visible_normals_cam[:, 2] < 0

    visible_normals_cam[flip] *= -1

    # 8. 将可见点和法向量恢复到世界坐标系
    points_world = points_cam @ R.T

    normals_world = visible_normals_cam @ R.T

    # 9. 验证世界坐标系下的法向方向
    view = camera_position / np.linalg.norm(
        camera_position
    )

    assert np.all(normals_world @ view > 0)

    # 10. 获取用于可视化的实际深度
    depth_image = np.full_like(depth, np.nan)

    depth_image[rows, cols] = (
        np.linalg.norm(camera_position) - z
    )

    return points_world, normals_world, depth_image


num_views = 12

resolution = 256

camera_positions = generate_camera_positions(
    num_views=num_views,
    radius=1.1
)

all_points = []
all_normals = []
depth_images = []

for i, position in enumerate(camera_positions):

    points, oriented_normals, depth_image = render_view(
        position,
        vertices,
        faces,
        normals,
        resolution
    )

    all_points.append(points)

    all_normals.append(oriented_normals)

    depth_images.append(depth_image)

    print(
        f"View {i + 1}/{num_views} | "
        f"Visible points: {len(points)}"
    )


all_points = np.concatenate(
    all_points,
    axis=0
)

all_normals = np.concatenate(
    all_normals,
    axis=0
)

print("All points:", all_points.shape)

print("All normals:", all_normals.shape)


normal_lengths = np.linalg.norm(
    all_normals,
    axis=1
)

print("Min normal length:", normal_lengths.min())

print("Max normal length:", normal_lengths.max())

assert np.allclose(normal_lengths, 1.0)


fig, axes = plt.subplots(
    3, 4,
    figsize=(16, 12)
)

for i, ax in enumerate(axes.flat):

    ax.imshow(
        depth_images[i],
        cmap="viridis",
        origin="lower",
        vmin=0.1,
        vmax=2.1
    )

    ax.set_title(f"View {i + 1}")

    ax.axis("off")

plt.tight_layout()

plt.savefig(
    RESULTS / "multiview_depth.png",
    dpi=150
)

plt.close()


fig = plt.figure(figsize=(14, 6))

# 抽取部分点进行显示，减少绘图开销
rng = np.random.default_rng(42)

indices = rng.choice(
    len(all_points),
    size=min(30000, len(all_points)),
    replace=False
)

P = all_points[indices]

N = all_normals[indices]

# 1. 多视角合并点云
ax1 = fig.add_subplot(121, projection="3d")

ax1.scatter(
    P[:, 0],
    -P[:, 2],
    P[:, 1],
    s=0.3,
    color="steelblue"
)

ax1.set_title("Merged Surface Points")


# 2. 根据法向量颜色显示
ax2 = fig.add_subplot(122, projection="3d")

colors = np.clip(
    (N + 1) / 2,
    0,
    1
)

ax2.scatter(
    P[:, 0],
    -P[:, 2],
    P[:, 1],
    c=colors,
    s=0.5
)

ax2.set_title("Oriented Surface Points")


for ax in [ax1, ax2]:

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=45)


plt.tight_layout()

plt.savefig(
    RESULTS / "oriented_point_cloud.png",
    dpi=150
)

plt.close()


np.savez(
    RESULTS / "chair_oriented_points.npz",
    points=all_points.astype(np.float32),
    normals=all_normals.astype(np.float32)
)

print("Oriented point cloud saved.")