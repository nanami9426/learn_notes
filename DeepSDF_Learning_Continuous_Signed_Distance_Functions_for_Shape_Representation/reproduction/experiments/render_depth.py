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


depth, face_map = render_front(
    vertices,
    faces,
    normals,
    resolution
)

print("Depth shape:", depth.shape)
print("Face map shape:", face_map.shape)


rows, cols = np.where(face_map >= 0)

scale = (resolution - 1) / 2

x = cols / scale - 1
y = rows / scale - 1
z = depth[rows, cols]

visible_points = np.column_stack([x, y, z])

print("Visible points:", visible_points.shape)


visible_faces = face_map[rows, cols]

visible_normals = normals[visible_faces].copy()

# 法向量与朝向相机的方向做点积
dot = visible_normals @ view_direction

# 找到背向相机的法向量
flip = dot < 0

print("Flipped normals:", flip.sum())

# 翻转方向
visible_normals[flip] *= -1

# 检查修正后的方向
assert np.all(
    visible_normals @ view_direction > 0
)


fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

# 1. 物体轮廓
mask = face_map >= 0

axes[0].imshow(
    mask,
    cmap="gray",
    origin="lower"
)

axes[0].set_title("Silhouette")


# 2. 深度图
depth_image = np.full_like(depth, np.nan)

depth_image[mask] = 1.1 - depth[mask]

im = axes[1].imshow(
    depth_image,
    cmap="viridis",
    origin="lower"
)

axes[1].set_title("Depth Map")

fig.colorbar(im, ax=axes[1], shrink=0.7)


# 3. 法向量图
normal_image = np.zeros(
    (resolution, resolution, 3)
)

# 将 [-1, 1] 映射到 RGB 的 [0, 1]
normal_image[rows, cols] = (
    visible_normals + 1
) / 2

axes[2].imshow(
    normal_image,
    origin="lower"
)

axes[2].set_title("Normal Map")


for ax in axes:
    ax.axis("off")

plt.tight_layout()

save_path = RESULTS / "chair_depth_normal.png"

plt.savefig(
    save_path,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Image saved to:", save_path)