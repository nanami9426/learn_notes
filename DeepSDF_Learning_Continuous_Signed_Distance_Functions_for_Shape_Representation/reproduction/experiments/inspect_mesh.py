from pathlib import Path
import json

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path.home() / "datasets/ShapeNetCore.v2"

DEEPSDF_ROOT = Path.home() / "vv/reference/DeepSDF"

SPLIT_FILE = (
    DEEPSDF_ROOT
    / "examples/splits/sv2_chairs_train.json"
)

with open(SPLIT_FILE, "r") as f:
    split = json.load(f)

chair_ids = split["ShapeNetV2"]["03001627"]

print("Training shapes:", len(chair_ids))

# 选择训练集第一把椅子
shape_id = chair_ids[0]

print("Shape ID:", shape_id)

obj_path = (
    DATA_ROOT
    / "03001627"
    / shape_id
    / "models"
    / "model_normalized.obj"
)

print("OBJ path:", obj_path)
print("Exists:", obj_path.exists())

def load_obj(path):

    vertices = []
    faces = []

    with open(path, "r") as f:

        for line in f:

            # 读取顶点
            if line.startswith("v "):

                parts = line.split()

                vertex = [
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3])
                ]

                vertices.append(vertex)

            # 读取三角面
            elif line.startswith("f "):

                parts = line.split()[1:]

                indices = []

                for part in parts:

                    vertex_id = int(part.split("/")[0])

                    # OBJ 从 1 开始编号
                    # Python 从 0 开始编号
                    indices.append(vertex_id - 1)

                if len(indices) == 3:
                    faces.append(indices)

    vertices = np.array(vertices, dtype=np.float32)

    faces = np.array(faces, dtype=np.int64)

    return vertices, faces

vertices, faces = load_obj(obj_path)

print("Vertices shape:", vertices.shape)
print("Faces shape:", faces.shape)

print("First 5 vertices:")
print(vertices[:5])

print("First 5 faces:")
print(faces[:5])

print(faces[0])
triangle = vertices[faces[0]]

print(triangle)

print(triangle.shape)

triangles = vertices[faces]

print(triangles.shape)

v_min = vertices.min(axis=0)

v_max = vertices.max(axis=0)

center = (v_min + v_max) / 2

print("Min:", v_min)
print("Max:", v_max)
print("Center:", center)

vertices = vertices - center

distances = np.linalg.norm(vertices, axis=1)

max_distance = distances.max()

vertices = vertices / (max_distance * 1.03)

print(
    "Normalized max distance:",
    np.linalg.norm(vertices, axis=1).max()
)

triangles = vertices[faces]

A = triangles[:, 0, :]
B = triangles[:, 1, :]
C = triangles[:, 2, :]

edge1 = B - A
edge2 = C - A

normals = np.cross(edge1, edge2)

length = np.linalg.norm(
    normals,
    axis=1,
    keepdims=True
)

normals = normals / np.maximum(length, 1e-12)

# 三角形的中心
face_centers = triangles.mean(axis=1)

print("Normals shape:", normals.shape)

print("Face centers shape:", face_centers.shape)


fig = plt.figure(figsize=(18, 6))

# ShapeNet 使用 Y 轴向上
# 转换为 Matplotlib 中 Z 轴向上的显示方式
def display_coords(points):
    return np.column_stack([
        points[:, 0],
        -points[:, 2],
        points[:, 1]
    ])


V = display_coords(vertices)
C = display_coords(face_centers)
N = display_coords(normals)


# 1. 顶点点云
ax1 = fig.add_subplot(131, projection="3d")

ax1.scatter(
    V[:, 0],
    V[:, 1],
    V[:, 2],
    s=1,
    c="steelblue"
)

ax1.set_title("Vertices")


# 2. 三角网格
ax2 = fig.add_subplot(132, projection="3d")

ax2.plot_trisurf(
    V[:, 0],
    V[:, 1],
    V[:, 2],
    triangles=faces,
    color="steelblue",
    edgecolor="black",
    linewidth=0.05
)

ax2.set_title("Triangle Mesh")


# 3. 表面法向量
ax3 = fig.add_subplot(133, projection="3d")

ax3.scatter(
    V[:, 0],
    V[:, 1],
    V[:, 2],
    s=0.5,
    c="gray",
    alpha=0.3
)

# 随机选择 300 个三角面展示法向量
rng = np.random.default_rng(42)

indices = rng.choice(
    len(faces),
    size=min(300, len(faces)),
    replace=False
)

ax3.quiver(
    C[indices, 0],
    C[indices, 1],
    C[indices, 2],
    N[indices, 0],
    N[indices, 1],
    N[indices, 2],
    length=0.08,
    color="red",
    linewidth=0.6
)

ax3.set_title("Face Normals")


for ax in [ax1, ax2, ax3]:

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=45)


plt.tight_layout()

output_dir = ROOT / "results"

output_dir.mkdir(exist_ok=True)

save_path = output_dir / "chair_mesh.png"

plt.savefig(save_path, dpi=150)

plt.close()

print("Image saved to:", save_path)


sorted_faces = np.sort(faces, axis=1)

unique_faces = np.unique(
    sorted_faces,
    axis=0
)

print("Original faces:", len(faces))

print("Unique faces:", len(unique_faces))

print(
    "Duplicate faces:",
    len(faces) - len(unique_faces)
)