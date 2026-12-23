from pathlib import Path

import json
import numpy as np

from scipy.spatial import cKDTree

from mesh_utils import (
    load_obj,
    generate_camera_positions,
    render_view
)


ROOT = Path(__file__).resolve().parent.parent

DATA_ROOT = Path.home() / "datasets/ShapeNetCore.v2"

DEEPSDF_ROOT = Path.home() / "vv/reference/DeepSDF"

OUTPUT_ROOT = ROOT / "data" / "SdfSamples"

CATEGORY = "03001627"


def load_split(split_name):

    path = (
        DEEPSDF_ROOT
        / "examples"
        / "splits"
        / f"sv2_chairs_{split_name}.json"
    )

    with open(path, "r") as f:

        split = json.load(f)

    return split["ShapeNetV2"][CATEGORY]


train_ids = load_split("train")[:8]

test_ids = load_split("test")[:1]

print("Training chairs:", len(train_ids))
print("Testing chairs:", len(test_ids))

assert set(train_ids).isdisjoint(test_ids)


def prepare_mesh(shape_id):

    obj_path = (
        DATA_ROOT
        / CATEGORY
        / shape_id
        / "models"
        / "model_normalized.obj"
    )

    vertices, faces = load_obj(obj_path)

    vertices = vertices.astype(np.float64)

    # 归一化
    center = (
        vertices.min(axis=0)
        + vertices.max(axis=0)
    ) / 2

    vertices -= center

    max_distance = np.linalg.norm(
        vertices,
        axis=1
    ).max()

    assert max_distance > 0

    vertices /= max_distance * 1.03

    # 去除重复三角面
    _, indices = np.unique(
        np.sort(faces, axis=1),
        axis=0,
        return_index=True
    )

    faces = faces[indices]

    triangles = vertices[faces]

    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]

    cross = np.cross(b - a, c - a)

    lengths = np.linalg.norm(
        cross,
        axis=1
    )

    # 去除退化三角形
    valid = lengths > 1e-12

    faces = faces[valid]

    normals = (
        cross[valid]
        / lengths[valid, None]
    )

    areas = lengths[valid] * 0.5

    return vertices, faces, normals, areas


def sample_query_points(
    vertices,
    faces,
    areas,
    rng
):

    probabilities = areas / areas.sum()

    # 选择18800个表面位置
    indices = rng.choice(
        len(faces),
        size=18800,
        replace=True,
        p=probabilities
    )

    triangles = vertices[faces[indices]]

    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]

    r1 = rng.random((len(a), 1))
    r2 = rng.random((len(a), 1))

    sqrt_r1 = np.sqrt(r1)

    surface = (
        (1 - sqrt_r1) * a
        + sqrt_r1 * (1 - r2) * b
        + sqrt_r1 * r2 * c
    )

    # 较大范围的扰动
    near1 = surface + rng.normal(
        0,
        np.sqrt(0.005),
        size=surface.shape
    )

    # 较小范围的扰动
    near2 = surface + rng.normal(
        0,
        np.sqrt(0.0005),
        size=surface.shape
    )

    # 均匀空间采样
    random_points = rng.uniform(
        -1,
        1,
        size=(2400, 3)
    )

    return np.concatenate(
        [near1, near2, random_points],
        axis=0
    )


def build_oriented_cloud(
    vertices,
    faces,
    normals
):

    positions = generate_camera_positions(
        num_views=12,
        radius=1.1
    )

    all_points = []

    all_normals = []

    for position in positions:

        points, oriented_normals, _ = render_view(
            position,
            vertices,
            faces,
            normals,
            resolution=256
        )

        all_points.append(points)

        all_normals.append(oriented_normals)

    points = np.concatenate(all_points, axis=0)

    normals = np.concatenate(all_normals, axis=0)

    return points, normals


def compute_sdf(
    query_points,
    surface_points,
    surface_normals
):

    tree = cKDTree(surface_points)

    k = 11

    distances, indices = tree.query(
        query_points,
        k=k
    )

    neighbor_points = surface_points[indices]

    neighbor_normals = surface_normals[indices]

    vectors = (
        query_points[:, None, :]
        - neighbor_points
    )

    dot_products = np.sum(
        vectors * neighbor_normals,
        axis=2
    )

    votes = (dot_products > 0).sum(axis=1)

    outside = votes == k

    inside = votes == 0

    valid = outside | inside

    point_distance = distances[:, 0]

    plane_distance = np.abs(
        dot_products[:, 0]
    )

    unsigned_distance = np.where(
        point_distance < np.sqrt(0.005),
        plane_distance,
        point_distance
    )

    sdf = np.where(
        outside,
        unsigned_distance,
        -unsigned_distance
    )

    samples = np.column_stack([
        query_points[valid],
        sdf[valid]
    ]).astype(np.float32)

    pos = samples[samples[:, 3] > 0]

    neg = samples[samples[:, 3] < 0]

    assert np.isfinite(samples).all()

    assert len(pos) > 0
    assert len(neg) > 0

    return pos, neg


def process_shape(shape_id, split_name, seed):

    save_dir = OUTPUT_ROOT / split_name

    save_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = save_dir / f"{shape_id}.npz"

    # 已有结果直接跳过
    if save_path.exists():

        print("Already processed, skipping.")

        return

    rng = np.random.default_rng(seed)

    # 1. 读取 Mesh
    vertices, faces, normals, areas = prepare_mesh(
        shape_id
    )

    print("Vertices:", vertices.shape)
    print("Faces:", faces.shape)

    # 2. 空间采样
    query_points = sample_query_points(
        vertices,
        faces,
        areas,
        rng
    )

    # 3. 构建定向点云
    points, oriented_normals = build_oriented_cloud(
        vertices,
        faces,
        normals
    )

    print("Oriented cloud:", points.shape)

    # 4. 计算 SDF
    pos, neg = compute_sdf(
        query_points,
        points,
        oriented_normals
    )

    print("Positive:", pos.shape)

    print("Negative:", neg.shape)

    valid_ratio = (
        len(pos) + len(neg)
    ) / len(query_points)

    print(f"Valid ratio: {valid_ratio:.2%}")

    # 5. 保存
    np.savez(
        save_path,
        pos=pos,
        neg=neg
    )

    print("Saved:", save_path)


if __name__ == "__main__":

    for split_name, shape_ids in [
        ("train", train_ids),
        ("test", test_ids)
    ]:

        for i, shape_id in enumerate(shape_ids):

            print("\n" + "=" * 60)

            print(
                f"{split_name} "
                f"[{i + 1}/{len(shape_ids)}]"
            )

            print("Shape ID:", shape_id)

            process_shape(
                shape_id,
                split_name,
                seed=42 + i
            )

    print("\nAll shapes processed.")