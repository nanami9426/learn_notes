from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"


# 加载空间查询点
query_data = np.load(
    RESULTS / "chair_udf.npz"
)

query_points = query_data["xyz"]


# 加载定向点云
surface_data = np.load(
    RESULTS / "chair_oriented_points.npz"
)

surface_points = surface_data["points"]

surface_normals = surface_data["normals"]


print("Query points:", query_points.shape)

print("Surface points:", surface_points.shape)

print("Surface normals:", surface_normals.shape)

tree = cKDTree(surface_points)

k = 11

distances, indices = tree.query(
    query_points,
    k=k
)

print("Distances:", distances.shape)

print("Indices:", indices.shape)


neighbor_points = surface_points[indices]

neighbor_normals = surface_normals[indices]

print("Neighbor points:", neighbor_points.shape)

print("Neighbor normals:", neighbor_normals.shape)

vectors = (
    query_points[:, None, :]
    - neighbor_points
)

print("Vectors:", vectors.shape)


dot_products = np.sum(
    vectors * neighbor_normals,
    axis=2
)

print("Dot products:", dot_products.shape)


i = 0

print("Query point:")
print(query_points[i])

print("Nearest point:")
print(neighbor_points[i, 0])

print("Nearest normal:")
print(neighbor_normals[i, 0])

print("11 dot products:")
print(dot_products[i])


# 统计每个查询点获得的外部票数
positive_votes = np.sum(
    dot_products > 0,
    axis=1
)

print("Positive votes:", positive_votes.shape)


outside_mask = positive_votes == 11

inside_mask = positive_votes == 0

valid_mask = outside_mask | inside_mask

invalid_mask = ~valid_mask

print("Total samples:", len(query_points))

print("Outside samples:", outside_mask.sum())

print("Inside samples:", inside_mask.sum())

print("Rejected samples:", invalid_mask.sum())

print("Valid samples:", valid_mask.sum())

print("Valid ratio:", valid_mask.mean())


vote_counts = np.bincount(
    positive_votes,
    minlength=12
)

for i, count in enumerate(vote_counts):

    print(f"{i:2d} positive votes: {count}")


point_distance = distances[:, 0]
plane_distance = np.abs(
    dot_products[:, 0]
)

threshold = np.sqrt(0.005)

point_distance = distances[:, 0]

plane_distance = np.abs(
    dot_products[:, 0]
)

unsigned_distance = np.where(
    point_distance < threshold,
    plane_distance,
    point_distance
)


sdf = np.where(
    outside_mask,
    unsigned_distance,
    -unsigned_distance
)


valid_points = query_points[valid_mask]

valid_sdf = sdf[valid_mask]

print("Valid points:", valid_points.shape)

print("Valid SDF:", valid_sdf.shape)

print("Min SDF:", valid_sdf.min())

print("Max SDF:", valid_sdf.max())


samples = np.column_stack([
    valid_points,
    valid_sdf
]).astype(np.float32)

print("SDF samples:", samples.shape)

print("First 5 samples:")

print(samples[:5])


pos = samples[samples[:, 3] > 0]

neg = samples[samples[:, 3] <= 0]

print("Positive samples:", pos.shape)

print("Negative samples:", neg.shape)

assert np.isfinite(samples).all()

assert len(pos) > 0

assert len(neg) > 0


save_path = RESULTS / "chair_sdf.npz"

np.savez(
    save_path,
    pos=pos,
    neg=neg
)

print("Saved to:", save_path)



fig = plt.figure(figsize=(18, 6))


def plot_cloud(ax, points, color, title):

    ax.scatter(
        points[:, 0],
        -points[:, 2],
        points[:, 1],
        s=0.5,
        c=color,
        alpha=0.5
    )

    ax.set_title(title)

    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(elev=25, azim=45)


# 1. 外部点
ax1 = fig.add_subplot(131, projection="3d")

plot_cloud(
    ax1,
    pos[:, :3],
    "red",
    f"Outside ({len(pos)})"
)


# 2. 内部点
ax2 = fig.add_subplot(132, projection="3d")

plot_cloud(
    ax2,
    neg[:, :3],
    "blue",
    f"Inside ({len(neg)})"
)


# 3. 被丢弃的点
ax3 = fig.add_subplot(133, projection="3d")

plot_cloud(
    ax3,
    query_points[invalid_mask],
    "orange",
    f"Rejected ({invalid_mask.sum()})"
)


plt.tight_layout()

plt.savefig(
    RESULTS / "chair_sdf.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()