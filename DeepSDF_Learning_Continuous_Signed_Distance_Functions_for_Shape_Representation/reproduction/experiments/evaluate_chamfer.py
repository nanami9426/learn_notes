"""比较同一把测试椅子的重建和单视角补全结果，使用双向平方 Chamfer Distance。"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

from mesh_utils import load_obj
from prepare_chairs import prepare_mesh


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUTPUT = RESULTS / "evaluation"
NUM_SAMPLES = 30_000
GT_SEED, PRED_SEED = 42, 100

EXPERIMENTS = {
    "Reconstruction": RESULTS / "unseen" / "reconstructed.obj",
    "Completion": RESULTS / "completion" / "completed_chair.obj",
    "Completion + Free": RESULTS / "completion_free" / "completed_chair.obj",
}


def sample_surface(vertices, faces, num_samples=NUM_SAMPLES, seed=GT_SEED):
    """先按面积选择三角面，再用重心坐标在面内均匀采样。"""
    rng = np.random.default_rng(seed)
    triangles = vertices.astype(np.float64, copy=False)[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    areas = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    total = areas.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Mesh has no finite, positive surface area")

    indices = rng.choice(len(faces), size=num_samples, p=areas / total)
    a, b, c = triangles[indices].transpose(1, 0, 2)
    u = np.sqrt(rng.random((num_samples, 1)))
    v = rng.random((num_samples, 1))
    return (1 - u) * a + u * (1 - v) * b + u * v * c


def chamfer_distance(gt_points, pred_points):
    """返回总 CD、两个方向的均方距离和用于绘图的逐点欧氏距离。"""
    gt_distances, _ = cKDTree(pred_points).query(gt_points)
    pred_distances, _ = cKDTree(gt_points).query(pred_points)

    # 与 DeepSDF 的 chamfer.py 一致，两项分别取均值后直接相加。
    gt_to_pred = np.mean(gt_distances ** 2)
    pred_to_gt = np.mean(pred_distances ** 2)
    cd = gt_to_pred + pred_to_gt
    return cd, gt_to_pred, pred_to_gt, gt_distances, pred_distances


def plot_errors(gt_points, results):
    """上排显示真实表面到预测的距离，下排反向，六张图共用色标。"""
    fig = plt.figure(figsize=(13, 9))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.88, bottom=0.13,
                        wspace=0.02, hspace=0.08)
    fig.text(0.035, 0.945, "Where do the surfaces differ?", fontsize=19,
             weight="bold", color="#18344b")
    fig.text(0.05, 0.70, "GT → prediction", rotation=90, ha="center", va="center")
    fig.text(0.05, 0.31, "Prediction → GT", rotation=90, ha="center", va="center")

    for col, (name, result) in enumerate(results.items()):
        pairs = [(gt_points, result["gt_distances"]),
                 (result["points"], result["pred_distances"])]
        for row, (points, distances) in enumerate(pairs):
            ax = fig.add_subplot(2, 3, row * 3 + col + 1, projection="3d",
                                 proj_type="ortho")
            # 与重建图使用同样的 Y 轴向上显示方式。仅绘图时限制色标。
            scatter = ax.scatter(
                points[:, 0], -points[:, 2], points[:, 1], c=distances,
                cmap="turbo", vmin=0, vmax=0.15, s=2, linewidths=0, depthshade=False
            )
            ax.set(xlim=(-1, 1), ylim=(-1, 1), zlim=(-1, 1))
            ax.set_box_aspect((1, 1, 1), zoom=1.55)
            ax.view_init(elev=25, azim=45)
            ax.set_axis_off()
            if row == 0:
                ax.set_title(name, fontsize=13, weight="bold", color="#18344b")

    bar = fig.colorbar(scatter, cax=fig.add_axes([0.26, 0.075, 0.53, 0.016]),
                       orientation="horizontal", extend="max")
    bar.set_label("Distance to nearest sample on the other surface (normalized units)")
    fig.savefig(OUTPUT / "chamfer_error.png", dpi=150)
    plt.close(fig)


def plot_comparison(results):
    names = list(results)
    gt = np.array([r["gt_to_pred"] for r in results.values()]) * 1000
    pred = np.array([r["pred_to_gt"] for r in results.values()]) * 1000
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 4.3), layout="constrained")
    left = ax.barh(y, gt, height=0.54, color="#206288", label="GT → prediction")
    right = ax.barh(y, pred, left=gt, height=0.54, color="#efab53", label="Prediction → GT")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, (gt + pred).max() * 1.15)
    for bars, color in [(left, "white"), (right, "#392209")]:
        ax.bar_label(bars, label_type="center", fmt="%.2f", color=color, weight="bold")
    ax.bar_label(right, labels=[f"{cd:.3f}" for cd in gt + pred],
                 padding=7, weight="bold", color="#18344b")
    ax.set_title("Chamfer distance × 1,000   /   lower is better", loc="left",
                 pad=14, fontsize=15, weight="bold", color="#18344b")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=2, frameon=False)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e2e8ec")
    fig.savefig(OUTPUT / "chamfer_comparison.png", dpi=150)
    plt.close(fig)


def main():
    test_files = sorted((ROOT / "data" / "SdfSamples" / "test").glob("*.npz"))
    if len(test_files) != 1:
        raise ValueError("Expected one test chair for the three saved OBJ files")
    shape_id = test_files[0].stem
    print(f"Test chair: {shape_id} | Samples per surface: {NUM_SAMPLES}")

    # 三个输出都已在同一坐标系。只对原始 ShapeNet 模型做训练时的归一化。
    vertices, faces, _, _ = prepare_mesh(shape_id)
    gt = sample_surface(vertices, faces)
    self_cd = chamfer_distance(gt, gt)[0]
    np.testing.assert_allclose(self_cd, 0, atol=1e-12)
    another_gt = sample_surface(vertices, faces, seed=PRED_SEED)
    print(f"Self CD: {self_cd:.8f}")
    print(f"Same mesh, independent samples: {chamfer_distance(gt, another_gt)[0]:.8f}")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = {}
    rows = []
    print(f"{'Method':<21} {'GT -> Pred':>12} {'Pred -> GT':>12} {'CD':>12} {'CD x 1000':>11}")
    for name, path in EXPERIMENTS.items():
        vertices, faces = load_obj(path)
        pred = sample_surface(vertices, faces, seed=PRED_SEED)
        cd, forward, backward, d_gt, d_pred = chamfer_distance(gt, pred)
        print(f"{name:<21} {forward:12.8f} {backward:12.8f} {cd:12.8f} {cd * 1000:11.4f}")
        results[name] = dict(points=pred, gt_distances=d_gt, pred_distances=d_pred,
                             gt_to_pred=forward, pred_to_gt=backward)
        rows.append([shape_id, name, NUM_SAMPLES, GT_SEED, PRED_SEED,
                     forward, backward, cd, cd * 1000])

    with (OUTPUT / "chamfer.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["shape_id", "method", "samples_per_surface", "gt_seed",
                         "pred_seed", "gt_to_pred", "pred_to_gt", "cd", "cd_x1000"])
        writer.writerows(rows)

    plot_comparison(results)
    plot_errors(gt, results)
    print("Saved to:", OUTPUT)


if __name__ == "__main__":
    main()
