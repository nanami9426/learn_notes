from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import torch

from skimage.measure import marching_cubes

from decoder import DeepSDFDecoder

from prepare_chairs import prepare_mesh


ROOT = Path(__file__).resolve().parent.parent

CHECKPOINTS = ROOT / "checkpoints"

RESULTS = ROOT / "results" / "chairs"

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


checkpoint = torch.load(
    CHECKPOINTS / "deepsdf_8chairs.pth",
    map_location="cpu",
    weights_only=True
)


latent_dim = checkpoint["latent_dim"]

shape_ids = checkpoint["shape_ids"]

latent_codes = checkpoint["latent_codes"]["weight"].to(device)


model = DeepSDFDecoder(
    latent_dim=latent_dim
).to(device)

model.load_state_dict(
    checkpoint["model"]
)

model.eval()


print("Training epochs:", checkpoint["epochs"])

print("Latent shape:", latent_codes.shape)

print("Number of chairs:", len(shape_ids))

assert len(shape_ids) == len(latent_codes)

N = 128

axis = torch.linspace(
    -1.0,
    1.0,
    N,
    device=device
)

points = torch.cartesian_prod(
    axis,
    axis,
    axis
)

print("Grid points:", points.shape)

@torch.no_grad()
def reconstruct_mesh(
    model,
    latent,
    points,
    resolution,
    batch_size=16384
):

    predictions = []

    for xyz in points.split(batch_size):

        z = latent.expand(
            len(xyz),
            -1
        )

        inputs = torch.cat(
            [z, xyz],
            dim=1
        )

        pred_sdf = model(inputs)

        predictions.append(
            pred_sdf.cpu()
        )


    sdf = torch.cat(
        predictions,
        dim=0
    )

    volume = sdf.reshape(
        resolution,
        resolution,
        resolution
    ).numpy()


    print(
        f"SDF range: "
        f"[{volume.min():.6f}, "
        f"{volume.max():.6f}]"
    )


    if not np.isfinite(volume).all():
        raise ValueError("Invalid SDF values")

    if not volume.min() < 0 < volume.max():
        raise ValueError("No zero level surface")


    step = 2.0 / (resolution - 1)

    vertices, faces, _, _ = marching_cubes(
        volume,
        level=0.0,
        spacing=(step, step, step),
        gradient_direction="ascent"
    )

    vertices -= 1.0

    return vertices, faces


def save_obj(path, vertices, faces):

    with open(path, "w") as f:

        for v in vertices:

            f.write(
                f"v {v[0]} {v[1]} {v[2]}\n"
            )

        for face in faces:

            f.write(
                f"f {face[0] + 1} "
                f"{face[1] + 1} "
                f"{face[2] + 1}\n"
            )


def plot_mesh(
    ax,
    vertices,
    faces,
    title,
    color
):

    ax.plot_trisurf(
        vertices[:, 0],
        -vertices[:, 2],
        vertices[:, 1],
        triangles=faces,
        color=color,
        linewidth=0,
        antialiased=True,
        shade=True
    )

    ax.set_xlim(-1, 1)

    ax.set_ylim(-1, 1)

    ax.set_zlim(-1, 1)

    ax.set_box_aspect((1, 1, 1))

    ax.view_init(
        elev=25,
        azim=45
    )

    ax.set_title(
        title,
        fontsize=12
    )

    ax.set_axis_off()


if __name__ == "__main__":

    fig = plt.figure(
        figsize=(18, 16)
    )

    for i, shape_id in enumerate(shape_ids):

        print("\n" + "=" * 50)

        print(f"Reconstructing chair {i}")

        print("Shape ID:", shape_id)


        # 1. 取出第 i 把椅子的编码
        latent = latent_codes[i:i+1]

        print("Latent shape:", latent.shape)


        # 2. 从编码重建椅子
        vertices, faces = reconstruct_mesh(
            model,
            latent,
            points,
            N
        )

        print("Vertices:", vertices.shape)

        print("Faces:", faces.shape)


        # 3. 保存重建的 OBJ
        obj_path = RESULTS / f"chair_{i}_{N}.obj"

        save_obj(
            obj_path,
            vertices,
            faces
        )


        # 4. 读取原始 Mesh，仅用于对比
        original_v, original_f, _, _ = prepare_mesh(
            shape_id
        )


        # 5. 绘制原始模型
        ax1 = fig.add_subplot(
            4, 4,
            2 * i + 1,
            projection="3d"
        )

        plot_mesh(
            ax1,
            original_v,
            original_f,
            f"Original {i}",
            "lightgray"
        )


        # 6. 绘制重建模型
        ax2 = fig.add_subplot(
            4, 4,
            2 * i + 2,
            projection="3d"
        )

        plot_mesh(
            ax2,
            vertices,
            faces,
            f"DeepSDF {i}",
            "steelblue"
        )


    plt.tight_layout()

    image_path = RESULTS / "all_chairs.png"

    plt.savefig(
        image_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nImage saved to:", image_path)