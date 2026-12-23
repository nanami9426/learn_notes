from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from mesh_utils import render_view, camera_rotation
import torch
import torch.nn as nn
import torch.nn.functional as F

from reconstruct_chairs import (
    model,
    latent_codes,
    shape_ids,
    points,
    N,
    reconstruct_mesh,
    save_obj,
    plot_mesh
)

from prepare_chairs import prepare_mesh


torch.manual_seed(42)

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "data" / "SdfSamples" / "test"

RESULTS = ROOT / "results" / "completion_free"

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)

device = next(model.parameters()).device


# 加载测试椅子
test_file = sorted(
    TEST_DIR.glob("*.npz")
)[0]

test_id = test_file.stem

print("Test shape ID:", test_id)

# 确认没有参加之前的训练
assert test_id not in shape_ids


with np.load(test_file) as data:

    pos = torch.from_numpy(
        data["pos"]
    ).float().to(device)

    neg = torch.from_numpy(
        data["neg"]
    ).float().to(device)


print("Positive:", pos.shape)

print("Negative:", neg.shape)

# 加载原始测试椅子
vertices, faces, normals, areas = prepare_mesh(
    test_id
)


# 相机位于椅子前方偏上
camera_position = np.array([
    0.5,
    0.4,
    -1.1
])


# 从单个方向观察椅子
surface, surface_normals, depth_image = render_view(
    camera_position,
    vertices,
    faces,
    normals,
    resolution=256
)

# 转换为 PyTorch Tensor
surface = torch.from_numpy(
    surface
).float().to(device)

surface_normals = torch.from_numpy(
    surface_normals
).float().to(device)


# 沿法向量采样
eta = 0.01


outside = surface + eta * surface_normals

inside = surface - eta * surface_normals


# 构造对应的 SDF 标签
positive = torch.full(
    (len(surface), 1),
    eta,
    device=device
)

negative = torch.full(
    (len(surface), 1),
    -eta,
    device=device
)


# 拼接为 [N, 4]
pos_obs = torch.cat(
    [outside, positive],
    dim=1
)

neg_obs = torch.cat(
    [inside, negative],
    dim=1
)


print("Observed positive:", pos_obs.shape)

print("Observed negative:", neg_obs.shape)


# 完整 SDF 仅用于评价
all_samples = torch.cat(
    [pos, neg],
    dim=0
)

xyz_all = all_samples[:, :3].cpu().numpy()


# 将查询点转换到相机坐标系
R = camera_rotation(camera_position)

xyz_cam = xyz_all @ R


resolution = depth_image.shape[0]

scale = (resolution - 1) / 2


# 投影到像素坐标
cols = np.rint(
    (xyz_cam[:, 0] + 1) * scale
).astype(int)

rows = np.rint(
    (xyz_cam[:, 1] + 1) * scale
).astype(int)


# 判断是否在图像内
in_image = (
    (cols >= 0)
    & (cols < resolution)
    & (rows >= 0)
    & (rows < resolution)
)


# 获取对应像素的可见表面深度
visible_depth = np.full(
    len(xyz_cam),
    np.nan
)

visible_depth[in_image] = depth_image[
    rows[in_image],
    cols[in_image]
]


# 查询点距离相机的深度
query_depth = (
    np.linalg.norm(camera_position)
    - xyz_cam[:, 2]
)


# 处于第一层可见表面后方至少0.03
hidden_mask = (
    np.isfinite(visible_depth)
    & (query_depth > visible_depth + 0.03)
)


hidden_mask = torch.from_numpy(
    hidden_mask
).to(device)


# 被遮挡区域，用于验证
validation = all_samples[hidden_mask]

assert len(validation) > 0


print("Complete samples:", len(all_samples))

print("Hidden samples:", len(validation))

print("Hidden positive:", (validation[:, 3] > 0).sum().item())

print("Hidden negative:", (validation[:, 3] < 0).sum().item())

print("Visible surface:", surface.shape)

print("Visible normals:", surface_normals.shape)

print("Depth image:", depth_image.shape)


# 相机观察方向的反方向，即朝向相机
view_direction = torch.tensor(
    camera_position / np.linalg.norm(camera_position),
    dtype=torch.float32,
    device=device
)

print("View direction:", view_direction)


# 每个可见表面点的深度
surface_depth = (
    float(np.linalg.norm(camera_position))
    - surface @ view_direction
)

print("Surface depth:", surface_depth.shape)


# 独立随机数生成器，避免影响原来的采样顺序
free_generator = torch.Generator(
    device=device
)

free_generator.manual_seed(123)


def sample_free_space(num_points):

    # 随机选择可见表面点
    indices = torch.randint(
        len(surface),
        (num_points,),
        device=device,
        generator=free_generator
    )

    selected_points = surface[indices]

    depths = surface_depth[indices, None]

    # 限制采样距离，主要关注物体附近
    max_distance = torch.clamp(
        depths,
        max=0.3
    )

    # 在距离表面0.01～0.3的范围内采样
    t = torch.rand(
        num_points,
        1,
        device=device,
        generator=free_generator
    )

    distances = eta + t * (max_distance - eta)

    # 沿着朝向相机的方向采样
    free_points = (
        selected_points
        + distances * view_direction
    )

    return free_points


model.eval()

for param in model.parameters():

    param.requires_grad_(False)


trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    "Trainable decoder parameters:",
    trainable_parameters
)


latent_dim = latent_codes.shape[1]

z_new = nn.Parameter(
    torch.randn(
        1,
        latent_dim,
        device=device
    ) * 0.01
)


print("New latent shape:", z_new.shape)

print("Initial latent norm:", z_new.norm().item())

print("Initial latent values:")

print(z_new[0, :10])


optimizer = torch.optim.Adam(
    [z_new],
    lr=0.005
)


@torch.no_grad()
def evaluate_latent(model, latent, samples):

    predictions = []

    for batch in samples.split(4096):

        xyz = batch[:, :3]

        z = latent.expand(len(xyz), -1)

        inputs = torch.cat([z, xyz], dim=1)

        pred = model(inputs)

        predictions.append(pred)


    pred = torch.cat(predictions, dim=0)

    target = samples[:, 3:4]


    mae = F.l1_loss(
        pred.clamp(-0.1, 0.1),
        target.clamp(-0.1, 0.1)
    )

    accuracy = (
        (pred > 0) == (target > 0)
    ).float().mean()


    return mae.item(), accuracy.item()


initial_mae, initial_acc = evaluate_latent(
    model,
    z_new,
    validation
)

print("Initial validation MAE:", initial_mae)

print("Initial validation accuracy:", initial_acc)


# 保存优化前的编码
initial_latent = z_new.detach().clone()


num_steps = 800

num_samples = 8000

half = num_samples // 2

delta = 0.1


scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=400,
    gamma=0.1
)


loss_history = []

validation_history = []

validation_steps = []


for step in range(1, num_steps + 1):

    # 1. 随机采样观测数据
    pos_idx = torch.randint(
        len(pos_obs),
        (half,),
        device=device
    )

    neg_idx = torch.randint(
        len(neg_obs),
        (half,),
        device=device
    )

    samples = torch.cat([
        pos_obs[pos_idx],
        neg_obs[neg_idx]
    ], dim=0)


    xyz = samples[:, :3]

    sdf_gt = samples[:, 3:4]


    # 2. 展开新编码
    z = z_new.expand(
        len(xyz),
        -1
    )


    # 3. 拼接输入
    inputs = torch.cat(
        [z, xyz],
        dim=1
    )


    # 4. 使用冻结的 Decoder 预测
    pred_sdf = model(inputs)


    # 5. 截断 L1 损失
    sdf_loss = F.l1_loss(
        pred_sdf.clamp(-delta, delta),
        sdf_gt.clamp(-delta, delta)
    )


    # 6. 编码正则化
    reg_loss = 1e-4 * torch.mean(
        z_new.pow(2)
    )


    # 额外采样4000个自由空间点
    free_xyz = sample_free_space(4000)

    # 使用同一个待优化编码
    free_z = z_new.expand(
        len(free_xyz),
        -1
    )

    free_inputs = torch.cat(
        [free_z, free_xyz],
        dim=1
    )

    # 预测自由空间点的 SDF
    pred_free = model(free_inputs)

    # 对错误的负值进行惩罚
    free_loss = F.relu(-pred_free).mean()

    # 自由空间损失权重
    lambda_free = 1.0

    # 总损失
    loss = (
        sdf_loss
        + lambda_free * free_loss
        + reg_loss
    )


    # 7. 只更新新编码
    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    scheduler.step()


    loss_history.append(sdf_loss.item())


    if step == 1 or step % 50 == 0:

        val_mae, val_acc = evaluate_latent(
            model,
            z_new,
            validation
        )

        validation_history.append(val_mae)

        validation_steps.append(step)

        with torch.no_grad():

            free_error = (
                pred_free < 0
            ).float().mean()

        print(
            f"Step {step:4d} | "
            f"SDF: {sdf_loss.item():.6f} | "
            f"Free: {free_loss.item():.6f} | "
            f"Free Error: {free_error.item():.2%} | "
            f"Val MAE: {val_mae:.6f} | "
            f"Val Acc: {val_acc:.2%} | "
            f"Norm: {z_new.norm().item():.4f}"
        )


final_mae, final_acc = evaluate_latent(
    model,
    z_new,
    validation
)

print("\nOptimization finished.")

print("Initial MAE:", initial_mae)
print("Final MAE:", final_mae)

print("Initial accuracy:", initial_acc)
print("Final accuracy:", final_acc)


torch.save(
    {
        "shape_id": test_id,
        "initial_latent": initial_latent.cpu(),
        "optimized_latent": z_new.detach().cpu()
    },
    RESULTS / "unseen_latent.pth"
)


# 绘制优化曲线
fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    range(1, num_steps + 1),
    loss_history,
    label="Observed SDF Loss",
    alpha=0.7
)

ax.plot(
    validation_steps,
    validation_history,
    "o-",
    label="Validation MAE"
)

ax.set_xlabel("Optimization Step")

ax.set_ylabel("Clamped SDF MAE")

ax.set_title("Unseen Shape Latent Optimization")

ax.legend()

ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS / "optimization_loss.png",
    dpi=150
)

plt.close()

fig = plt.figure(figsize=(22, 6))


# 1. 原始完整椅子
ax1 = fig.add_subplot(
    141,
    projection="3d"
)

plot_mesh(
    ax1,
    vertices,
    faces,
    "Ground Truth",
    "lightgray"
)


# 2. 单视角深度图
ax2 = fig.add_subplot(142)

ax2.imshow(
    depth_image,
    cmap="viridis",
    origin="lower"
)

ax2.set_title("Single-view Depth")

ax2.set_axis_off()


# 3. 实际可观测的点云
ax3 = fig.add_subplot(
    143,
    projection="3d"
)

visible_points = surface.cpu().numpy()

ax3.scatter(
    visible_points[:, 0],
    -visible_points[:, 2],
    visible_points[:, 1],
    s=0.5,
    c="darkorange"
)

ax3.set_xlim(-1, 1)

ax3.set_ylim(-1, 1)

ax3.set_zlim(-1, 1)

ax3.set_box_aspect((1, 1, 1))

ax3.view_init(elev=25, azim=45)

ax3.set_title("Partial Observation")

ax3.set_axis_off()


# 4. 补全后的椅子
ax4 = fig.add_subplot(
    144,
    projection="3d"
)

try:

    v_final, f_final = reconstruct_mesh(
        model,
        z_new.detach(),
        points,
        N
    )

    plot_mesh(
        ax4,
        v_final,
        f_final,
        "DeepSDF Completion",
        "steelblue"
    )

    save_obj(
        RESULTS / "completed_chair.obj",
        v_final,
        f_final
    )

except ValueError as error:

    print("Completion failed:", error)

    ax4.set_axis_off()


plt.tight_layout()

plt.savefig(
    RESULTS / "chair_completion.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()


print("Results saved to:", RESULTS)


# 加载之前的补全编码
previous = torch.load(
    ROOT / "results" / "completion" / "unseen_latent.pth",
    map_location=device,
    weights_only=True
)

assert previous["shape_id"] == test_id

z_previous = previous["optimized_latent"]


# 两个编码共用相同的自由空间测试点
free_test = sample_free_space(20000)


@torch.no_grad()
def evaluate_free_space(latent, free_points):

    predictions = []

    for xyz in free_points.split(4096):

        z = latent.expand(len(xyz), -1)

        inputs = torch.cat(
            [z, xyz],
            dim=1
        )

        pred = model(inputs)

        predictions.append(pred)

    pred = torch.cat(predictions, dim=0)

    free_error = (pred < 0).float().mean()

    free_loss = F.relu(-pred).mean()

    return free_error.item(), free_loss.item()


print("\n========== Comparison ==========")

for name, latent in [
    ("Without Free Loss", z_previous),
    ("With Free Loss", z_new.detach())
]:

    error, free_mae = evaluate_free_space(
        latent,
        free_test
    )

    hidden_mae, hidden_acc = evaluate_latent(
        model,
        latent,
        validation
    )

    print("\n", name)

    print(f"Free Error: {error:.2%}")

    print(f"Free Loss: {free_mae:.6f}")

    print(f"Hidden MAE: {hidden_mae:.6f}")

    print(f"Hidden Accuracy: {hidden_acc:.2%}")

    print(f"Latent Norm: {latent.norm().item():.4f}")