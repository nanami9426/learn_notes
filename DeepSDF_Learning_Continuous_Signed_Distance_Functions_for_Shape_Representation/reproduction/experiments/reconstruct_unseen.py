from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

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

RESULTS = ROOT / "results" / "unseen"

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


def split_samples(samples, ratio=0.8):

    indices = torch.randperm(
        len(samples),
        device=device
    )

    n = int(len(samples) * ratio)

    observed = samples[indices[:n]]

    validation = samples[indices[n:]]

    return observed, validation


pos_obs, pos_val = split_samples(pos)

neg_obs, neg_val = split_samples(neg)


validation = torch.cat([
    pos_val,
    neg_val
], dim=0)


print("Observed positive:", pos_obs.shape)

print("Observed negative:", neg_obs.shape)

print("Validation:", validation.shape)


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


    loss = sdf_loss + reg_loss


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

        print(
            f"Step {step:4d} | "
            f"Loss: {sdf_loss.item():.6f} | "
            f"Val MAE: {val_mae:.6f} | "
            f"Val Acc: {val_acc:.2%} | "
            f"Latent Norm: {z_new.norm().item():.4f}"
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


fig = plt.figure(figsize=(18, 6))


# 1. 原始测试椅子
original_v, original_f, _, _ = prepare_mesh(
    test_id
)

ax1 = fig.add_subplot(
    131,
    projection="3d"
)

plot_mesh(
    ax1,
    original_v,
    original_f,
    "Original Unseen Chair",
    "lightgray"
)


# 2. 随机初始化编码的结果
ax2 = fig.add_subplot(
    132,
    projection="3d"
)

try:

    v_init, f_init = reconstruct_mesh(
        model,
        initial_latent,
        points,
        N
    )

    plot_mesh(
        ax2,
        v_init,
        f_init,
        "Before Optimization",
        "darkorange"
    )

    save_obj(
        RESULTS / "initial.obj",
        v_init,
        f_init
    )

except ValueError as error:

    print("Initial reconstruction:", error)

    ax2.set_title("Before Optimization")

    ax2.text2D(
        0.2, 0.5,
        str(error),
        transform=ax2.transAxes
    )

    ax2.set_axis_off()


# 3. 优化后的重建结果
ax3 = fig.add_subplot(
    133,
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
        ax3,
        v_final,
        f_final,
        "After Optimization",
        "steelblue"
    )

    save_obj(
        RESULTS / "reconstructed.obj",
        v_final,
        f_final
    )

except ValueError as error:

    print("Final reconstruction:", error)

    ax3.set_title("After Optimization")

    ax3.text2D(
        0.2, 0.5,
        str(error),
        transform=ax3.transAxes
    )

    ax3.set_axis_off()


plt.tight_layout()

plt.savefig(
    RESULTS / "unseen_reconstruction.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Results saved to:", RESULTS)