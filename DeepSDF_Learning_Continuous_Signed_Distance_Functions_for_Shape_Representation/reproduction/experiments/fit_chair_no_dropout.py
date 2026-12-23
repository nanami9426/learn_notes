from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.utils.parametrizations import weight_norm


torch.manual_seed(42)
np.random.seed(42)

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

CHECKPOINTS.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# 加载 SDF 数据
data = np.load(RESULTS / "chair_sdf.npz")

pos = torch.from_numpy(data["pos"]).float().to(device)

neg = torch.from_numpy(data["neg"]).float().to(device)

print("Positive samples:", pos.shape)
print("Negative samples:", neg.shape)

print("First 5 positive samples:")
print(pos[:5])

print("First 5 negative samples:")
print(neg[:5])



class DeepSDFDecoder(nn.Module):

    def __init__(self, latent_dim=256):

        super().__init__()

        input_dim = latent_dim + 3

        self.layers = nn.ModuleList([

            weight_norm(nn.Linear(input_dim, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512 - input_dim)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

            weight_norm(nn.Linear(512, 512)),

        ])

        self.output_layer = nn.Linear(512, 1)

        self.dropout = nn.Dropout(p=0)


    def forward(self, x):

        original_input = x

        for i, layer in enumerate(self.layers):

            # 在第五个隐藏层之前加入跳跃连接
            if i == 4:

                x = torch.cat(
                    [x, original_input],
                    dim=1
                )

            x = layer(x)

            x = F.relu(x)

            x = self.dropout(x)

        x = self.output_layer(x)

        x = torch.tanh(x)

        return x


latent_dim = 256

model = DeepSDFDecoder(
    latent_dim=latent_dim
).to(device)

print(model)

num_parameters = sum(
    p.numel() for p in model.parameters()
)

print("Model parameters:", num_parameters)


# 目前只有一把椅子
latent_codes = nn.Embedding(
    num_embeddings=1,
    embedding_dim=latent_dim,
    max_norm=1.0
).to(device)

nn.init.normal_(
    latent_codes.weight,
    mean=0.0,
    std=1.0 / np.sqrt(latent_dim)
)

print("Latent shape:", latent_codes.weight.shape)


def sample_batch(pos, neg, batch_size):

    half = batch_size // 2

    pos_indices = torch.randint(
        len(pos),
        (half,),
        device=device
    )

    neg_indices = torch.randint(
        len(neg),
        (half,),
        device=device
    )

    samples = torch.cat([
        pos[pos_indices],
        neg[neg_indices]
    ], dim=0)

    xyz = samples[:, :3]

    sdf = samples[:, 3:4]

    return xyz, sdf


batch_size = 2048

xyz, sdf_gt = sample_batch(
    pos,
    neg,
    batch_size
)

shape_ids = torch.zeros(
    batch_size,
    dtype=torch.long,
    device=device
)

z = latent_codes(shape_ids)

inputs = torch.cat([z, xyz], dim=1)

pred_sdf = model(inputs)


print("XYZ:", xyz.shape)
print("Ground truth:", sdf_gt.shape)
print("Shape IDs:", shape_ids.shape)
print("Latent codes:", z.shape)
print("Network input:", inputs.shape)
print("Network output:", pred_sdf.shape)




def sdf_loss(pred, target, delta=0.1):

    pred = torch.clamp(
        pred,
        -delta,
        delta
    )

    target = torch.clamp(
        target,
        -delta,
        delta
    )

    return F.l1_loss(pred, target)


optimizer = torch.optim.Adam([

    {
        "params": model.parameters(),
        "lr": 0.0005
    },

    {
        "params": latent_codes.parameters(),
        "lr": 0.001
    }

])

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=1500,
    gamma=0.5
)

num_steps = 3000

model.train()

for step in range(1, num_steps + 1):

    # 1. 采样空间点和对应的真实 SDF
    xyz, sdf_gt = sample_batch(
        pos,
        neg,
        batch_size
    )

    # 2. 获取这把椅子的 latent code
    z = latent_codes(shape_ids)

    # 3. 拼接形状编码和空间坐标
    inputs = torch.cat([z, xyz], dim=1)

    # 4. 预测 SDF
    pred_sdf = model(inputs)

    # 5. 计算截断 L1 损失
    reconstruction_loss = sdf_loss(
        pred_sdf,
        sdf_gt
    )

    # 6. Latent Code 正则化
    reg_loss = (
        1e-4
        * min(1.0, step / 100)
        * torch.norm(z, dim=1).mean()
    )

    # 7. 总损失
    loss = reconstruction_loss + reg_loss

    # 8. 反向传播
    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    scheduler.step()

    # 9. 打印训练情况
    if step == 1 or step % 250 == 0:

        with torch.no_grad():

            sign_accuracy = (
                (pred_sdf > 0) == (sdf_gt > 0)
            ).float().mean()

        print(
            f"Step {step:5d} | "
            f"SDF Loss: {reconstruction_loss.item():.6f} | "
            f"Reg: {reg_loss.item():.6f} | "
            f"Sign Acc: {sign_accuracy.item():.2%}"
        )


model.eval()

with torch.no_grad():

    all_samples = torch.cat([pos, neg], dim=0)

    predictions = []

    for batch in all_samples.split(4096):

        xyz = batch[:, :3]

        ids = torch.zeros(
            len(xyz),
            dtype=torch.long,
            device=device
        )

        z = latent_codes(ids)

        inputs = torch.cat([z, xyz], dim=1)

        pred = model(inputs)

        predictions.append(pred)

    pred = torch.cat(predictions, dim=0)

    target = all_samples[:, 3:4]

    final_loss = sdf_loss(pred, target)

    sign_accuracy = (
        (pred > 0) == (target > 0)
    ).float().mean()

    outside_acc = (pred[:len(pos)] > 0).float().mean()

    inside_acc = (pred[len(pos):] < 0).float().mean()

    print("Final clamped MAE:", final_loss.item())
    print("Sign accuracy:", sign_accuracy.item())
    print("Outside accuracy:", outside_acc.item())
    print("Inside accuracy:", inside_acc.item())
    # 选取椅背中部区域
    xyz_all = all_samples[:, :3]

    back_mask = (
        (xyz_all[:, 1] > 0.15)
        &
        (xyz_all[:, 1] < 0.60)
    )

    back_pred = pred[back_mask]

    back_target = target[back_mask]

    # 选取椅背内部样本
    inside_mask = back_target < 0

    # 选取椅背外部样本
    outside_mask = back_target > 0

    back_inside_acc = (
        back_pred[inside_mask] < 0
    ).float().mean()

    back_outside_acc = (
        back_pred[outside_mask] > 0
    ).float().mean()

    back_mae = sdf_loss(
        back_pred,
        back_target
    )

    print("Back samples:", len(back_target))

    print("Back SDF MAE:", back_mae.item())

    print(
        "Back inside accuracy:",
        back_inside_acc.item()
    )

    print(
        "Back outside accuracy:",
        back_outside_acc.item()
    )


save_path = CHECKPOINTS / "chair_no_dropout.pth"

torch.save({

    "model": model.state_dict(),

    "latent_codes": latent_codes.state_dict(),

    "latent_dim": latent_dim,

    "steps": num_steps

}, save_path)

print("Model saved to:", save_path)