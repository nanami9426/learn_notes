from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader

from decoder import DeepSDFDecoder
from sdf_dataset import SDFDataset


torch.manual_seed(42)
np.random.seed(42)


ROOT = Path(__file__).resolve().parent.parent

TRAIN_DIR = ROOT / "data" / "SdfSamples" / "train"

CHECKPOINTS = ROOT / "checkpoints"

CHECKPOINTS.mkdir(
    parents=True,
    exist_ok=True
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)


# 训练参数
latent_dim = 256

scenes_per_batch = 4

samples_per_shape = 1024

num_epochs = 3000

delta = 0.1


# 创建数据集
dataset = SDFDataset(
    TRAIN_DIR,
    samples_per_shape=samples_per_shape
)

print("Number of shapes:", len(dataset))

for i, shape_id in enumerate(dataset.shape_ids):

    print(i, shape_id)


# 创建 DataLoader
loader = DataLoader(
    dataset,
    batch_size=scenes_per_batch,
    shuffle=True,
    num_workers=0
)

print("Batches per epoch:", len(loader))


shape_indices, xyz, sdf_gt = next(iter(loader))

print("Shape indices:", shape_indices)

print("XYZ shape:", xyz.shape)

print("SDF shape:", sdf_gt.shape)


model = DeepSDFDecoder(
    latent_dim=latent_dim
).to(device)


latent_codes = nn.Embedding(
    num_embeddings=len(dataset),
    embedding_dim=latent_dim,
    max_norm=1.0
).to(device)


nn.init.normal_(
    latent_codes.weight,
    mean=0.0,
    std=1.0 / np.sqrt(latent_dim)
)


print("Latent shape:", latent_codes.weight.shape)

print(
    "Decoder parameters:",
    sum(p.numel() for p in model.parameters())
)

print(
    "Latent parameters:",
    latent_codes.weight.numel()
)

shape_indices = shape_indices.to(device)

xyz = xyz.to(device)

sdf_gt = sdf_gt.to(device)


# 获取4把椅子的形状编码
z = latent_codes(shape_indices)

print("Latent before expand:", z.shape)


# 给每个空间点分配对应的形状编码
z_expanded = z.unsqueeze(1).expand(
    -1,
    samples_per_shape,
    -1
)

print("Latent after expand:", z_expanded.shape)


# 拼接形状编码与空间坐标
inputs = torch.cat(
    [z_expanded, xyz],
    dim=2
)

print("Inputs before reshape:", inputs.shape)


# 展平前两个维度
inputs = inputs.reshape(
    -1,
    latent_dim + 3
)

sdf_gt = sdf_gt.reshape(-1, 1)


print("Network inputs:", inputs.shape)

print("Ground truth:", sdf_gt.shape)


with torch.no_grad():

    pred_sdf = model(inputs)

print("Predicted SDF:", pred_sdf.shape)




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
    step_size=1000,
    gamma=0.5
)



model.train()

for epoch in range(1, num_epochs + 1):

    epoch_loss = 0.0

    epoch_acc = 0.0

    for shape_indices, xyz, sdf_gt in loader:

        shape_indices = shape_indices.to(device)

        xyz = xyz.to(device)

        sdf_gt = sdf_gt.to(device)


        # 1. 获取形状编码
        z = latent_codes(shape_indices)


        # 2. 为每个空间点分配形状编码
        z_expanded = z.unsqueeze(1).expand(
            -1,
            xyz.shape[1],
            -1
        )


        # 3. 拼接网络输入
        inputs = torch.cat(
            [z_expanded, xyz],
            dim=2
        )

        inputs = inputs.reshape(
            -1,
            latent_dim + 3
        )

        sdf_gt = sdf_gt.reshape(-1, 1)


        # 4. 前向传播
        pred_sdf = model(inputs)


        # 5. 截断 L1 损失
        sdf_loss = F.l1_loss(
            pred_sdf.clamp(-delta, delta),
            sdf_gt.clamp(-delta, delta)
        )


        # 6. 形状编码正则化
        reg_loss = (
            1e-4
            * min(1.0, epoch / 100)
            * torch.norm(z, dim=1).mean()
        )


        # 7. 总损失
        loss = sdf_loss + reg_loss


        # 8. 反向传播
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()


        # 9. 统计指标
        with torch.no_grad():

            sign_acc = (
                (pred_sdf > 0) == (sdf_gt > 0)
            ).float().mean()

        epoch_loss += sdf_loss.item()

        epoch_acc += sign_acc.item()


    scheduler.step()


    if epoch == 1 or epoch % 100 == 0:

        mean_loss = epoch_loss / len(loader)

        mean_acc = epoch_acc / len(loader)

        latent_norm = torch.norm(
            latent_codes.weight,
            dim=1
        ).mean().item()

        print(
            f"Epoch {epoch:4d} | "
            f"SDF Loss: {mean_loss:.6f} | "
            f"Sign Acc: {mean_acc:.2%} | "
            f"Latent Norm: {latent_norm:.4f}"
        )


model.eval()

print("\nEvaluation:")

with torch.no_grad():

    for i in range(len(dataset)):

        pos, neg = dataset.samples[i]

        samples = torch.cat(
            [pos, neg],
            dim=0
        )

        predictions = []

        for batch in samples.split(4096):

            xyz = batch[:, :3].to(device)

            ids = torch.full(
                (len(xyz),),
                i,
                dtype=torch.long,
                device=device
            )

            z = latent_codes(ids)

            inputs = torch.cat(
                [z, xyz],
                dim=1
            )

            pred = model(inputs)

            predictions.append(pred.cpu())


        pred = torch.cat(predictions, dim=0)

        target = samples[:, 3:4]


        mae = F.l1_loss(
            pred.clamp(-delta, delta),
            target.clamp(-delta, delta)
        )


        sign_acc = (
            (pred > 0) == (target > 0)
        ).float().mean()


        inside_acc = (
            pred[len(pos):] < 0
        ).float().mean()


        outside_acc = (
            pred[:len(pos)] > 0
        ).float().mean()


        print(
            f"Chair {i} | "
            f"MAE: {mae.item():.6f} | "
            f"Acc: {sign_acc.item():.2%} | "
            f"Inside: {inside_acc.item():.2%} | "
            f"Outside: {outside_acc.item():.2%}"
        )


save_path = CHECKPOINTS / "deepsdf_8chairs.pth"

torch.save({

    "model": model.state_dict(),

    "latent_codes": latent_codes.state_dict(),

    "latent_dim": latent_dim,

    "shape_ids": dataset.shape_ids,

    "epochs": num_epochs,

    "optimizer": optimizer.state_dict(),

    "scheduler": scheduler.state_dict()

}, save_path)

print("\nModel saved to:", save_path)

print("Final latent shape:", latent_codes.weight.shape)