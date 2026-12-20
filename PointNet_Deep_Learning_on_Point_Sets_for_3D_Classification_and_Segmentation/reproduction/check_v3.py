import torch

from models.pointnet_v3 import (
    PointNetV3,
    orthogonal_loss,
    pointnet_loss
)


torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


print("计算设备", device)


model = PointNetV3(
    num_classes=40
).to(device)


def count_parameters(module):

    return sum(
        p.numel()
        for p in module.parameters()
    )


print("\n===== 参数数量 =====")

print(
    "Input T-Net",
    count_parameters(model.input_transform)
)

print(
    "Feature T-Net",
    count_parameters(model.feature_transform)
)

print(
    "Backbone",
    count_parameters(model.backbone)
)

print(
    "总参数数量",
    count_parameters(model)
)


points = torch.randn(
    8, 3, 1024,
    device=device
)

labels = torch.randint(
    0, 40,
    (8,),
    device=device
)


model.eval()

with torch.no_grad():

    outputs, T_input, T_feature = model(
        points,
        return_transform=True
    )


print("\n===== 前向传播 =====")

print("输入维度", points.shape)

print("输入变换矩阵维度", T_input.shape)

print("特征变换矩阵维度", T_feature.shape)

print("分类输出维度", outputs.shape)


print("\n===== 初始化验证 =====")

print(
    "Input T-Net 是否为单位矩阵",
    torch.allclose(
        T_input,
        torch.eye(3, device=device).expand_as(T_input)
    )
)

print(
    "Feature T-Net 是否为单位矩阵",
    torch.allclose(
        T_feature,
        torch.eye(64, device=device).expand_as(T_feature)
    )
)

print(
    "初始正交损失",
    orthogonal_loss(T_feature).item()
)


# 验证初始化是否保持原始分类输出
with torch.no_grad():

    original_outputs = model.backbone(points)


print(
    "初始化分类结果是否一致",
    torch.allclose(
        original_outputs,
        outputs,
        atol=1e-6
    )
)


print("\n===== 联合损失与反向传播 =====")


model.train()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


for step in range(1, 6):

    optimizer.zero_grad(set_to_none=True)

    # 前向传播
    outputs, T_input, T_feature = model(
        points,
        return_transform=True
    )

    # 计算联合损失
    loss, loss_cls, loss_reg = pointnet_loss(
        outputs,
        labels,
        T_feature,
        reg_weight=0.001
    )


    print(f"\n===== Step {step} =====")

    print(
        f"分类损失 {loss_cls.item():.6f}"
    )

    print(
        f"正交损失 {loss_reg.item():.6f}"
    )

    print(
        f"加权正交损失 "
        f"{0.001 * loss_reg.item():.6f}"
    )

    print(
        f"总损失 {loss.item():.6f}"
    )


    if not torch.isfinite(loss):

        raise RuntimeError("损失出现 NaN 或 Inf")


    # 反向传播
    loss.backward()


    print(
        "Input T-Net 第一层梯度",
        model.input_transform
        .encoder[0]
        .weight.grad.abs().mean().item()
    )

    print(
        "Feature T-Net 第一层梯度",
        model.feature_transform
        .encoder[0]
        .weight.grad.abs().mean().item()
    )

    print(
        "Feature T-Net FC3 梯度",
        model.feature_transform
        .fc3
        .weight.grad.abs().mean().item()
    )

    print(
        "Backbone 第一层梯度",
        model.backbone
        .encoder[0]
        .weight.grad.abs().mean().item()
    )


    print(
        "梯度是否全部有限",
        all(
            p.grad is not None
            and torch.isfinite(p.grad).all().item()
            for p in model.parameters()
            if p.requires_grad
        )
    )


    optimizer.step()