import torch
import torch.nn as nn

from models.pointnet_v2 import PointNetV2


torch.manual_seed(42)


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", device)


# 创建模型
model = PointNetV2(
    num_classes=40
).to(device)


print("\n===== 网络结构 =====")

print(model)


# 统计参数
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
    "PointNet Backbone",
    count_parameters(model.backbone)
)

print(
    "模型总参数量",
    count_parameters(model)
)

# 创建模拟输入
points = torch.randn(
    8, 3, 1024,
    device=device
)

# 创建模拟标签
labels = torch.randint(
    0, 40,
    (8,),
    device=device
)


model.eval()

with torch.no_grad():

    outputs, T = model(
        points,
        return_transform=True
    )


print("\n===== 前向传播 =====")

print("输入点云维度", points.shape)

print("变换矩阵维度", T.shape)

print("分类输出维度", outputs.shape)

print("\n第一个样本的变换矩阵")

print(T[0])

print("\n===== V1 与 V2 初始化等价性 =====")


with torch.no_grad():

    # 跳过 T-Net
    output_v1 = model.backbone(points)

    # 经过 T-Net
    output_v2 = model(points)


error = torch.max(
    torch.abs(
        output_v1 - output_v2
    )
)


print(
    "最大绝对误差",
    error.item()
)


print(
    "分类输出是否一致",
    torch.allclose(
        output_v1,
        output_v2,
        atol=1e-6
    )
)


print("\n===== 端到端反向传播 =====")


model.train()


criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


for step in range(1, 4):

    optimizer.zero_grad(set_to_none=True)

    # 前向传播
    outputs, T = model(
        points,
        return_transform=True
    )

    # 分类损失
    loss = criterion(outputs, labels)

    # 反向传播
    loss.backward()


    print(f"\nStep {step}")

    print("Loss", loss.item())


    # T-Net 第一层梯度
    tnet_grad = (
        model.input_transform
        .encoder[0]
        .weight.grad
    )

    # T-Net 最后一层梯度
    fc3_grad = (
        model.input_transform
        .fc3
        .weight.grad
    )

    # 分类网络第一层梯度
    backbone_grad = (
        model.backbone
        .encoder[0]
        .weight.grad
    )


    print(
        "T-Net 第一层梯度",
        tnet_grad.abs().mean().item()
    )

    print(
        "T-Net FC3 梯度",
        fc3_grad.abs().mean().item()
    )

    print(
        "Backbone 第一层梯度",
        backbone_grad.abs().mean().item()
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


    # 更新整个网络的参数
    optimizer.step()

print("\n===== 置换不变性验证 =====")


model.eval()


# 随机打乱点的排列顺序
indices = torch.randperm(
    points.size(2),
    device=device
)

shuffled_points = points[:, :, indices]


with torch.no_grad():

    output_original, T_original = model(
        points,
        return_transform=True
    )

    output_shuffled, T_shuffled = model(
        shuffled_points,
        return_transform=True
    )


# 比较变换矩阵
matrix_error = torch.max(
    torch.abs(
        T_original - T_shuffled
    )
)


print(
    "变换矩阵最大误差",
    matrix_error.item()
)

print(
    "变换矩阵是否具有置换不变性",
    torch.allclose(
        T_original,
        T_shuffled,
        atol=1e-5
    )
)


# 比较分类输出
output_error = torch.max(
    torch.abs(
        output_original - output_shuffled
    )
)


print(
    "分类输出最大误差",
    output_error.item()
)

print(
    "分类结果是否具有置换不变性",
    torch.allclose(
        output_original,
        output_shuffled,
        atol=1e-5
    )
)


print("\n训练3步后的变换矩阵")

print(T_original[0])