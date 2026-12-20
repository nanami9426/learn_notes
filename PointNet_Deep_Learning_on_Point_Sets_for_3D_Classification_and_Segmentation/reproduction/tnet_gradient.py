import torch
import torch.nn as nn

from models.tnet import TNet
from models.pointnet import PointNetClassifier


torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备", device)


# 创建 T-Net
tnet = TNet(k=3).to(device)

# 创建分类网络
classifier = PointNetClassifier(
    num_classes=40
).to(device)


# 冻结分类网络参数
classifier.requires_grad_(False)

classifier.eval()

tnet.train()


# 损失函数
criterion = nn.CrossEntropyLoss()


# 只更新 T-Net
optimizer = torch.optim.Adam(
    tnet.parameters(),
    lr=0.001
)


# 固定一批输入点云
points = torch.randn(
    8, 3, 1024,
    device=device
)

# 模拟分类标签
labels = torch.randint(
    0, 40,
    (8,),
    device=device
)


print("输入点云维度", points.shape)
print("标签维度", labels.shape)

def print_gradient(name, layer):

    grad = layer.weight.grad

    if grad is None:

        print(f"{name:<10} | 梯度为 None")

        return

    # 梯度绝对值均值
    mean_grad = grad.abs().mean().item()

    # 梯度绝对值最大值
    max_grad = grad.abs().max().item()

    # 非零梯度数量
    nonzero = torch.count_nonzero(
        grad
    ).item()

    # 总元素数量
    total = grad.numel()

    # 非零梯度比例
    ratio = nonzero / total * 100

    print(
        f"{name:<10} | "
        f"平均梯度 {mean_grad:.3e} | "
        f"最大梯度 {max_grad:.3e} | "
        f"非零比例 {ratio:.2f}%"
    )


for step in range(1, 6):

    print(f"\n========== Step {step} ==========")

    # 清空梯度
    optimizer.zero_grad(set_to_none=True)

    # FC3 更新前的权重
    weight_before = (
        tnet.fc3.weight.detach().clone()
    )

    print(
        "FC3 权重绝对值均值",
        weight_before.abs().mean().item()
    )


    # ===== 前向传播 =====

    # 预测变换矩阵
    T = tnet(points)

    # 保留中间变量梯度
    T.retain_grad()

    # 应用矩阵变换
    aligned_points = torch.bmm(
        T,
        points
    )

    # 分类
    outputs = classifier(aligned_points)

    # 计算分类损失
    loss = criterion(outputs, labels)


    print("Loss", loss.item())

    print("\n第一个样本的变换矩阵")

    print(T[0].detach())


    # ===== 反向传播 =====

    loss.backward()


    print("\n变换矩阵梯度绝对值均值")

    print(T.grad.abs().mean().item())


    print("\n各层梯度统计")

    print_gradient(
        "Conv1",
        tnet.encoder[0]
    )

    print_gradient(
        "Conv2",
        tnet.encoder[3]
    )

    print_gradient(
        "Conv3",
        tnet.encoder[6]
    )

    print_gradient(
        "FC1",
        tnet.fc[0]
    )

    print_gradient(
        "FC2",
        tnet.fc[3]
    )

    print_gradient(
        "FC3",
        tnet.fc3
    )


    # ===== 更新参数 =====

    optimizer.step()


    # 计算 FC3 权重变化
    weight_after = tnet.fc3.weight.detach()

    weight_change = (
        weight_after - weight_before
    ).abs().mean()


    print(
        "\nFC3 权重平均变化量",
        weight_change.item()
    )