import torch
import torch.nn as nn

torch.manual_seed(42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("计算设备：", device)

x = torch.randn(2, 1024, 3, device=device)
print("原始输入维度：", x.shape)

linear = nn.Linear(3, 64).to(device)

conv = nn.Conv1d(
    in_channels=3,
    out_channels=64,
    kernel_size=1
).to(device)

print("\n===== 权重维度 =====")

print("Linear 权重", linear.weight.shape)
print("Linear 偏置", linear.bias.shape)

print("Conv1d 权重", conv.weight.shape)
print("Conv1d 偏置", conv.bias.shape)

linear_params = sum(
    p.numel() for p in linear.parameters()
)

conv_params = sum(
    p.numel() for p in conv.parameters()
)

print("\n===== 参数数量 =====")

print("Linear 参数量", linear_params)
print("Conv1d 参数量", conv_params)

with torch.no_grad():

    # 复制权重
    conv.weight.copy_(linear.weight.unsqueeze(-1))

    # 复制偏置
    conv.bias.copy_(linear.bias)


# Linear 前向传播
out_linear = linear(x)

# 调整输入维度
x_conv = x.transpose(1, 2)

# Conv1d 前向传播
out_conv = conv(x_conv)

print("\n===== 输出维度 =====")

print("Linear 输出", out_linear.shape)
print("Conv1d 输入", x_conv.shape)
print("Conv1d 输出", out_conv.shape)

# 将卷积输出转换为与 Linear 相同的维度
out_conv = out_conv.transpose(1, 2)

print("转换后的 Conv1d 输出", out_conv.shape)

# 比较输出数值
print("\n===== 数值比较 =====")

print("Linear 前10个特征")
print(out_linear[0, 0, :10])

print("Conv1d 前10个特征")
print(out_conv[0, 0, :10])

# 最大绝对误差
error = torch.max(torch.abs(out_linear - out_conv))

print("\n最大绝对误差", error.item())

# 判断是否近似相同
print(
    "计算结果是否一致",
    torch.allclose(
        out_linear,
        out_conv,
        atol=1e-5,
        rtol=1e-5
    )
)


print("\n===== 卷积核大小与置换不变性 =====")

# 输入维度 (B, C, N)
points = x.transpose(1, 2)

# 打乱点的顺序
indices = torch.randperm(points.shape[2], device=device)

shuffled_points = points[:, :, indices]

# 测试不同的卷积核大小
for k in [1, 3, 5, 7]:

    layer = nn.Conv1d(
        in_channels=3,
        out_channels=64,
        kernel_size=k,
        padding=k // 2
    ).to(device)

    with torch.no_grad():

        # 提取逐点特征
        feature1 = layer(points)
        feature2 = layer(shuffled_points)

        # 验证置换等变性
        equivariant = torch.allclose(
            feature1[:, :, indices],
            feature2,
            atol=1e-5
        )

        # 全局最大池化
        global1 = torch.max(feature1, dim=2).values
        global2 = torch.max(feature2, dim=2).values

        # 验证置换不变性
        invariant = torch.allclose(
            global1,
            global2,
            atol=1e-5
        )

        error = torch.max(
            torch.abs(global1 - global2)
        ).item()

        print(f"\nkernel_size = {k}")
        print("置换等变性", equivariant)
        print("置换不变性", invariant)
        print("最大绝对误差", error)