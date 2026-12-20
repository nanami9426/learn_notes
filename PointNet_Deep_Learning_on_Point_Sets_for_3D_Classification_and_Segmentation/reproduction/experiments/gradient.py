import torch

# 创建输入张量
x = torch.tensor(
    [1.0, 3.0, 8.0, 2.0],
    requires_grad=True
)

# 最大池化
y = torch.max(x)

print("输入", x)
print("最大池化结果", y)

# 反向传播
y.backward()

# 查看输入张量的梯度
print("梯度", x.grad)

print("\n===== 平均池化 =====")

x = torch.tensor(
    [1.0, 3.0, 8.0, 2.0],
    requires_grad=True
)

y = torch.mean(x)

y.backward()

print("平均池化结果", y)
print("梯度", x.grad)

print("\n===== 多通道最大池化 =====")

features = torch.tensor([
    [9.0, 2.0, 1.0],
    [4.0, 8.0, 3.0],
    [2.0, 5.0, 7.0],
    [3.0, 4.0, 2.0]
], requires_grad=True)

print("输入特征矩阵")
print(features)

# 沿点的维度进行最大池化
global_feature, indices = torch.max(features, dim=0)

print("\n全局特征")
print(global_feature)

print("\n最大值索引")
print(indices)

# 构造一个简单的损失函数
loss = global_feature.sum()

print("\n损失值", loss)

# 反向传播
loss.backward()

print("\n特征矩阵的梯度")
print(features.grad)