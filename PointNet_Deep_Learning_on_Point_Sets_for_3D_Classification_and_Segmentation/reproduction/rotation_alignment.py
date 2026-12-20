import math
import torch


torch.manual_seed(42)


def rotation_y(angle):

    theta = math.radians(angle)

    c = math.cos(theta)
    s = math.sin(theta)

    R = torch.tensor([
        [c,  0, s],
        [0,  1, 0],
        [-s, 0, c]
    ], dtype=torch.float32)

    return R


# 创建点云
points = torch.randn(3, 1024)

print("输入点云维度", points.shape)


# 创建旋转矩阵
R = rotation_y(45)

print("\n===== 旋转矩阵 =====")
print(R)


# 计算逆矩阵
R_inv = torch.linalg.inv(R)

print("\n===== 逆矩阵 =====")
print(R_inv)


# 计算转置矩阵
R_T = R.T

print("\n===== 转置矩阵 =====")
print(R_T)


# 验证逆矩阵与转置矩阵
print("\n逆矩阵是否等于转置矩阵")

print(
    torch.allclose(R_inv, R_T, atol=1e-6)
)


# 验证正交性
I = R.T @ R

print("\n===== 正交性验证 =====")
print(I)

print(
    "是否等于单位矩阵",
    torch.allclose(
        I,
        torch.eye(3),
        atol=1e-6
    )
)


# 旋转点云
rotated_points = R @ points


# 恢复点云
recovered_points = R.T @ rotated_points


print("\n===== 点云对齐实验 =====")

print("原始点云前5个点")
print(points[:, :5])

print("\n旋转后的前5个点")
print(rotated_points[:, :5])

print("\n恢复后的前5个点")
print(recovered_points[:, :5])


# 计算恢复误差
error = torch.max(
    torch.abs(points - recovered_points)
)

print("\n最大恢复误差", error.item())

print(
    "点云是否成功恢复",
    torch.allclose(
        points,
        recovered_points,
        atol=1e-6
    )
)


print("\n===== 点间距离验证 =====")


# 取前两个点
p1 = points[:, 0]
p2 = points[:, 1]

# 旋转后的两个点
q1 = rotated_points[:, 0]
q2 = rotated_points[:, 1]


# 计算欧氏距离
distance_before = torch.linalg.norm(p1 - p2)

distance_after = torch.linalg.norm(q1 - q2)


print("旋转前的距离", distance_before.item())

print("旋转后的距离", distance_after.item())

print(
    "距离是否保持一致",
    torch.allclose(
        distance_before,
        distance_after,
        atol=1e-6
    )
)


print("\n===== Batch 矩阵乘法实验 =====")


# 一个 Batch 中有4份点云
batch_points = torch.randn(4, 3, 1024)


# 每份点云使用不同的旋转角度
angles = [30, 45, 90, 180]


# 构建批量旋转矩阵
R_batch = torch.stack([
    rotation_y(angle)
    for angle in angles
])


print("输入点云维度", batch_points.shape)

print("旋转矩阵维度", R_batch.shape)


# 批量旋转
rotated_batch = torch.bmm(
    R_batch,
    batch_points
)


print("旋转后的点云维度", rotated_batch.shape)


# 每个矩阵分别转置
T_batch = R_batch.transpose(1, 2)


# 批量恢复
aligned_batch = torch.bmm(
    T_batch,
    rotated_batch
)


print("恢复后的点云维度", aligned_batch.shape)


# 统计每份点云的恢复误差
errors = torch.abs(
    batch_points - aligned_batch
)

errors = errors.amax(dim=(1, 2))


for i, angle in enumerate(angles):

    print(
        f"样本 {i + 1} | "
        f"旋转角度 {angle:3d}° | "
        f"恢复误差 {errors[i].item():.8f}"
    )


print(
    "全部点云是否成功恢复",
    torch.allclose(
        batch_points,
        aligned_batch,
        atol=1e-6
    )
)

print("\n===== 正交正则化损失实验 =====")


def orthogonal_loss(T):

    # T: (B, K, K)

    k = T.size(1)

    # 创建单位矩阵
    I = torch.eye(
        k,
        device=T.device,
        dtype=T.dtype
    )

    # 计算 T × T^T
    product = torch.bmm(
        T,
        T.transpose(1, 2)
    )

    # 计算与单位矩阵的差
    diff = product - I

    # 每个矩阵的 Frobenius 范数平方
    loss = torch.sum(
        diff ** 2,
        dim=(1, 2)
    )

    # 对 Batch 求平均
    return loss.mean()

# 单位矩阵
identity = torch.eye(3).unsqueeze(0)

# 旋转矩阵
rotation = rotation_y(45).unsqueeze(0)

# 零矩阵
zero = torch.zeros(1, 3, 3)

# 随机矩阵
random_matrix = torch.randn(1, 3, 3)

# 缩放矩阵
scale = torch.tensor([
    [2., 0., 0.],
    [0., 1., 0.],
    [0., 0., 1.]
]).unsqueeze(0)


matrices = {
    "单位矩阵": identity,
    "旋转矩阵": rotation,
    "零矩阵": zero,
    "随机矩阵": random_matrix,
    "缩放矩阵": scale
}


for name, matrix in matrices.items():

    loss = orthogonal_loss(matrix)

    print(
        f"{name} | "
        f"正交损失 {loss.item():.8f}"
    )


print("\n===== 学习正交矩阵实验 =====")


# 创建一个可训练的随机矩阵
T = torch.nn.Parameter(
    torch.randn(1, 3, 3)
)


print("初始矩阵")
print(T.detach())


optimizer = torch.optim.Adam(
    [T],
    lr=0.01
)


for step in range(1000):

    optimizer.zero_grad()

    # 计算正交损失
    loss = orthogonal_loss(T)

    # 反向传播
    loss.backward()

    # 更新矩阵
    optimizer.step()

    if (step + 1) % 100 == 0:

        print(
            f"Step {step + 1:04d} "
            f"Loss: {loss.item():.10f}"
        )


print("\n优化后的矩阵")
print(T.detach())


# 验证正交性
product = torch.bmm(
    T,
    T.transpose(1, 2)
)

print("\nT × T^T")
print(product.detach())


print("\n最终正交损失")

print(
    orthogonal_loss(T).item()
)


print("\n是否接近正交矩阵")

print(
    torch.allclose(
        product.detach(),
        torch.eye(3).unsqueeze(0),
        atol=1e-4
    )
)

print("\n===== 行列式验证 =====")

print("优化后的矩阵行列式")

print(torch.linalg.det(T.detach()))