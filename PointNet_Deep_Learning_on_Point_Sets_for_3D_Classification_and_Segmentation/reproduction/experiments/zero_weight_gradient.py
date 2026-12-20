import torch


# 模拟上一层输出
x = torch.tensor(5.0, requires_grad=True)

# 模拟最后一层权重
w = torch.nn.Parameter(torch.tensor(0.0))

# 模拟偏置
b = torch.nn.Parameter(torch.tensor(1.0))


optimizer = torch.optim.SGD(
    [w, b],
    lr=0.01
)


for step in range(1, 4):

    optimizer.zero_grad()

    # x 不在优化器中，需要单独清空梯度
    x.grad = None

    # 前向传播
    y = w * x + b

    # 损失函数
    loss = 0.5 * (y - 3) ** 2

    # 反向传播
    loss.backward()

    print(f"\n===== Step {step} =====")

    print("输入 x", x.item())
    print("权重 w", w.item())
    print("偏置 b", b.item())
    print("输出 y", y.item())
    print("损失 Loss", loss.item())

    print("输入梯度", x.grad.item())
    print("权重梯度", w.grad.item())
    print("偏置梯度", b.grad.item())

    optimizer.step()