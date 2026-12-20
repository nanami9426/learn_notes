import torch
import torch.nn as nn

class PointNetClassifier(nn.Module):

    def __init__(self, num_classes=40):

        super().__init__()
        # 逐点特征提取
        self.encoder = nn.Sequential(

            # 第一层 3 → 64
            nn.Conv1d(3, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 第二层 64 → 64
            nn.Conv1d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 第三层 64 → 64
            nn.Conv1d(64, 64, kernel_size=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 第四层 64 → 128
            nn.Conv1d(64, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            # 第五层 128 → 1024
            nn.Conv1d(128, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

        # 分类网络
        self.classifier = nn.Sequential(

            nn.Linear(1024, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Dropout(p=0.3),

            nn.Linear(256, num_classes)
        )

    def forward(self, x):

        # 输入维度 (B, 3, N)

        # 提取逐点特征
        x = self.encoder(x)

        # (B, 1024, N)

        # 全局最大池化
        x = torch.max(x, dim=2).values

        # (B, 1024)

        # 分类
        x = self.classifier(x)

        # (B, 40)

        return x

if __name__ == "__main__":

    torch.manual_seed(42)

    # 选择计算设备
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("计算设备", device)

    # 创建模型
    model = PointNetClassifier(
        num_classes=40
    ).to(device)

    print("\n===== 网络结构 =====")
    print(model)

    # 统计参数数量
    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\n模型参数总量", total_params)

    # 创建模拟输入
    x = torch.randn(
        8, 3, 1024,
        device=device
    )

    # 创建模拟类别标签
    labels = torch.randint(
        0, 40, (8,),
        device=device
    )

    print("\n===== 前向传播 =====")

    model.train()

    output = model(x)

    print("输入维度", x.shape)
    print("输出维度", output.shape)
    print("标签维度", labels.shape)

    # 交叉熵损失函数
    criterion = nn.CrossEntropyLoss()

    loss = criterion(output, labels)

    print("损失值", loss.item())

    print("\n===== 反向传播 =====")

    model.zero_grad()
    loss.backward()

    # 检查第一层卷积权重的梯度
    grad = model.encoder[0].weight.grad

    print("第一层梯度维度", grad.shape)

    print("梯度绝对值均值",
          grad.abs().mean().item())

    print("梯度是否全部有限",
          torch.isfinite(grad).all().item())

    print("\n===== 置换不变性验证 =====")

    # 切换到评估模式
    model.eval()

    with torch.no_grad():

        indices = torch.randperm(
            x.shape[2],
            device=device
        )

        shuffled_x = x[:, :, indices]

        output1 = model(x)
        output2 = model(shuffled_x)

        error = torch.max(
            torch.abs(output1 - output2)
        )

        print("最大绝对误差", error.item())

        print(
            "分类结果是否具有置换不变性",
            torch.allclose(
                output1,
                output2,
                atol=1e-5,
                rtol=1e-5
            )
        )