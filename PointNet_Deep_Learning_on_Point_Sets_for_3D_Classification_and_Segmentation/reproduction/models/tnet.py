import torch
import torch.nn as nn


class TNet(nn.Module):

    def __init__(self, k=3):

        super().__init__()

        self.k = k

        # 共享 MLP
        self.encoder = nn.Sequential(

            # K → 64
            nn.Conv1d(
                k, 64,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # 64 → 128
            nn.Conv1d(
                64, 128,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            # 128 → 1024
            nn.Conv1d(
                128, 1024,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm1d(1024),
            nn.ReLU()
        )

        # 全连接层
        self.fc = nn.Sequential(

            nn.Linear(
                1024, 512,
                bias=False
            ),
            nn.BatchNorm1d(512),
            nn.ReLU(),

            nn.Linear(
                512, 256,
                bias=False
            ),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        # 输出变换矩阵
        self.fc3 = nn.Linear(
            256,
            k * k
        )

        # 初始化为单位矩阵
        self.init_transform()

    def init_transform(self):

        # 最后一层权重初始化为0
        nn.init.zeros_(self.fc3.weight)

        # 最后一层偏置初始化为单位矩阵
        with torch.no_grad():

            identity = torch.eye(self.k)

            self.fc3.bias.copy_(
                identity.reshape(-1)
            )

    def forward(self, x):

        # x: (B, K, N)

        batch_size = x.size(0)

        # 提取逐点特征
        x = self.encoder(x)

        # (B, 1024, N)

        # 提取全局特征
        x = torch.max(x, dim=2).values

        # (B, 1024)

        # 全连接层
        x = self.fc(x)

        # (B, 256)

        # 预测变换矩阵
        x = self.fc3(x)

        # (B, K*K)

        # 调整维度
        x = x.reshape(
            batch_size,
            self.k,
            self.k
        )

        return x

if __name__ == "__main__":

    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("计算设备", device)

    # 创建 Input T-Net
    model = TNet(k=3).to(device)

    print("\n===== 网络结构 =====")

    print(model)

    # 参数数量
    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\n模型参数数量", total_params)

    # 创建模拟点云
    points = torch.randn(
        8, 3, 1024,
        device=device
    )

    print("\n===== 前向传播 =====")

    print("输入点云维度", points.shape)

    # 预测变换矩阵
    T = model(points)

    print("输出矩阵维度", T.shape)

    print("\n第一个样本的变换矩阵")

    print(T[0])

    print("\n===== 初始化验证 =====")

    # 创建单位矩阵
    I = torch.eye(
        3,
        device=device
    )

    print(
        "所有样本是否均输出单位矩阵",
        torch.allclose(
            T,
            I.expand_as(T)
        )
    )

    # 对齐点云
    aligned_points = torch.bmm(
        T,
        points
    )

    print(
        "对齐后的点云维度",
        aligned_points.shape
    )

    # 计算误差
    error = torch.max(
        torch.abs(
            aligned_points - points
        )
    )

    print(
        "最大绝对误差",
        error.item()
    )

    print(
        "初始化是否保持原始点云",
        torch.allclose(
            aligned_points,
            points,
            atol=1e-6
        )
    )

    print("\n===== Feature T-Net 验证 =====")

    feature_model = TNet(
        k=64
    ).to(device)

    # 模拟64维逐点特征
    features = torch.randn(
        8, 64, 1024,
        device=device
    )

    # 预测特征变换矩阵
    feature_T = feature_model(features)

    print(
        "输入特征维度",
        features.shape
    )

    print(
        "变换矩阵维度",
        feature_T.shape
    )

    # 应用特征变换
    aligned_features = torch.bmm(
        feature_T,
        features
    )

    print(
        "对齐后特征维度",
        aligned_features.shape
    )

    print(
        "初始化是否保持原始特征",
        torch.allclose(
            aligned_features,
            features,
            atol=1e-6
        )
    )

    feature_params = sum(
        p.numel()
        for p in feature_model.parameters()
    )

    print(
        "Feature T-Net 参数数量",
        feature_params
    )