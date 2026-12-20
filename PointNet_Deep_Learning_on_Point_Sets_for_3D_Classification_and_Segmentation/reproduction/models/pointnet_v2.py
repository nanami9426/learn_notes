import torch
import torch.nn as nn

from .pointnet import PointNetClassifier
from .tnet import TNet


class PointNetV2(nn.Module):

    def __init__(self, num_classes=40):

        super().__init__()

        # 复用原来的 PointNet 分类网络
        self.backbone = PointNetClassifier(
            num_classes=num_classes
        )

        # 输入变换网络
        self.input_transform = TNet(k=3)


    def forward(self, x, return_transform=False):

        # 输入点云
        # x: (B, 3, N)

        # 预测空间变换矩阵
        T = self.input_transform(x)

        # T: (B, 3, 3)

        # 对齐输入点云
        aligned_points = T @ x

        # aligned_points: (B, 3, N)

        # 送入原来的分类网络
        outputs = self.backbone(aligned_points)

        # outputs: (B, 40)

        if return_transform:

            return outputs, T

        return outputs