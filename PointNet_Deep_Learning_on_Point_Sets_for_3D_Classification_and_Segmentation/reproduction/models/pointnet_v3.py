import torch

from .pointnet_v2 import PointNetV2
from .tnet import TNet


class PointNetV3(PointNetV2):

    def __init__(self, num_classes=40):

        # 继承 V2 的全部网络结构
        super().__init__(
            num_classes=num_classes
        )

        # 新增64维特征变换网络
        self.feature_transform = TNet(k=64)


    def forward(self, x, return_transform=False):

        # 输入点云
        # (B, 3, N)

        # ===== Input T-Net =====

        T_input = self.input_transform(x)

        # (B, 3, 3)

        x = T_input @ x

        # (B, 3, N)


        # ===== 第一阶段 Shared MLP =====

        x = self.backbone.encoder[:6](x)

        # (B, 64, N)


        # ===== Feature T-Net =====

        T_feature = self.feature_transform(x)

        # (B, 64, 64)

        x = T_feature @ x

        # (B, 64, N)


        # ===== 第二阶段 Shared MLP =====

        x = self.backbone.encoder[6:](x)

        # (B, 1024, N)


        # ===== 全局最大池化 =====

        x = torch.max(
            x,
            dim=2
        ).values

        # (B, 1024)


        # ===== 分类网络 =====

        outputs = self.backbone.classifier(x)

        # (B, 40)


        if return_transform:

            return outputs, T_input, T_feature

        return outputs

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
    product = T @ T.transpose(1, 2)

    # 计算正交误差矩阵
    diff = product - I

    # Frobenius 范数平方
    loss = torch.sum(
        diff ** 2,
        dim=(1, 2)
    )

    # 对 Batch 求平均
    return loss.mean()

def pointnet_loss(
    outputs,
    labels,
    T_feature,
    reg_weight=0.001
):

    # 分类损失
    loss_cls = torch.nn.functional.cross_entropy(
        outputs,
        labels
    )

    # 特征变换正交损失
    loss_reg = orthogonal_loss(
        T_feature
    )

    # 总损失
    loss_total = loss_cls + reg_weight * loss_reg

    return loss_total, loss_cls, loss_reg