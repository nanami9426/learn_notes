from pathlib import Path

import numpy as np

import torch

from torch.utils.data import Dataset


class SDFDataset(Dataset):

    def __init__(
        self,
        data_dir,
        samples_per_shape=1024
    ):

        self.data_dir = Path(data_dir)

        self.samples_per_shape = samples_per_shape

        assert samples_per_shape % 2 == 0

        # 获取所有椅子的文件
        self.files = sorted(
            self.data_dir.glob("*.npz")
        )

        # 保存每把椅子的 ShapeNet ID
        self.shape_ids = [
            path.stem for path in self.files
        ]

        self.samples = []

        # 当前数据量较小，直接加载到内存中
        for path in self.files:

            with np.load(path) as data:

                pos = torch.from_numpy(
                    data["pos"]
                ).float()

                neg = torch.from_numpy(
                    data["neg"]
                ).float()

            self.samples.append(
                (pos, neg)
            )


    def __len__(self):

        return len(self.files)


    def __getitem__(self, index):

        pos, neg = self.samples[index]

        half = self.samples_per_shape // 2

        # 随机采样外部点
        pos_indices = torch.randint(
            len(pos),
            (half,)
        )

        # 随机采样内部点
        neg_indices = torch.randint(
            len(neg),
            (half,)
        )

        samples = torch.cat([
            pos[pos_indices],
            neg[neg_indices]
        ], dim=0)

        xyz = samples[:, :3]

        sdf = samples[:, 3:4]

        return index, xyz, sdf


