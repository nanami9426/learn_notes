import h5py
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader


# 项目根目录
ROOT = Path(__file__).resolve().parent

# 数据集目录
DATA_DIR = ROOT / "data" / "modelnet40_ply_hdf5_2048"

def random_rotate_y(points, rng):

    # 随机生成旋转角度，范围为0到2π
    theta = rng.uniform(0, 2 * np.pi)

    cos_theta = np.cos(theta)
    sin_theta = np.sin(theta)

    # 绕Y轴旋转矩阵
    R = np.array([
        [cos_theta, 0, sin_theta],
        [0,         1, 0],
        [-sin_theta, 0, cos_theta]
    ], dtype=np.float32)

    # 旋转全部点
    rotated_points = points @ R.T

    return rotated_points


def jitter_points(points, rng, sigma=0.02):

    # 生成与点云维度相同的高斯噪声
    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=points.shape
    ).astype(np.float32)

    # 添加噪声
    return points + noise


class ModelNet40Dataset(Dataset):

    def __init__(
        self,
        split="train",
        num_points=1024,
        rotate=False,
        rotation_seed=42,
        jitter=False,
        jitter_sigma=0.02,
        jitter_seed=43
    ):

        super().__init__()

        if split not in ("train", "test"):
            raise ValueError("split 必须是 train 或 test")

        if not 1 <= num_points <= 2048:
            raise ValueError("采样点数必须在1到2048之间")

        self.split = split
        self.num_points = num_points

        self.rotate = rotate

        # 独立的旋转随机数生成器
        self.rotation_rng = np.random.default_rng(rotation_seed)

        # 高斯噪声增强参数
        self.jitter = jitter
        self.jitter_sigma = jitter_sigma

        # 独立的噪声随机数生成器
        self.jitter_rng = np.random.default_rng(jitter_seed)

        # 读取类别名称
        with open(DATA_DIR / "shape_names.txt", "r") as f:
            self.class_names = [
                line.strip() for line in f
            ]

        # 获取文件列表
        list_path = DATA_DIR / f"{split}_files.txt"

        with open(list_path, "r") as f:
            file_list = [
                ROOT / line.strip()
                for line in f
                if line.strip()
            ]

        # 保存所有点云和标签
        all_points = []
        all_labels = []

        # 逐个读取 HDF5 文件
        for file_path in file_list:

            print("正在加载", file_path.name)

            with h5py.File(file_path, "r") as f:

                points = f["data"][:]
                labels = f["label"][:]

                all_points.append(points)
                all_labels.append(labels)

        # 合并所有文件
        self.points = np.concatenate(
            all_points,
            axis=0
        )

        self.labels = np.concatenate(
            all_labels,
            axis=0
        ).reshape(-1)

        print(f"\n{split} 数据集加载完成")
        print("点云维度", self.points.shape)
        print("标签维度", self.labels.shape)

    def __len__(self):

        return len(self.points)

    def __getitem__(self, index):

        # 获取一个物体的点云和标签
        points = self.points[index]
        label = self.labels[index]

        # 训练集随机采样
        if self.split == "train":

            indices = np.random.choice(
                len(points),
                self.num_points,
                replace=False
            )

        # 测试集使用固定采样
        else:

            indices = np.arange(self.num_points)

        # 降采样
        points = points[indices]

        # 仅对训练集进行数据增强
        if self.split == "train":

            # 随机旋转
            if self.rotate:

                points = random_rotate_y(
                    points,
                    self.rotation_rng
                )

            # 高斯噪声
            if self.jitter:

                points = jitter_points(
                    points,
                    self.jitter_rng,
                    sigma=self.jitter_sigma
                )

        # 转换为 Tensor
        points = torch.from_numpy(points).float()

        # (1024, 3) → (3, 1024)
        points = points.transpose(0, 1).contiguous()

        # 转换标签类型
        label = torch.tensor(
            int(label),
            dtype=torch.long
        )

        return points, label

if __name__ == "__main__":

    np.random.seed(42)
    torch.manual_seed(42)

    # 创建训练集
    train_dataset = ModelNet40Dataset(
        split="train",
        num_points=1024
    )

    # 创建测试集
    test_dataset = ModelNet40Dataset(
        split="test",
        num_points=1024
    )

    print("\n===== 数据集信息 =====")

    print("训练集数量", len(train_dataset))
    print("测试集数量", len(test_dataset))

    # 获取单个样本
    points, label = train_dataset[0]

    print("\n===== 单个样本 =====")

    print("点云维度", points.shape)
    print("点云类型", points.dtype)

    print("标签编号", label.item())
    print("标签类型", label.dtype)

    print(
        "物体类别",
        train_dataset.class_names[label.item()]
    )

    # 创建 DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )

    # 获取第一个批次
    batch_points, batch_labels = next(
        iter(train_loader)
    )

    print("\n===== Batch 信息 =====")

    print("批次数量", len(train_loader))
    print("点云维度", batch_points.shape)
    print("标签维度", batch_labels.shape)

    print("前10个标签")
    print(batch_labels[:10])

    from models.pointnet import PointNetClassifier

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 创建模型
    model = PointNetClassifier(
        num_classes=40
    ).to(device)

    # 将真实数据送入GPU
    batch_points = batch_points.to(device)
    batch_labels = batch_labels.to(device)

    # 前向传播
    model.train()

    output = model(batch_points)

    # 计算损失
    criterion = torch.nn.CrossEntropyLoss()

    loss = criterion(output, batch_labels)

    # 反向传播
    loss.backward()

    # 获取预测类别
    predictions = output.argmax(dim=1)

    # 计算当前批次的准确率
    accuracy = (
        predictions == batch_labels
    ).float().mean()

    print("\n===== 真实数据测试 =====")

    print("计算设备", device)
    print("网络输入", batch_points.shape)
    print("网络输出", output.shape)

    print("损失值", loss.item())

    print("真实标签", batch_labels[:10])
    print("预测标签", predictions[:10])

    print(f"准确率 {accuracy.item() * 100:.2f}%")

    print(
        "第一层梯度是否有限",
        torch.isfinite(
            model.encoder[0].weight.grad
        ).all().item()
    )