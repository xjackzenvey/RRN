"""
CIFAR-100 数据集加载器

从 parquet 文件读取图片（字节格式），转为 PIL Image -> Tensor。
支持 fine_label（100类）分类。
"""

import io
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T


class CIFAR100Dataset(Dataset):
    """CIFAR-100 数据集，支持从 parquet 加载"""

    def __init__(self, parquet_path, transform=None, label_type='fine'):
        """
        Args:
            parquet_path: parquet 文件路径
            transform: torchvision transforms
            label_type: 'fine' (100类) 或 'coarse' (20类)
        """
        import pandas as pd
        self.df = pd.read_parquet(parquet_path)
        self.transform = transform
        self.label_type = label_type

        self.label_col = 'fine_label' if label_type == 'fine' else 'coarse_label'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # 从字节读取图片
        img_bytes = row['img']['bytes']
        img = Image.open(io.BytesIO(img_bytes)).convert('RGB')

        if self.transform:
            img = self.transform(img)

        label = int(row[self.label_col])
        return img, label


def get_transforms(split='train', img_size=32):
    """获取数据增强"""
    if split == 'train':
        return T.Compose([
            T.RandomCrop(img_size, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
    else:
        return T.Compose([
            T.ToTensor(),
            T.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
