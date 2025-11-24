import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import os
import numpy as np

# 自定义数据集类
class BUSBRADataset(Dataset):
    def __init__(self, csv_file, img_dir, mask_dir=None, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.mask_dir = mask_dir  # 可选，如果有mask存在
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_name = row['ID']  # 使用'ID'列作为文件名
        img_path = os.path.join(self.img_dir, img_name + '.png')
        
        image = Image.open(img_path).convert('L')  # 灰度图
        
        # 首先将图像resize到256x256
        target_size = (256, 256)
        original_size = image.size  # (宽度, 高度)
        image = image.resize(target_size, Image.BILINEAR)
        
        # 如果提供了mask_dir，尝试加载mask
        mask = None
        if self.mask_dir:
            mask_path = os.path.join(self.mask_dir, img_name + '_mask.png')
            if os.path.exists(mask_path):
                mask = Image.open(mask_path).convert('L')
                mask = mask.resize(target_size, Image.NEAREST)  # resize mask
        
        # 如果没有mask，从BBOX生成
        if mask is None:
            bbox_str = row['BBOX']
            bbox = eval(bbox_str)  # 解析"[x,y,w,h]"为列表
            x, y, w, h = bbox
            # 将BBOX缩放到目标尺寸
            scale_x = target_size[0] / original_size[0]
            scale_y = target_size[1] / original_size[1]
            x_scaled = int(x * scale_x)
            y_scaled = int(y * scale_y)
            w_scaled = int(w * scale_x)
            h_scaled = int(h * scale_y)
            # 在resize后的图像上创建二进制mask
            mask_array = np.zeros(target_size[::-1], dtype=np.uint8)  # (高度, 宽度)
            mask_array[y_scaled:y_scaled+h_scaled, x_scaled:x_scaled+w_scaled] = 255
            mask = Image.fromarray(mask_array, mode='L')
        
        # 应用剩余变换（例如ToTensor, Normalize）
        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)
        
        mask = (mask > 0).float()  # 二值化
        return image, mask

# 通用变换
def get_transforms():
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

# Dice系数计算（可选，放在这里以便复用）
def dice_coefficient(pred, target, smooth=1e-5):
    pred = (pred > 0.5).float()
    intersection = (pred * target).sum()
    return (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)
