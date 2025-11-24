import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import numpy as np
import torchvision.utils as vutils
from torch.optim.lr_scheduler import ReduceLROnPlateau
from plot import plot_training_curves
from data_loader import BUSBRADataset, get_transforms, dice_coefficient

# Dice损失
def dice_loss(pred, target, smooth=1e-5):
    pred = torch.sigmoid(pred)
    intersection = (pred * target).sum()
    return 1 - (2 * intersection + smooth) / (pred.sum() + target.sum() + smooth)

# 训练函数
def train_model(model, dataloader, optimizer, device, epochs=50):
    model.to(device)
    criterion = nn.BCEWithLogitsLoss()
    
    # 添加ReduceLROnPlateau调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    # 创建fig文件夹
    fig_dir = 'fig'
    os.makedirs(fig_dir, exist_ok=True)
    
    # 记录数据
    losses = []
    dice_scores = []
    lrs = []
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        epoch_dice = []
        for i, (images, masks) in enumerate(dataloader):
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs, transformed_images = model(images)
            loss = criterion(outputs, masks) + dice_loss(outputs, masks)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 计算Dice
            pred = torch.sigmoid(outputs)
            dice = dice_coefficient(pred, masks)
            epoch_dice.append(dice.item())
            
            # 每10个epoch保存一次前几个batch的图像
            if epoch % 10 == 0 and i < 2:  # 保存前2个batch
                batch_size = images.size(0)
                for j in range(batch_size):
                    # 保存STN变换后图像
                    vutils.save_image(transformed_images[j], os.path.join(fig_dir, f'epoch_{epoch}_batch_{i}_transformed_{j}.png'), normalize=True)
                    # 保存预测mask
                    pred = torch.sigmoid(outputs[j])
                    vutils.save_image(pred, os.path.join(fig_dir, f'epoch_{epoch}_batch_{i}_pred_{j}.png'), normalize=True)
        
        avg_loss = total_loss / len(dataloader)
        avg_dice = np.mean(epoch_dice)
        current_lr = optimizer.param_groups[0]['lr']
        
        losses.append(avg_loss)
        dice_scores.append(avg_dice)
        lrs.append(current_lr)
        
        print(f'Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}, Dice: {avg_dice:.4f}, LR: {current_lr:.6f}')
        
        # 更新调度器
        scheduler.step(avg_loss)
    
    torch.save(model.state_dict(), 'stn_att_unet.pth')
    
    # 调用plot.py中的函数生成曲线
    plot_training_curves(losses, dice_scores, lrs, fig_dir)

if __name__ == '__main__':
    # 数据路径
    csv_file = 'data/BUSBRA/bus_data.csv'
    img_dir = 'data/BUSBRA/Images'
    mask_dir = 'data/BUSBRA/Masks'
    
    # 使用提取的变换
    transform = get_transforms()
    
    dataset = BUSBRADataset(csv_file, img_dir, mask_dir, transform)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)
    
    # 模型
    from STN_Att_Unet_model import STN_Att_UNet
    model = STN_Att_UNet(in_ch=1, base_ch=64, use_cbam=True, img_size=256)
    
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_model(model, dataloader, optimizer, device)
