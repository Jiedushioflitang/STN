import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import os
import numpy as np
import torchvision.utils as vutils
from sklearn.metrics import confusion_matrix
from plot import plot_confusion_matrix, plot_prediction_grids, plot_confidence_histogram, plot_dice_histogram, plot_stn_comparison, plot_error_heatmap
from data_loader import BUSBRADataset, get_transforms, dice_coefficient

# 测试函数
def test_model(model, dataloader, device):
    model.to(device)
    model.eval()
    dice_scores = []
    all_preds = []
    all_targets = []
    all_confidences = []
    images_list = []
    masks_list = []
    preds_list = []
    transformed_list = []
    
    # 创建fig文件夹
    fig_dir = 'fig'
    os.makedirs(fig_dir, exist_ok=True)
    
    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            images, masks = images.to(device), masks.to(device)
            outputs, transformed_images = model(images)
            pred = torch.sigmoid(outputs)
            
            dice = dice_coefficient(pred, masks)
            dice_scores.append(dice.item())
            
            # 收集预测和目标
            pred_binary = (pred > 0.5).float()
            all_preds.extend(pred_binary.cpu().numpy().flatten())
            all_targets.extend(masks.cpu().numpy().flatten())
            all_confidences.extend(pred.cpu().numpy().flatten())
            
            # 收集图像、掩码、预测用于可视化
            images_list.extend(images.cpu())
            masks_list.extend(masks.cpu())
            preds_list.extend(pred.cpu())
            transformed_list.extend(transformed_images.cpu())
            
            # 保存前几个batch的图像
            if i < 5:  # 保存前5个batch
                batch_size = images.size(0)
                for j in range(batch_size):
                    # 保存原始图像
                    vutils.save_image(images[j], os.path.join(fig_dir, f'batch_{i}_img_{j}.png'), normalize=True)
                    # 保存STN变换后图像
                    vutils.save_image(transformed_images[j], os.path.join(fig_dir, f'batch_{i}_transformed_{j}.png'), normalize=True)
                    # 保存预测mask
                    vutils.save_image(pred[j], os.path.join(fig_dir, f'batch_{i}_pred_{j}.png'), normalize=True)
                    # 保存真实mask
                    vutils.save_image(masks[j], os.path.join(fig_dir, f'batch_{i}_mask_{j}.png'), normalize=True)
    
    avg_dice = np.mean(dice_scores)
    print(f'Average Dice Coefficient: {avg_dice:.4f}')
    
    # 调用plot.py中的函数生成图表
    plot_confusion_matrix(all_targets, all_preds, fig_dir)
    plot_prediction_grids(images_list, masks_list, preds_list, fig_dir)
    plot_confidence_histogram(all_confidences, fig_dir)
    plot_dice_histogram(dice_scores, fig_dir)
    plot_stn_comparison(images_list, transformed_list, fig_dir)
    plot_error_heatmap(masks_list, preds_list, fig_dir)
    
    return avg_dice

if __name__ == '__main__':
    # 数据路径（使用测试集，如果有分割）
    csv_file = 'data/BUSBRA/bus_data.csv'  # 假设包含测试数据，或手动分割
    img_dir = 'data/BUSBRA/Images'
    mask_dir = 'data/BUSBRA/Masks'
    
    transform = get_transforms()
    
    dataset = BUSBRADataset(csv_file, img_dir, mask_dir, transform)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=False)
    
    # 加载模型
    from STN_Att_Unet_model import STN_Att_UNet
    model = STN_Att_UNet(in_ch=1, base_ch=64, use_cbam=True, img_size=256)
    model.load_state_dict(torch.load('stn_att_unet.pth'))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test_model(model, dataloader, device)
