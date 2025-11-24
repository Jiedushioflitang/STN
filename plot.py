import matplotlib.pyplot as plt
import torchvision.utils as vutils
import os
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.cm as mplcm  # 颜色映射
from matplotlib.colors import Normalize  # 归一化
from matplotlib.patches import Rectangle  # 用于叠加

# 轻量样式开关（不依赖 seaborn）
def _use_nice_style():
    try:
        plt.style.use("seaborn-v0_8-darkgrid")
    except Exception:
        try:
            plt.style.use("seaborn-darkgrid")
        except Exception:
            plt.style.use("ggplot")

def plot_training_curves(losses, dice_scores, lrs, fig_dir):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    epochs = list(range(1, len(losses) + 1))
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(epochs, losses, label='Loss', color="tab:blue", lw=2.0, marker="o", ms=3)
    plt.fill_between(epochs, losses, alpha=0.3, color="tab:blue")  # 添加填充阴影
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(frameon=True)
    plt.grid(axis="y", ls="--", alpha=0.3)
    
    plt.subplot(1, 3, 2)
    plt.plot(epochs, dice_scores, label='Dice', color="tab:orange", lw=2.0, marker="s", ms=3)
    plt.fill_between(epochs, dice_scores, alpha=0.3, color="tab:orange")  # 添加填充阴影
    plt.title('Training Dice')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.legend(frameon=True)
    plt.grid(axis="y", ls="--", alpha=0.3)
    
    plt.subplot(1, 3, 3)
    plt.plot(epochs, lrs, label='Learning Rate', color="tab:green", lw=2.0)
    plt.fill_between(epochs, lrs, alpha=0.3, color="tab:green")  # 添加填充阴影
    plt.title('Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('LR')
    plt.legend(frameon=True)
    plt.grid(axis="y", ls="--", alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, 'training_curves.png'), dpi=220)
    plt.close()

def plot_confusion_matrix(all_targets, all_preds, fig_dir):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    cm = confusion_matrix(all_targets, all_preds)
    cm_plot = cm.astype(np.float64)
    row_sum = cm_plot.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    cm_plot = cm_plot / row_sum  # 归一化
    
    total = cm.sum()
    correct = np.trace(cm)
    overall = (correct / total) if total > 0 else 0.0
    
    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm_plot, interpolation='nearest', cmap='viridis')
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    plt.title(f'Confusion Matrix (normalized) | acc={overall*100:.2f}%')
    plt.xticks([0, 1], ['Negative', 'Positive'])
    plt.yticks([0, 1], ['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(os.path.join(fig_dir, 'confusion_matrix.png'), dpi=240, bbox_inches="tight")
    plt.close()

def plot_prediction_grids(images, masks, preds, fig_dir, num_samples=10):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    if len(images) >= num_samples:
        # 选择前num_samples个样本
        sample_images = images[:num_samples]
        sample_masks = masks[:num_samples]
        sample_preds = preds[:num_samples]
        
        # 创建网格：每行显示一个样本的图像、掩码、预测、叠加
        fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))
        for i in range(num_samples):
            # 输入图像
            img = sample_images[i].permute(1, 2, 0).cpu().numpy()
            axes[i, 0].imshow(img.squeeze(), cmap='gray')
            axes[i, 0].set_title(f'Sample {i+1}: Input Image')
            axes[i, 0].axis('off')
            
            # 真实掩码
            mask = sample_masks[i].permute(1, 2, 0).cpu().numpy().squeeze()
            axes[i, 1].imshow(mask, cmap='gray')
            axes[i, 1].set_title('Ground Truth Mask')
            axes[i, 1].axis('off')
            
            # 预测掩码
            pred = sample_preds[i].permute(1, 2, 0).cpu().numpy().squeeze()
            axes[i, 2].imshow(pred, cmap='gray')
            axes[i, 2].set_title('Predicted Mask')
            axes[i, 2].axis('off')
            
            # 叠加图像：真实绿色，预测红色，叠加黄色
            overlay = np.zeros((*mask.shape, 3))
            overlay[..., 1] = mask  # 绿色真实
            overlay[..., 0] = pred  # 红色预测
            axes[i, 3].imshow(overlay, alpha=0.7)
            axes[i, 3].set_title('Overlay (GT Green, Pred Red)')
            axes[i, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'segmentation_results_grid.png'), dpi=220, bbox_inches="tight")
        plt.close()

def plot_confidence_histogram(all_confidences, fig_dir):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    plt.figure(figsize=(9, 5.2))
    plt.hist(all_confidences, bins=50, alpha=0.7, color="#1f77b4", density=True, edgecolor="white")
    mean_conf = np.mean(all_confidences)
    median_conf = np.median(all_confidences)
    plt.axvline(mean_conf, color='red', linestyle='--', label=f'Mean: {mean_conf:.3f}')
    plt.axvline(median_conf, color='orange', linestyle='--', label=f'Median: {median_conf:.3f}')
    plt.title('Confidence Histogram')
    plt.xlabel('Confidence')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(axis="y", ls="--", alpha=0.3)
    plt.savefig(os.path.join(fig_dir, 'confidence_histogram.png'), dpi=220, bbox_inches="tight")
    plt.close()

# 新函数：Dice系数分布直方图
def plot_dice_histogram(dice_scores, fig_dir):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.hist(dice_scores, bins=20, alpha=0.7, color="tab:purple", edgecolor="white", density=True)
    mean_dice = np.mean(dice_scores)
    plt.axvline(mean_dice, color='red', linestyle='--', label=f'Mean Dice: {mean_dice:.3f}')
    plt.title('Dice Coefficient Distribution')
    plt.xlabel('Dice Score')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(axis="y", ls="--", alpha=0.3)
    plt.savefig(os.path.join(fig_dir, 'dice_histogram.png'), dpi=220, bbox_inches="tight")
    plt.close()

# 新函数：STN变换前后对比网格
def plot_stn_comparison(original_images, transformed_images, fig_dir, num_samples=10):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    if len(original_images) >= num_samples:
        fig, axes = plt.subplots(num_samples, 2, figsize=(8, 4 * num_samples))
        for i in range(num_samples):
            # 原始图像
            orig = original_images[i].permute(1, 2, 0).cpu().numpy().squeeze()
            axes[i, 0].imshow(orig, cmap='gray')
            axes[i, 0].set_title(f'Sample {i+1}: Original')
            axes[i, 0].axis('off')
            
            # 变换后图像
            trans = transformed_images[i].permute(1, 2, 0).cpu().numpy().squeeze()
            axes[i, 1].imshow(trans, cmap='gray')
            axes[i, 1].set_title('STN Transformed')
            axes[i, 1].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'stn_comparison_grid.png'), dpi=220, bbox_inches="tight")
        plt.close()

# 新函数：预测误差热力图（差异绝对值）
def plot_error_heatmap(masks, preds, fig_dir, num_samples=5):
    _use_nice_style()
    os.makedirs(fig_dir, exist_ok=True)
    if len(masks) >= num_samples:
        fig, axes = plt.subplots(1, num_samples, figsize=(5 * num_samples, 5))
        for i in range(num_samples):
            mask = masks[i].permute(1, 2, 0).cpu().numpy().squeeze()
            pred = preds[i].permute(1, 2, 0).cpu().numpy().squeeze()
            error = np.abs(mask - pred)
            im = axes[i].imshow(error, cmap='hot', vmin=0, vmax=1)
            axes[i].set_title(f'Sample {i+1} Error Map')
            axes[i].axis('off')
        plt.colorbar(im, ax=axes, shrink=0.8)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'error_heatmap.png'), dpi=220, bbox_inches="tight")
        plt.close()
