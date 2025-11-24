import torch
import torch.nn as nn
import torch.nn.functional as F

# 包含两个Conv层、BatchNorm和ReLU的卷积块
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)
    
# SE块   
class SEBlock(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_ch, in_ch // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(in_ch // reduction, in_ch, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

class ChannelAttention(nn.Module):
    def __init__(self, in_ch, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch // reduction, in_ch, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        attn = self.conv(x_cat)
        return self.sigmoid(attn)

# 结合通道和空间注意力的CBAM块
class CBAMBlock(nn.Module):
    def __init__(self, in_ch, reduction=16, spatial_kernel=7):
        super().__init__()
        self.ca = ChannelAttention(in_ch, reduction=reduction)
        self.sa = SpatialAttention(kernel_size=spatial_kernel)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x

# 空间变换网络 (STN) 模块
class STNModule(nn.Module):
    def __init__(self, in_ch=1, img_size=256):
        super().__init__()
        # 定位网络
        self.localization = nn.Sequential(
            nn.Conv2d(in_ch, 8, kernel_size=7, stride=2, padding=3),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2),  # -> 8 x 64 x 64

            nn.Conv2d(8, 16, kernel_size=5, stride=2, padding=2),
            nn.ReLU(True),
            nn.MaxPool2d(2, stride=2),  # -> 16 x 16 x 16

            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),  # -> 32 x 8 x 8
        )

        # 计算 flatten 大小
        self.localization_out_dim = 32 * (img_size // (2*2*2*2)) * (img_size // (2*2*2*2))
        # 这里 img_size=256 -> 256/16=16 -> 32*16*16=8192

        self.fc_loc = nn.Sequential(
            nn.Linear(self.localization_out_dim, 64),
            nn.ReLU(True),
            nn.Linear(64, 6)
        )

        # 初始化为单位仿射变换
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float)
        )

    def forward(self, x):
        xs = self.localization(x)
        xs = xs.view(xs.size(0), -1)
        theta = self.fc_loc(xs)             # (B, 6)
        theta = theta.view(-1, 2, 3)        # (B, 2, 3)

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        x_transformed = F.grid_sample(x, grid, align_corners=False)
        return x_transformed

# 带有可选CBAM注意力的UNet主干
class UNetBackbone(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, use_cbam=True):
        super().__init__()
        self.use_cbam = use_cbam

        # 编码器
        self.conv1 = ConvBlock(in_ch, base_ch)
        self.cbam1 = CBAMBlock(base_ch) if use_cbam else nn.Identity()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = ConvBlock(base_ch, base_ch*2)
        self.cbam2 = CBAMBlock(base_ch*2) if use_cbam else nn.Identity()
        self.pool2 = nn.MaxPool2d(2)

        self.conv3 = ConvBlock(base_ch*2, base_ch*4)
        self.cbam3 = CBAMBlock(base_ch*4) if use_cbam else nn.Identity()
        self.pool3 = nn.MaxPool2d(2)

        self.conv4 = ConvBlock(base_ch*4, base_ch*8)
        self.cbam4 = CBAMBlock(base_ch*8) if use_cbam else nn.Identity()
        self.pool4 = nn.MaxPool2d(2)

        self.conv5 = ConvBlock(base_ch*8, base_ch*16)
        self.cbam5 = CBAMBlock(base_ch*16) if use_cbam else nn.Identity()

        # 解码器
        self.up4 = nn.ConvTranspose2d(base_ch*16, base_ch*8, kernel_size=2, stride=2)
        self.conv_up4 = ConvBlock(base_ch*16, base_ch*8)

        self.up3 = nn.ConvTranspose2d(base_ch*8, base_ch*4, kernel_size=2, stride=2)
        self.conv_up3 = ConvBlock(base_ch*8, base_ch*4)

        self.up2 = nn.ConvTranspose2d(base_ch*4, base_ch*2, kernel_size=2, stride=2)
        self.conv_up2 = ConvBlock(base_ch*4, base_ch*2)

        self.up1 = nn.ConvTranspose2d(base_ch*2, base_ch, kernel_size=2, stride=2)
        self.conv_up1 = ConvBlock(base_ch*2, base_ch)

        self.out_conv = nn.Conv2d(base_ch, 1, kernel_size=1)

    def forward(self, x):
        # 编码器
        x1 = self.conv1(x)
        x1 = self.cbam1(x1)
        p1 = self.pool1(x1)

        x2 = self.conv2(p1)
        x2 = self.cbam2(x2)
        p2 = self.pool2(x2)

        x3 = self.conv3(p2)
        x3 = self.cbam3(x3)
        p3 = self.pool3(x3)

        x4 = self.conv4(p3)
        x4 = self.cbam4(x4)
        p4 = self.pool4(x4)

        x5 = self.conv5(p4)
        x5 = self.cbam5(x5)

        # 解码器
        u4 = self.up4(x5)
        u4 = torch.cat([u4, x4], dim=1)
        u4 = self.conv_up4(u4)

        u3 = self.up3(u4)
        u3 = torch.cat([u3, x3], dim=1)
        u3 = self.conv_up3(u3)

        u2 = self.up2(u3)
        u2 = torch.cat([u2, x2], dim=1)
        u2 = self.conv_up2(u2)

        u1 = self.up1(u2)
        u1 = torch.cat([u1, x1], dim=1)
        u1 = self.conv_up1(u1)

        out = self.out_conv(u1)  # logits
        return out

# 带有STN和注意力机制的UNet模型
class STN_Att_UNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, use_cbam=True, img_size=256):
        super().__init__()
        self.stn = STNModule(in_ch=in_ch, img_size=img_size)
        self.unet = UNetBackbone(in_ch=in_ch, base_ch=base_ch, use_cbam=use_cbam)

    def forward(self, x):
        x_transformed = self.stn(x)
        logits = self.unet(x_transformed)
        return logits, x_transformed  # 方便可视化 STN 前后的图像
