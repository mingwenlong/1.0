import math
import numpy as np
import torch
import torch.nn as nn

import math
import numpy as np
import torch
import torch.nn as nn

def autopad(k, p=None):  # kernel, padding
    # Pad to 'same'
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]  # auto-pad
    return p


class CBL(nn.Module):
    # Standard convolution: conv + BN + LeakyReLU
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):  # ch_in, ch_out, kernel, stride, padding, groups
        super(CBL, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.LRL = nn.LeakyReLU()

    def forward(self, x):  
        return self.LRL(self.bn(self.conv(x)))

class ELAN(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ELAN, self).__init__()
        # 第一个CBL
        self.cbl1 = CBL(in_channels, out_channels, 1, 1)
        # 第二个CBL
        self.cbl2 = CBL(out_channels, out_channels, 3, 1)
        # 第三个CBL
        self.cbl3 = CBL(out_channels, out_channels, 3, 1)
        # 第四个CBL
        self.cbl4 = CBL(out_channels, out_channels, 3, 1)
        # 第五个CBL，用于最终输出
        self.cbl_out = CBL(out_channels * 4, out_channels, 1, 1)  # 通道数是4倍

    def forward(self, x):
        # 流程图的左侧支路
        x1 = self.cbl1(x)
        # 流程图的第二条支路
        x2 = self.cbl2(x1)
        # 流程图的第三条支路
        x3 = self.cbl3(x2)
        # 流程图的第四条支路
        x4 = self.cbl4(x3)
        # Concatenation操作，拼接所有支路的输出
        x_concat = torch.cat([x1, x2, x3, x4], dim=1)
        # 最后的CBL模块处理拼接后的特征图
        out = self.cbl_out(x_concat)
        return out
class Conv(nn.Module):
    # Standard convolution 标准卷积：conv+BN+hardswish
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super(Conv, self).__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.Hardswish() if act else nn.Identity()

    def forward(self, x):  # 网络的执行顺序是根据 forward 函数来决定的
        return self.act(self.bn(self.conv(x)))

    def fuseforward(self, x):
        return self.act(self.conv(x))

# 空间金字塔池化
class SP(nn.Module):
    # Spatial pyramid pooling layer used in YOLOv3-SPP
    def __init__(self, c1, c2, k=(5, 9, 13)):
        super(SP, self).__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))

class SPPCSPC(nn.Module):
    def __init__(self, in_channels, cbl1_out_channels, cbl2_out_channels, sp_out_channels, cbl3_out_channels, cbl4_out_channels):
        super(SPPCSPC, self).__init__()
        self.cbl1 = CBL(in_channels, cbl1_out_channels, 1, 1)  # 第一个 CBL 模块
        self.cbl2 = CBL(in_channels, cbl2_out_channels, 1, 1)  # 第二个 CBL 模块
        self.sp = SP(cbl2_out_channels, sp_out_channels)  # SP 模块
        self.cbl3 = CBL(cbl1_out_channels + 3*sp_out_channels, cbl3_out_channels, 1, 1)  # 第三个 CBL 模块
        self.cbl4 = CBL(cbl2_out_channels + cbl3_out_channels, cbl4_out_channels, 1, 1)  # 第五个 CBL 模块

    def forward(self, x):
        x1 = self.cbl1(x)  # 经过第一个 CBL 模块
        x2 = self.cbl2(x)  # 经过第二个 CBL 模块
        sp1 = self.sp(x2)  # 经过 SP 模块
        x3 = self.cbl3(torch.cat([x1, sp1, sp1, sp1], dim=1))
        x4 = self.cbl4(torch.cat([x1, x3], dim=1))
        return x4

# 定义UP模块
class UP(nn.Module):
    def __init__(self, c1, c2):
        super(UP, self).__init__()
        self.cbl = CBL(c1, c2, 1, 1)  # 1x1 卷积层
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')  # 上采样操作

    def forward(self, x):
        x = self.cbl(x)
        return self.upsample(x)
# 定义残差模块
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            residual = self.downsample(x)
        
        out += residual
        out = self.relu(out)
        
        return out
# 定义CA模块
class CA(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super(CA, self).__init__()
        self.in_channels = in_channels
        self.reduction = reduction
        self.conv1 = nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(in_channels // reduction)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        residual = x
        
        # X方向平均池化
        x_avg_pool = torch.mean(x, dim=2, keepdim=True)  # C x 1 x W
        
        # Y方向平均池化
        y_avg_pool = torch.mean(x, dim=3, keepdim=True)  # C x H x 1
        #调整y_avg_pool
        y_avg_pool = y_avg_pool.permute(0, 1, 3, 2)
        # 连接和卷积
        xy_cat = torch.cat((x_avg_pool, y_avg_pool), dim=3)  # C x 1 x (W+H)

        xy_cat = self.conv1(xy_cat)
        xy_cat = self.bn1(xy_cat)
        xy_cat = self.relu(xy_cat)
        
        # 分裂
        x_part, y_part = torch.split(xy_cat, [x.size(3), x.size(2)], dim=3)
        
        # 卷积和Sigmoid
        x_weight = self.sigmoid(self.conv2(x_part))
        y_weight = self.sigmoid(self.conv2(y_part)).permute(0, 1, 3, 2)
        # 重新加权
        out = residual * x_weight * y_weight
        
        return out

# 定义包含残差模块和CA模块的整体网络
class ResidualCA(nn.Module):
    def __init__(self, in_channels = 64, out_channels = 64, reduction=4):
        super(ResidualCA, self).__init__()
        self.residual_block = ResidualBlock(in_channels, out_channels)
        self.ca = CA(out_channels, reduction)

    def forward(self, x):
        x = self.residual_block(x)
        x = self.ca(x)
        return x


# CSE模块
class CSE(nn.Module):
    def __init__(self):
        super(CSE, self).__init__()
        
        # 定义卷积层
        self.convR = nn.Conv2d(1, 5, kernel_size=1, padding=0)
        self.convG = nn.Conv2d(1, 5, kernel_size=1, padding=0)
        self.convB = nn.Conv2d(1, 5, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels=1, out_channels=5, kernel_size=1, padding=0)
        self.convFe1 = nn.Conv2d(in_channels=20, out_channels=10, kernel_size=1, padding=0)
        self.convFe2 = nn.Conv2d(in_channels=10, out_channels=2, kernel_size=1, padding=0)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=15, kernel_size=1, padding=0)
        self.conv_end1 = nn.Conv2d(in_channels=15, out_channels=15, kernel_size=1, padding=0)
        self.conv_end2 = nn.Conv2d(in_channels=5, out_channels=5, kernel_size=1, padding=0)
        # 池化层
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.max_pool = nn.AdaptiveMaxPool2d((1, 1))
        
        # 用于处理连接特征的多层感知机（MLP）
        self.mlp = nn.Sequential(
            nn.Linear(40, 64),  # 假设特征图尺寸已减少并连接
            nn.ReLU(),
            nn.Linear(64, 20)
        )
        
        # 元素级操作设置
        self.elementwise_add = lambda x, y: x + y
        
        # 最终的卷积层
        self.final_conv = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        
        # 通道注意力（简单版本）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, 32, kernel_size=1),
            nn.Sigmoid()
        )
        self.ca = ResidualCA(in_channels = 20 , out_channels= 6)

    def forward(self, x1, x2):
        # 初始卷积
        r_channel = x1[:, 0:1, :, :]  # 形状 [1, 1, 512, 512]
        g_channel = x1[:, 1:1+1, :, :]  # 形状 [1, 1, 512, 512]
        b_channel = x1[:, 2:2+1, :, :]  # 形状 [1, 1, 512, 512]
        
        r_conv = self.convR(r_channel)  # 形状 [1, 5, 512, 512]
        g_conv = self.convG(g_channel)  # 形状 [1, 5, 512, 512]
        b_conv = self.convB(b_channel)  # 形状 [1, 5, 512, 512]
        
        
        x1_conv = torch.cat([r_conv, g_conv, b_conv], dim=1)
        x2_conv = self.conv2(x2)
        # print("x1.shape,x1_conv.shape:", x1.shape,x1_conv.shape)
        # print("x2.shape,x2_conv.shape:", x2.shape,x2_conv.shape)
        #x1,x2各自连接
        x1_matR = r_conv * r_channel
        x1_matG = g_conv * g_channel
        x1_matB = b_conv * b_channel
        x1_mat = torch.cat([x1_matR, x1_matG, x1_matB], dim=1)
        x2_mat = x2_conv * x2
        # print("x1_mat.shape,x2_mat.shape", x1_mat.shape,x2_mat.shape)
        # 连接
        Fe = torch.cat((x1_mat , x2_mat), dim=1)
        # 池化
        Fe_max = self.max_pool(Fe)
        Fe_avg = self.avg_pool(Fe)

        #池化后相加
        Fe_add = torch.cat((Fe_avg , Fe_max), dim=1)

        # 连接和MLP
        features = self.mlp(Fe_add.view(Fe_add.size(0), -1))
        
        # 分割mlp特征层
        total_channels = features.size(1)//4
        splits = torch.split(features, total_channels, dim=1)
        splits_RGB = torch.cat(splits[0:3], dim=1)
        splits_I = splits[3]
        #splits_RGB = splits_RGB.view(1, 3, 512, 512) 
        #splits_I = splits_I.view(1, 3, 512, 512) 
        splits_RGB_expanded = splits_RGB.unsqueeze(2).unsqueeze(3).expand(-1, -1, 512, 512)
        splits_I_expanded = splits_I.unsqueeze(2).unsqueeze(3).expand(-1, -1, 512, 512)
        #尾巴部分的构建
        x = torch.relu(self.convFe1(Fe))
        S = torch.sigmoid(self.convFe2(x))
        splitsW= torch.split(S, S.size(1) // 2, dim=1)
        Ws_RGB = torch.cat(splitsW[0:1], dim=1)
        Ws_IR = splitsW[1]
        # print("Ws_RGB.shape, Ws_IR.shape:", Ws_RGB.shape, Ws_IR.shape)
        # print("x1_mat.shape, x2_mat.shape:", x1_mat.shape, x2_mat.shape)
        # 计算 RGB_out
        RGB_out = (splits_RGB_expanded * x1_mat) + (Ws_RGB * x1_mat)
        #扩展x1, x2
        r_expanded = r_channel.expand(-1, 5, -1, -1)  # 形状 [1, 5, 512, 512]
        g_expanded = g_channel.expand(-1, 5, -1, -1)  # 形状 [1, 5, 512, 512]
        b_expanded = b_channel.expand(-1, 5, -1, -1)  # 形状 [1, 5, 512, 512]
        x1 = torch.cat([r_expanded, g_expanded, b_expanded], dim=1)  # 形状 [1, 15, 512, 512]
        x2 = x2.expand(-1, 5, -1, -1)
        # 计算 IR_out
        IR_out = (splits_I_expanded * x2_mat) + (Ws_IR * x2_mat)
        # print("RGB_out.shape, x1.shape:", RGB_out.shape, x1.shape)
        # print("IR_out.shape, x2.shape:", IR_out.shape, x2.shape)
        IR_out = self.conv_end2(IR_out + x2)
        RGB_out = self.conv_end1(RGB_out + x1)
        
        out = torch.cat((RGB_out, IR_out), dim=1)
        # print("out_shape:",out.shape)
        out = self.ca(out)
        
        return out



