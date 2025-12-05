import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.archs.BSRN_arch import BSRN

class CG(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super(CG, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.gelu(self.conv(x))

class UP(nn.Module):
    def __init__(self, in_channels, out_channels,kernel_size=3,size=(512,512)):
        super(UP, self).__init__()
        # 定义 CG 单元
        self.cg = CG(in_channels, out_channels,kernel_size)
        # 定义上采样操作，这里默认使用最近邻上采样
        self.upsample = nn.Upsample(size=size, mode='bilinear', align_corners=True)

    def forward(self, x):
        x = self.cg(x)
        x = self.upsample(x)
        return x


class ELAN_CG(nn.Module):
    def __init__(self, in_channels, out_channels, num_layers=5):
        super(ELAN_CG, self).__init__()

        self.first_branch_conv=CG(in_channels, out_channels,kernel_size=1,padding=0)
        
        self.initial_conv = CG(in_channels, out_channels,kernel_size=1,padding=0)

        layers = [self.initial_conv]
        
        for _ in range(num_layers):
            layers.append(CG(out_channels, out_channels))
        self.layers = nn.ModuleList(layers)
        self.concat_conv = CG(out_channels * (num_layers + 2), out_channels)

    def forward(self, x):

        y=self.first_branch_conv(x)
        outputs = [y]

        for layer in self.layers:
            x = layer(x)
            outputs.append(x)
        x = torch.cat(outputs, dim=1)
        x = self.concat_conv(x)
        return x

# 定义编码器网络
class Encoder(nn.Module):
    def __init__(self, in_channels, mid_channels, high_channels,out_channels, cal_channels,num_layers=4):
        super(Encoder, self).__init__()
        self.low_level_conv = CG(in_channels, cal_channels)
        self.mid_level_conv = CG(mid_channels, cal_channels,kernel_size=3)
        self.high_level_up1 = UP(high_channels, cal_channels,kernel_size=3,size=(32,32))
        self.elan_cg1 = ELAN_CG(cal_channels*2, cal_channels, num_layers)
        self.high_level_up2 = UP(cal_channels, cal_channels,size=(64,64))
        self.elan_cg2 = ELAN_CG(cal_channels*2, out_channels, num_layers)

    def forward(self, low_level, mid_level, high_level):
        low_level_feat = self.low_level_conv(low_level)
        mid_level_feat = self.mid_level_conv(mid_level)
        
        high_level_feat = self.high_level_up1(high_level)
        concat1 = torch.cat([mid_level_feat, high_level_feat], dim=1)
        concat1 = self.elan_cg1(concat1)

        high_level_feat = self.high_level_up2(concat1)
        concat2 = torch.cat([low_level_feat, high_level_feat], dim=1)
        output = self.elan_cg2(concat2)

        return output

class Decoder(nn.Module):
    def __init__(self,out_channels):
        super(Decoder, self).__init__()
        self.bsrn=BSRN(out_channels)
    def forward(self,input):
        output=self.bsrn(input)
        return output
class FPNSR(nn.Module):
    def __init__(self, in_channels, mid_channels, high_channels,out_channels, cal_channels,num_layers=4):
        super(FPNSR, self).__init__()
        self.encoder=Encoder(in_channels, mid_channels, high_channels,out_channels, cal_channels,num_layers=num_layers)
        self.decoder=Decoder(out_channels)
    def forward(self, low_level, mid_level, high_level):
        en=self.encoder(low_level, mid_level, high_level)
        output=self.decoder(en)
        return output