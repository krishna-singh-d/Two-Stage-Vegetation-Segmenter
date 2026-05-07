import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import torch.nn.functional as F

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class MobileNetV2_UNet(nn.Module):
    """
    A lightweight U-Net architecture using MobileNetV2 as the backbone encoder.
    This structure is chosen specifically to keep parameter count low, helping
    us meet the strict <50ms inference time constraint when running both models sequentially.
    """
    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        
        # Encoder (MobileNetV2)
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights).features
        
        # Extract features from specific layers to build the skip connections
        self.enc1 = backbone[0:2]   # 16 channels, 1/2 resolution
        self.enc2 = backbone[2:4]   # 24 channels, 1/4 resolution
        self.enc3 = backbone[4:7]   # 32 channels, 1/8 resolution
        self.enc4 = backbone[7:14]  # 96 channels, 1/16 resolution
        self.enc5 = backbone[14:-1] # 320 channels, 1/32 resolution
        
        # Decoder
        self.up4 = nn.ConvTranspose2d(320, 96, 2, stride=2)
        self.dec4 = DoubleConv(192, 96) # 96 + 96
        
        self.up3 = nn.ConvTranspose2d(96, 32, 2, stride=2)
        self.dec3 = DoubleConv(64, 32) # 32 + 32
        
        self.up2 = nn.ConvTranspose2d(32, 24, 2, stride=2)
        self.dec2 = DoubleConv(48, 24) # 24 + 24
        
        self.up1 = nn.ConvTranspose2d(24, 16, 2, stride=2)
        self.dec1 = DoubleConv(32, 16) # 16 + 16
        
        # Final output layers
        self.up_final = nn.ConvTranspose2d(16, 16, 2, stride=2)
        self.out_conv = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        # Encoder forward
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)
        
        # Decoder forward with skip connections
        d4 = self.up4(e5)
        diffY = e4.size()[2] - d4.size()[2]
        diffX = e4.size()[3] - d4.size()[3]
        d4 = F.pad(d4, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        d4 = torch.cat([e4, d4], dim=1)
        d4 = self.dec4(d4)
        
        d3 = self.up3(d4)
        diffY = e3.size()[2] - d3.size()[2]
        diffX = e3.size()[3] - d3.size()[3]
        d3 = F.pad(d3, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        d3 = torch.cat([e3, d3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        diffY = e2.size()[2] - d2.size()[2]
        diffX = e2.size()[3] - d2.size()[3]
        d2 = F.pad(d2, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        d2 = torch.cat([e2, d2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        diffY = e1.size()[2] - d1.size()[2]
        diffX = e1.size()[3] - d1.size()[3]
        d1 = F.pad(d1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        d1 = torch.cat([e1, d1], dim=1)
        d1 = self.dec1(d1)
        
        out = self.up_final(d1)
        out = self.out_conv(out)
        
        return out
