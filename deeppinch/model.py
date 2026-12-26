# Architecture based on https://github.com/LeeJunHyun/Image_Segmentation/blob/master/network.py
"""
The segmentation model (an attention U-Net) and the function that loads
trained weights into it.
"""

import os
from collections import OrderedDict
import torch
import torch.nn as nn


# region: Architecture

class ConvLayer(nn.Module):
    def __init__(self, ch_in, ch_out, dropout=False):
        super().__init__()
        dropout = nn.Dropout(p=0.3) if dropout else nn.Identity()

        self.conv = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=1, padding=1, bias=True),
            nn.InstanceNorm2d(ch_out),
            nn.ReLU(),
            dropout,
        )

    def forward(self, x):
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(self, ch_in, ch_out, add_skip=False, dropout=True):
        super().__init__()
        self.add_skip = add_skip
        self.conv1 = ConvLayer(ch_in, ch_out, dropout=dropout)

        self.main_conv = nn.Sequential(
            ConvLayer(ch_out, ch_out, dropout=dropout),
            ConvLayer(ch_out, ch_out, dropout=dropout),
        )
        self.conv_end = ConvLayer(ch_out, ch_out, dropout=False)

    def forward(self, x):
        x = self.conv1(x)
        bx = self.main_conv(x)
        if self.add_skip:
            bx = bx + x
        x = self.conv_end(bx)
        return x


class UpBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            ConvLayer(ch_in, ch_out, dropout=False),
            nn.InstanceNorm2d(ch_out),
            nn.ReLU(),
        )

    def forward(self, x):
        x = self.up(x)
        return x


class Attention_block(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(F_int),
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.InstanceNorm2d(1),
            nn.Sigmoid(),
        )

        self.relu = nn.ReLU()

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class AttU_Net(nn.Module):
    def __init__(self, img_ch=1, output_ch=1, add_skip=True, dropout=True):
        super(AttU_Net, self).__init__()

        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.e_conv1 = ConvBlock(ch_in=img_ch, ch_out=64, add_skip=add_skip, dropout=dropout)
        self.e_conv2 = ConvBlock(ch_in=64, ch_out=128, add_skip=add_skip, dropout=dropout)
        self.e_conv3 = ConvBlock(ch_in=128, ch_out=256, add_skip=add_skip, dropout=dropout)
        self.e_conv4 = ConvBlock(ch_in=256, ch_out=512, add_skip=add_skip, dropout=dropout)
        self.e_conv5 = ConvBlock(ch_in=512, ch_out=1024, add_skip=add_skip, dropout=dropout)

        self.up5 = UpBlock(ch_in=1024, ch_out=512)
        self.att5 = Attention_block(F_g=512, F_l=512, F_int=256)
        self.d_conv5 = ConvBlock(ch_in=1024, ch_out=512, add_skip=add_skip, dropout=dropout)

        self.up4 = UpBlock(ch_in=512, ch_out=256)
        self.att4 = Attention_block(F_g=256, F_l=256, F_int=128)
        self.d_conv4 = ConvBlock(ch_in=512, ch_out=256, add_skip=add_skip, dropout=dropout)

        self.up3 = UpBlock(ch_in=256, ch_out=128)
        self.att3 = Attention_block(F_g=128, F_l=128, F_int=64)
        self.d_conv3 = ConvBlock(ch_in=256, ch_out=128, add_skip=add_skip, dropout=dropout)

        self.up2 = UpBlock(ch_in=128, ch_out=64)
        self.att2 = Attention_block(F_g=64, F_l=64, F_int=32)
        self.d_conv2 = ConvBlock(ch_in=128, ch_out=64, add_skip=add_skip, dropout=dropout)

        self.h_conv_1x1 = nn.Conv2d(64, output_ch, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        # encoding path
        x1 = self.e_conv1(x)

        x2 = self.Maxpool(x1)
        x2 = self.e_conv2(x2)

        x3 = self.Maxpool(x2)
        x3 = self.e_conv3(x3)

        x4 = self.Maxpool(x3)
        x4 = self.e_conv4(x4)

        x5 = self.Maxpool(x4)
        x5 = self.e_conv5(x5)

        d5 = self.up5(x5)
        x4 = self.att5(g=d5, x=x4)
        d5 = torch.cat((x4, d5), dim=1)
        d5 = self.d_conv5(d5)

        d4 = self.up4(d5)
        x3 = self.att4(g=d4, x=x3)
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.d_conv4(d4)

        d3 = self.up3(d4)
        x2 = self.att3(g=d3, x=x2)
        d3 = torch.cat((x2, d3), dim=1)
        d3 = self.d_conv3(d3)

        d2 = self.up2(d3)
        x1 = self.att2(g=d2, x=x1)
        d2 = torch.cat((x1, d2), dim=1)
        d2 = self.d_conv2(d2)

        d1 = self.h_conv_1x1(d2)

        return d1

# endregion: Architecture


# region: Weight loading

def load_model(weights_path: str, device: torch.device = None) -> nn.Module:
    """
    Builds the model and loads trained weights from disk.

    Raises:
        FileNotFoundError: if weights_path is missing or doesn't point to a real file.
    """
    if not weights_path or not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Model weights not found: {weights_path!r}. "
            "See data/README.md for where to get them."
        )

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = AttU_Net(img_ch=1, output_ch=1, add_skip=False, dropout=True)

    state_dict = torch.load(weights_path, weights_only=True, map_location=device)
    try:
        model.load_state_dict(state_dict)
    except RuntimeError:
        # Common cause: the weights were saved from a model wrapped in
        # nn.DataParallel, which prefixes every key with "module.".
        stripped = OrderedDict(
            (k[len('module.'):] if k.startswith('module.') else k, v)
            for k, v in state_dict.items()
        )
        model.load_state_dict(stripped)

    print(f"Model weights loaded from: {weights_path}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model

# endregion: Weight loading
