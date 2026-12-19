# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F

from .drconv import DRConv2d, HistDRConv2d
from .hist import get_hist, get_hist_conv, pack_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, padding_mode='reflect'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class DRDoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None, **kargs):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.double_conv = nn.Sequential(
            DRConv2d(in_channels, mid_channels, kernel_size=3, region_num=REGION_NUM_, padding=1, **kargs),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            DRConv2d(mid_channels, out_channels, kernel_size=3, region_num=REGION_NUM_, padding=1, **kargs),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        assert len(DRCONV_POSITION_) == 2
        assert DRCONV_POSITION_[0] or DRCONV_POSITION_[1]
        if DRCONV_POSITION_[0] == 0:
            print('[ WARN ] Use Conv in DRDoubleConv[0] instead of DRconv.')
            self.double_conv[0] = nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1)
        if DRCONV_POSITION_[1] == 0:
            print('[ WARN ] Use Conv in DRDoubleConv[3] instead of DRconv.')
            self.double_conv[3] = nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, x):
        res = self.double_conv(x)
        self.guide_features = []
        if DRCONV_POSITION_[0]:
            self.guide_features.append(self.double_conv[0].guide_feature)
        if DRCONV_POSITION_[1]:
            self.guide_features.append(self.double_conv[3].guide_feature)
        return res
        

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True, **kargs):
        super().__init__()
        self.up = nn.Upsample(scale_factor=DOWN_RATIO_, mode='bilinear', align_corners=True)
        self.conv = DRDoubleConv(in_channels, out_channels, in_channels // 2)

    def forward(self, x1, x2, histmap):
        """
        histmap: shape [bs, c * n_bins, h, w]
        """
        x1 = self.up(x1)

        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])

        x = torch.cat([x2, x1, histmap], dim=1)
        res = self.conv(x)
        self.guide_features = self.conv.guide_features
        return res


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(DOWN_RATIO_),
            DRDoubleConv(in_channels, out_channels, in_channels // 2)
        )

    def forward(self, x, histmap=None):
        return self.maxpool_conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class HistUNet(nn.Module):
    def __init__(self,
                 in_channels=3,
                 out_channels=3,
                 bilinear=True,
                 n_bins=8,
                 channel_nums=None,
                 region_num=8,
                 conv_type='drconv',
                 down_ratio=1,
                 drconv_position=[1, 1],
                 ):
        super().__init__()
        C_NUMS = [4, 8, 16, 32, 64]
        if channel_nums:
            C_NUMS = channel_nums
        self.maxpool = nn.MaxPool2d(2)
        self.n_bins = n_bins

        global REGION_NUM_, CONV_TYPE_, DOWN_RATIO_, DRCONV_POSITION_
        REGION_NUM_ = region_num
        CONV_TYPE_ = conv_type
        DOWN_RATIO_ = down_ratio
        DRCONV_POSITION_ = drconv_position

        self.hist_conv = get_hist_conv(n_bins, down_ratio)

        factor = 2 if bilinear else 1
        self.inc = DoubleConv(in_channels, C_NUMS[0])
        extra_c_num = n_bins * in_channels

        kargs = {}

        encoder_extra_c_num = 0

        self.down1 = Down(C_NUMS[0] + encoder_extra_c_num, C_NUMS[1])
        self.down2 = Down(C_NUMS[1] + encoder_extra_c_num, C_NUMS[2])
        self.down3 = Down(C_NUMS[2] + encoder_extra_c_num, C_NUMS[3])
        self.down4 = Down(C_NUMS[3] + encoder_extra_c_num, C_NUMS[4] // factor)

        self.up1 = Up(C_NUMS[4] + extra_c_num, C_NUMS[3] // factor, bilinear, **kargs)
        self.up2 = Up(C_NUMS[3] + extra_c_num, C_NUMS[2] // factor, bilinear, **kargs)
        self.up3 = Up(C_NUMS[2] + extra_c_num, C_NUMS[1] // factor, bilinear, **kargs)
        self.up4 = Up(C_NUMS[1] + extra_c_num, C_NUMS[0], bilinear, **kargs)
        self.outc = OutConv(C_NUMS[0], out_channels)

    def forward(self, x):
        # get histograms
        # (`get_hist` return shape: n_bins, bs, c, h, w).
        histmap = get_hist(x, self.n_bins)

        bs = x.shape[0]
        histmap = pack_tensor(histmap, self.n_bins).detach()  # out: [bs * c, n_bins, h, w]
        hist_down2 = self.hist_conv(histmap)
        hist_down4 = self.hist_conv(hist_down2)
        hist_down8 = self.hist_conv(hist_down4)

        # [bs * c, b_bins, h, w] -> [bs, c*b_bins, h, w]
        for item in [histmap, hist_down2, hist_down4, hist_down8]:
            item.data = item.reshape(bs, -1, *item.shape[-2:])

        # forward
        encoder_hists = [None, ] * 4

        x1 = self.inc(x)
        x2 = self.down1(x1, encoder_hists[0])  # x2: 16
        x3 = self.down2(x2, encoder_hists[1])  # x3: 24
        x4 = self.down3(x3, encoder_hists[2])  # x4: 32
        x5 = self.down4(x4, encoder_hists[3])  # x5: 32

        # always apply hist in decoder:
        x = self.up1(x5, x4, hist_down8)  # [x5, x4]: 32 + 32
        x = self.up2(x, x3, hist_down4)  # [x4, x3]:
        x = self.up3(x, x2, hist_down2)
        x = self.up4(x, x1, histmap)

        self.guide_features = [layer.guide_features for layer in [
            self.up1,
            self.up2,
            self.up3,
            self.up4,
        ]]

        logits = self.outc(x)
        return logits

