# Edge-preserving iLluminatino-Shadow Enhancer (ELSE)

import os.path as osp

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils
import numpy as np
import cv2, os

from .hist_unet import HistUNet
from .nonlocal_block_embedded_gaussian import NONLocalBlock2D


class _ELSE(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, n_bins=8, n_regions=4, gaussian_kernel_size=3, sigma=0.6, vis=False, vis_text=False):
        super(_ELSE, self).__init__()
        self.in_channels = in_channels # 1 gray-scale image, 3 RGB image
        self.out_channels = out_channels
        self.n_bins = n_bins
        self.n_regions = n_regions
        self.gaussian_kernel_size = gaussian_kernel_size
        self.sigma = sigma
        self.vis = vis
        self.vis_text = vis_text
        self.illu_net = self.build_illu_net()
        self.save_id = 0

        # Gaussian and Laplacian kernels
        gauss_1d = self.gauss_1d_kernel(sigma, gaussian_kernel_size)
        self.register_buffer('gauss_x', gauss_1d.view(1, 1, 1, -1))
        self.register_buffer('gauss_y', gauss_1d.view(1, 1, -1, 1))
        lap = torch.tensor([[0, -1, 0],
                            [-1, 4, -1],
                            [0, -1, 0]], dtype=torch.float32)
        self.register_buffer('lap', lap.view(1, 1, 3, 3))

        nf = 32
        self.out_net = nn.Sequential(
            nn.Conv2d(in_channels*3, nf, 3, 1, 1, padding_mode='reflect'),
            nn.ReLU(inplace=True),
            # nn.Conv2d(nf, nf, 3, 1, 1, padding_mode='reflect'),
            # nn.ReLU(inplace=True),
            NONLocalBlock2D(nf, sub_sample='bilinear', bn_layer=True),
            # nn.Conv2d(nf, nf, 1, padding_mode='reflect'),
            # nn.ReLU(inplace=True),
            nn.Conv2d(nf, 3, 1, padding_mode='reflect'), # three weights
            NONLocalBlock2D(3, sub_sample='bilinear', bn_layer=True),
        )

        os.makedirs('output/_else', exist_ok=True)

    def build_illu_net(self):
        return HistUNet(in_channels=self.in_channels, out_channels=self.out_channels, region_num=self.n_regions)

    def gauss_1d_kernel(self, sigma, kernel_size=None):
        if kernel_size is None:
            radius = math.ceil(3 * sigma)
            kernel_size = 2 * radius + 1
        else:
            assert kernel_size % 2 == 1, "kernel_size must be odd"
        sigma = max(sigma, 1e-2)
        x = torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2
        kernel = torch.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()
        return kernel.view(1, 1, -1)
    
    def backbone_forward(self, net, x):
        return net(x)

    def var_loss(self, x1, x2=None, out_only=False):
        '''
        [x1 is output] if out_only else [x1 is   origin and x2 is output]
        '''
        std_x1 = torch.std(x1.view(x1.shape[0], -1), dim=1, unbiased=False).mean()
        if out_only:
            var = 1. - torch.sigmoid(std_x1)
        else:
            std_x2 = torch.std(x2.view(x2.shape[0], -1), dim=1, unbiased=False).mean()
            var = 1. - torch.sigmoid(std_x2 - std_x1)
        return {'var_loss': var}
        

    def gradient_loss(self, x1, x2):
        return {'gradient_loss': F.mse_loss(x1, x2, reduction='mean')}
        
    def cosine_loss(self, x1, x2):
        cos = F.cosine_similarity(x1, x2, dim=-1, eps=1e-8)   # [B,H,W]
        cos_loss = 1 - cos.mean()
        return {'cosine_loss': cos_loss}

    def forward(self, x, file_name=[]):
        # [ 008 ] use original input
        x1 = x

        # Gaussian and Laplacian
        pad_x = self.gauss_x.size(-1) // 2
        pad_y = self.gauss_y.size(-2) // 2
        x_g = F.conv2d(x1, self.gauss_x, padding=(0, pad_x), groups=1)
        x_g = F.conv2d(x_g, self.gauss_y, padding=(pad_y, 0), groups=1)
        x_g = F.conv2d(x1, self.lap, padding=1)
        
        # illumination maps
        illu_map = self.backbone_forward(self.illu_net, x1)
        illu_map = F.conv2d(illu_map, self.gauss_x, padding=(0, pad_x), groups=1)
        illu_map = F.conv2d(illu_map, self.gauss_y, padding=(pad_y, 0), groups=1)
        illu_map = (illu_map - illu_map.min()) / (illu_map.max() - illu_map.min() + 1e-6)
        inverse_illu_map = 1. - illu_map
        
        # fusion:
        fused_x = torch.cat([x, illu_map, inverse_illu_map], dim=1)

        weight_map = self.out_net(fused_x)  # <- 3 channels, [ N, 3, H, W ]
        w1 = weight_map[:, 0, ...].unsqueeze(1)
        w2 = weight_map[:, 1, ...].unsqueeze(1)
        w3 = weight_map[:, 2, ...].unsqueeze(1)
        out = x1 * w1 + illu_map * w2 + inverse_illu_map * w3
    
        out_g = F.conv2d(out, self.lap, padding=1)
    
        losses = {}
        losses.update(self.var_loss(x, out, out_only=False))
        losses.update(self.gradient_loss(x_g, out_g))
        losses.update(self.cosine_loss(x_g, out_g))

        # save visualization maps, only for batchsize=1
        if self.vis and x.shape[0] == 1:
            else_vis = np.zeros((3*x.shape[-2], 3*x.shape[-1], 1), dtype='uint8')
            cor_x = 0
            cor_y = 0
            title = ['x', 'illu_map', 'inverse_illu_map', 'w1', 'w2', 'w3', 'x_g', 'out_g', 'out']
            i = 0
            for img in [x, illu_map, inverse_illu_map, w1, w2, w3, x_g, out_g, out]:
                img = img.squeeze(0).permute(1, 2, 0).cpu().detach().numpy()
                img = ((img - img.min()) / (img.max() - img.min() + 1e-6) * 255).astype('uint8')
                else_vis[cor_y:cor_y+x.shape[-2], cor_x:cor_x+x.shape[-1]] = img
                if self.vis_text:
                    cv2.rectangle(else_vis, (cor_x, cor_y), (cor_x+140, cor_y+10), (255, 255, 255), -1)
                    cv2.putText(else_vis, title[i], org=(cor_x, cor_y+10), fontFace=cv2.FONT_HERSHEY_PLAIN, fontScale=1, color=(0, 0, 0), thickness=1, bottomLeftOrigin=False)
                    i += 1
                cor_x += x.shape[-1]
                if cor_x == 3*x.shape[-1]:
                    cor_x = 0
                    cor_y += x.shape[-2]
            if file_name == []:
                save_path = 'output/_else/else_vis.png'
            else:
                save_path = 'output/_else/else_vis_' + os.path.basename(file_name[0])
            cv2.imwrite(save_path, else_vis)
            self.save_id += 1
        
        return out, losses


if __name__ == "__main__":
    model = _ELSE()
    print(model)
    x = torch.randn(2, 1, 512, 512)
    print(model(x).shape)

        