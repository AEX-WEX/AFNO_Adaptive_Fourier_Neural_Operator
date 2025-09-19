# -*- coding: utf-8 -*-
"""
Created on Tue May 20 19:56:08 2025

@author: Fur
"""

# hybrid_model.py
import torch
import torch.nn as nn
from physicsnemo.models.afno.afno import AFNOBlock

class HybridAFNOAttention(nn.Module):
    def __init__(self, inp_shape, in_channels, out_channels,
                 patch_size=(8, 8), embed_dim=128, depth=4,
                 mlp_ratio=4.0, drop_rate=0.1,
                 num_heads=4):
        super().__init__()
        H, W = inp_shape
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=1)

        self.afno_blocks = nn.Sequential(*[
            AFNOBlock(embed_dim, H, W, mlp_ratio=mlp_ratio,
                      drop_path=drop_rate, sparsity_threshold=0.01,
                      hard_thresholding_fraction=1.0)
            for _ in range(depth)
        ])

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=drop_rate,
            batch_first=True
        )
        self.attn_encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)

        self.proj_out = nn.Conv2d(embed_dim, out_channels, kernel_size=1)
        self.H, self.W = H, W

    def forward(self, x):
        x = self.patch_embed(x)  # [B, C, H, W]
        x = self.afno_blocks(x)  # [B, C, H, W]

        B, C, H, W = x.shape
        x = x.view(B, C, H*W).permute(0, 2, 1)  # [B, HW, C]
        x = self.attn_encoder(x)               # [B, HW, C]
        x = x.permute(0, 2, 1).view(B, C, H, W)

        x = self.proj_out(x)                   # [B, C, H, W]
        return x
