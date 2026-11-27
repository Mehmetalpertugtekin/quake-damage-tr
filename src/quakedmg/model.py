"""Siamese U-Net used in all experiments (same definition as in notebooks 02-05).

A ResNet-34 encoder is shared by the pre- and post-event images; at every encoder level the two
feature maps are concatenated and fused by a 1x1 convolution, and a U-Net decoder predicts
4 classes per pixel: 0 background, 1 intact, 2 damaged, 3 destroyed.
Needs torch and segmentation-models-pytorch (only for training / ONNX export, not for the demo).
"""
from __future__ import annotations

import inspect

import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

# ImageNet statistics on the 0-255 scale, applied to RGB uint8 images
MEAN = (0.485 * 255, 0.456 * 255, 0.406 * 255)
STD = (0.229 * 255, 0.224 * 255, 0.225 * 255)
CLASSES = ("background", "intact", "damaged", "destroyed")


class SiameseUNet(nn.Module):
    def __init__(self, encoder: str = "resnet34", classes: int = 4):
        super().__init__()
        base = smp.Unet(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=classes)
        self.encoder, self.decoder, self.head = base.encoder, base.decoder, base.segmentation_head
        self.fuse = nn.ModuleList(nn.Sequential(nn.Conv2d(2 * c, c, 1, bias=False), nn.BatchNorm2d(c),
                                                nn.ReLU(inplace=True)) for c in self.encoder.out_channels)
        params = inspect.signature(self.decoder.forward).parameters.values()
        self.varargs = any(p.kind == p.VAR_POSITIONAL for p in params)   # smp < 0.4 takes *features

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        feats = [f(torch.cat([a, b], 1)) for f, a, b in zip(self.fuse, self.encoder(pre), self.encoder(post))]
        return self.head(self.decoder(*feats) if self.varargs else self.decoder(feats))
