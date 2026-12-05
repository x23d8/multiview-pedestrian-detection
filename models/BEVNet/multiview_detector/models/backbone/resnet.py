"""Stride-eight dilated ResNet-18 used by BEVNet, plus faster opt-in variants.

Variants (same names as backbone_variants.py of MVDet/MVDeTr/SHOT in multiview-pedestrian-detection):
  orig     layer3 dilation 2 + layer4 dilation 4, stride 8, 512 channels (the original BEVNet backbone)
  l4nodil  layer4 back to stride 2 without dilation: stride 16, 512 channels
  s16      layer3 stride 2, layer4 dilation 2 (torchvision's usual stride-16 ResNet): stride 16, 512 channels
  l3       layer4 removed, layer3 dilation 2: stride 8, 256 channels
  l3s16    layer4 removed, plain layer3: stride 16, 256 channels
"""
import torch.nn as nn
import torchvision

BACKBONES = ('orig', 'l4nodil', 's16', 'l3', 'l3s16')


def _dilate(layer, first, rest):
    """Turn a stride-2 ResNet stage into stride 1 with dilated 3x3 convs (torchvision's scheme)."""
    for i, block in enumerate(layer):
        if i == 0:
            block.conv1.stride = (1, 1)
            if block.downsample is not None:
                block.downsample[0].stride = (1, 1)
        for conv, d in ((block.conv1, first if i == 0 else rest), (block.conv2, rest)):
            conv.dilation, conv.padding = (d, d), (d, d)


def resnet18(pretrained):
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    _dilate(model.layer3, 1, 2)
    _dilate(model.layer4, 2, 4)
    return nn.Sequential(model.conv1, model.bn1, model.relu, model.maxpool,
                         model.layer1, model.layer2, model.layer3, model.layer4)


def build_backbone(name='orig', pretrained=True):
    """(backbone, output channels). `orig` is exactly resnet18() above, with the same parameter names;
    every variant keeps the names of the stages it keeps, so original weights load into them."""
    if name == 'orig':
        return resnet18(pretrained), 512
    if name not in BACKBONES:
        raise ValueError(f'Unknown BEVNet backbone {name!r}; choose one of {BACKBONES}.')
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    if name in ('l4nodil', 'l3'):
        _dilate(model.layer3, 1, 2)
    if name == 's16':
        _dilate(model.layer4, 1, 2)
    layers = [model.conv1, model.bn1, model.relu, model.maxpool, model.layer1, model.layer2, model.layer3]
    if name in ('l3', 'l3s16'):
        return nn.Sequential(*layers), 256
    return nn.Sequential(*layers, model.layer4), 512
