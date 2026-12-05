"""Faster, opt-in variants of the dilated ResNet-18 trunk (MVDet, MVDeTr and SHOT share this file).

The models build ``base = nn.Sequential(*list(resnet18(replace_stride_with_dilation=[False, True, True])
.children())[:-2])``: stem, layer1..layer4, stride 8, 512 channels. ``apply_backbone(base, name)`` returns it
unchanged for ``orig`` (the default, the original architecture). Every other variant keeps the trunk's output
contract, 512 channels at exactly the original stride-8 size, so nothing after the backbone changes:

  orig     layer3 dilation 2, layer4 dilation 4: stride 8 (original)
  l4nodil  layer4 stride 2 without dilation (stride 16), upsampled back to stride 8
  s16      layer3 stride 2, layer4 dilation 2 (stride 16), upsampled back to stride 8
  l3       layer4 replaced by a 1x1 conv 256->512 + BN + ReLU: stride 8
  l3s16    plain layer3 (stride 16) + the 1x1 projection, upsampled back to stride 8

The pretrained weights of the kept layers are reused; only strides/dilations change. The trunk keeps its 8
children, so ``base[:7]`` / ``base[7:]`` splits still work. The same names are used by models/BEVNet.
"""
import torch.nn as nn
import torch.nn.functional as F

BACKBONES = ('orig', 'l4nodil', 's16', 'l3', 'l3s16')


def _set_stage(layer, stride, dilation):
    """Configure a stage of BasicBlocks: stride of its first block, dilation of every 3x3 conv."""
    for i, block in enumerate(layer):
        block.conv1.stride = (stride, stride) if i == 0 else (1, 1)
        for conv in (block.conv1, block.conv2):
            conv.dilation, conv.padding = (dilation, dilation), (dilation, dilation)
        if i == 0 and block.downsample is not None:
            block.downsample[0].stride = (stride, stride)


class _ToStride8(nn.Module):
    """Last trunk stage: `body` (layer4 or the 256->512 projection), resized to layer2's (stride-8) output size."""

    def __init__(self, body, resize):
        super().__init__()
        self.body, self.resize, self.size = body, resize, None

    def forward(self, x):
        x = self.body(x)
        if self.resize and x.shape[-2:] != self.size:
            x = F.interpolate(x, size=self.size, mode='bilinear', align_corners=False)
        return x


def apply_backbone(base, name='orig'):
    if name in (None, '', 'orig'):
        return base
    if name not in BACKBONES:
        raise ValueError(f'unknown backbone {name!r}, choose one of {BACKBONES}')
    children = list(base.children())
    if len(children) != 8 or not hasattr(children[6][0], 'conv1'):
        raise ValueError('backbone variants need the ResNet-18 trunk (stem, layer1..layer4)')
    layer2, layer3, layer4 = children[5], children[6], children[7]
    if name in ('s16', 'l3s16'):
        _set_stage(layer3, stride=2, dilation=1)
    if name == 's16':
        _set_stage(layer4, stride=1, dilation=2)
    if name == 'l4nodil':
        _set_stage(layer4, stride=2, dilation=1)
    if name in ('l3', 'l3s16'):
        body = nn.Sequential(nn.Conv2d(256, 512, 1, bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
    else:
        body = layer4
    tail = _ToStride8(body, resize=name != 'l3')

    def record(_module, _inputs, output):  # stride-8 size of the current input
        tail.size = output.shape[-2:]
    layer2.register_forward_hook(record)
    print(f'backbone variant: {name}', flush=True)
    return nn.Sequential(*children[:7], tail)
