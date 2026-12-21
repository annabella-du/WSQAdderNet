import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from adder import AdderFunction
from resnet20 import BasicBlock


def fake_quantize(x, scale, bits):
    """Simulate `bits`-bit symmetric uniform quantization"""
    if bits is None or bits >= 32:
        return x
    levels = 2 ** (bits - 1) - 1
    step = scale.clamp(min=1e-12) / levels
    return torch.clamp(torch.round(x / step), -levels, levels) * step


class QuantAdder(nn.Module):
    """Adder layer whose weights and input share one scale: max|W| of the (standardized) weights."""

    def __init__(self, layer):
        super().__init__()
        with torch.no_grad():
            self.weight = layer.standardized_weight().clone()
        self.scale = self.weight.abs().max()
        self.stride, self.padding = layer.stride, layer.padding
        self.bits = 32

    def forward(self, x):
        x = fake_quantize(x, self.scale, self.bits)
        w = fake_quantize(self.weight, self.scale, self.bits)
        return AdderFunction.apply(x, w, self.stride, self.padding)


class QuantConv2d(nn.Module):
    """Conv with its BatchNorm folded in. Weights and input are quantized with separate scales."""

    def __init__(self, conv, bn):
        super().__init__()
        s = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        self.weight = (conv.weight * s.view(-1, 1, 1, 1)).detach()
        self.bias = (bn.bias - bn.running_mean * s).detach()
        self.stride, self.padding = conv.stride, conv.padding
        self.act_max = torch.zeros((), device=self.weight.device)
        self.bits = None  # None = calibration mode: full precision, and track the largest input seen

    def forward(self, x):
        if self.bits is None:
            self.act_max = torch.maximum(self.act_max, x.abs().max())
            return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)
        x = fake_quantize(x, self.act_max, self.bits)
        w = fake_quantize(self.weight, self.weight.abs().max(), self.bits)
        return F.conv2d(x, w, self.bias, self.stride, self.padding)


def _quantize_block_input(block, args):
    """Quantize a block's input with its first adder's scale, so the shortcut carries the quantized tensor."""
    return (fake_quantize(args[0], block.conv1.scale, block.conv1.bits),)


def set_bits(model, bits):
    for m in model.modules():
        if isinstance(m, (QuantAdder, QuantConv2d)):
            m.bits = bits


def quantize_model(model, model_type, calib_loader=None, num_batches=10):
    """Return a quantized copy of a trained model. Use set_bits() on it to choose the bitwidth."""
    model = copy.deepcopy(model).eval()
    blocks = [m for m in model.modules() if isinstance(m, BasicBlock)]
    for blk in blocks:
        if model_type == 'cnn':
            blk.conv1, blk.bn1 = QuantConv2d(blk.conv1, blk.bn1), nn.Identity()
            blk.conv2, blk.bn2 = QuantConv2d(blk.conv2, blk.bn2), nn.Identity()
            if blk.downsample is not None:
                blk.downsample = QuantConv2d(blk.downsample[0], blk.downsample[1])
        else:
            blk.conv1, blk.conv2 = QuantAdder(blk.conv1), QuantAdder(blk.conv2)
            if blk.downsample is not None:
                blk.downsample[0] = QuantAdder(blk.downsample[0])
            blk.register_forward_pre_hook(_quantize_block_input)

    if model_type == 'cnn':  # calibrate activation ranges (layers start in calibration mode)
        device = next(model.parameters()).device
        with torch.no_grad():
            for i, (images, _) in enumerate(calib_loader):
                if i == num_batches:
                    break
                model(images.to(device))

    set_bits(model, 32)
    return model