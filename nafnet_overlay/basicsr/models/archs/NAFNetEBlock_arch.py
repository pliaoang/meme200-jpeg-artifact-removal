"""NAFNet with DarkIR EBlocks in the encoder (frequency-domain experiment).

``Branch``, ``FreMLP`` and ``EBlock`` are taken from DarkIR
(Feijoo et al., "DarkIR: Robust Low-Light Image Restoration", CVPR 2025,
https://github.com/cidautai/DarkIR, MIT License). EBlock keeps NAFBlock's
spatial path (depthwise conv + SimpleGate + simplified channel attention) but
replaces the FFN with ``FreMLP``: it takes the FFT of the features, runs a 1x1
conv MLP on the amplitude spectrum only, keeps the phase, and uses the inverse
FFT as a multiplicative gate. The idea was to re-amplify the high-frequency
content (text edges) that repeated JPEG + resampling removes.

``NAFNetEBlock`` is NAFNet with every encoder NAFBlock swapped for an EBlock
(middle block and decoder unchanged). For the Meme200 config
(width 64, enc [1, 1, 1, 28]) that adds ~7.4 M parameters. The file name ends in
``_arch.py`` so BasicSR's registry picks it up automatically.
"""

import torch
import torch.nn as nn

from basicsr.models.archs.arch_util import LayerNorm2d
from basicsr.models.archs.local_arch import Local_Base
from basicsr.models.archs.NAFNet_arch import NAFNet, SimpleGate


class Branch(nn.Module):
    """A single (optionally dilated) depthwise 3x3 conv branch."""

    def __init__(self, c, DW_Expand, dilation=1):
        super().__init__()
        self.dw_channel = DW_Expand * c
        self.branch = nn.Sequential(
            nn.Conv2d(self.dw_channel, self.dw_channel, kernel_size=3, padding=dilation,
                      stride=1, groups=self.dw_channel, bias=True, dilation=dilation))

    def forward(self, x):
        return self.branch(x)


class FreMLP(nn.Module):
    """1x1-conv MLP on the FFT amplitude; phase is kept unchanged."""

    def __init__(self, nc, expand=2):
        super().__init__()
        self.process1 = nn.Sequential(
            nn.Conv2d(nc, expand * nc, 1, 1, 0),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(expand * nc, nc, 1, 1, 0))

    def forward(self, x):
        _, _, H, W = x.shape
        x_freq = torch.fft.rfft2(x, norm='backward')
        mag = self.process1(torch.abs(x_freq))
        pha = torch.angle(x_freq)
        x_out = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
        return torch.fft.irfft2(x_out, s=(H, W), norm='backward')


class EBlock(nn.Module):
    """DarkIR encoder block: spatial NAF-style step + frequency (FreMLP) step."""

    def __init__(self, c, DW_Expand=2, dilations=(1,), extra_depth_wise=False):
        super().__init__()
        self.dw_channel = DW_Expand * c
        self.extra_conv = (nn.Conv2d(c, c, kernel_size=3, padding=1, stride=1, groups=c,
                                     bias=True, dilation=1)
                           if extra_depth_wise else nn.Identity())
        self.conv1 = nn.Conv2d(c, self.dw_channel, kernel_size=1, padding=0, stride=1,
                               groups=1, bias=True)
        self.branches = nn.ModuleList(
            [Branch(c, DW_Expand, dilation=d) for d in dilations])
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.dw_channel // 2, self.dw_channel // 2, kernel_size=1,
                      padding=0, stride=1, groups=1, bias=True))
        self.sg1 = SimpleGate()
        self.conv3 = nn.Conv2d(self.dw_channel // 2, c, kernel_size=1, padding=0,
                               stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)
        self.freq = FreMLP(nc=c, expand=2)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp):
        # step 1: spatial
        x = self.conv1(self.extra_conv(self.norm1(inp)))
        z = 0
        for branch in self.branches:
            z = z + branch(x)
        z = self.sg1(z)
        x = self.conv3(self.sca(z) * z)
        y = inp + self.beta * x
        # step 2: frequency gate
        x_freq = self.freq(self.norm2(y))
        return y + (y * x_freq) * self.gamma


class NAFNetEBlock(NAFNet):
    """NAFNet whose encoder NAFBlocks are replaced by DarkIR EBlocks."""

    def __init__(self, img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=(),
                 dec_blk_nums=(), dilations=(1,), extra_depth_wise=False):
        NAFNet.__init__(self, img_channel=img_channel, width=width,
                        middle_blk_num=middle_blk_num,
                        enc_blk_nums=list(enc_blk_nums), dec_blk_nums=list(dec_blk_nums))
        self.encoders = nn.ModuleList()
        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(
                *[EBlock(chan, dilations=dilations, extra_depth_wise=extra_depth_wise)
                  for _ in range(num)]))
            chan *= 2


class NAFNetEBlockLocal(Local_Base, NAFNetEBlock):
    """Test-time local converter (TLC) version, mirrors upstream NAFNetLocal."""

    def __init__(self, *args, train_size=(1, 3, 256, 256), fast_imp=False, **kwargs):
        Local_Base.__init__(self)
        NAFNetEBlock.__init__(self, *args, **kwargs)
        N, C, H, W = train_size
        base_size = (int(H * 1.5), int(W * 1.5))
        self.eval()
        with torch.no_grad():
            self.convert(base_size=base_size, train_size=train_size, fast_imp=fast_imp)
