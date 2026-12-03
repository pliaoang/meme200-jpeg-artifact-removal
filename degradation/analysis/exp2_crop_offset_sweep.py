"""Exp. 2 - how much does the crop offset matter for double JPEG compression?

Compress the clean image once (baseline), then for every top/left crop
(i, j) in 1..7 px, crop GT and compressed image, re-compress and measure
PSNR/SSIM. Every non-zero offset breaks the 8x8 block alignment; the worst case
is around half a block (4 px), report Fig. 4b.

Example:
    python degradation/analysis/exp2_crop_offset_sweep.py --image 0002.png --out exp2.png
"""

import argparse
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr  # noqa: E402
from skimage.metrics import structural_similarity as ssim  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import clip_image, jpeg_compress  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--image', required=True)
    p.add_argument('--quality', type=int, default=85)
    p.add_argument('--max-crop', type=int, default=7)
    p.add_argument('--out', default='exp2_crop_offset_sweep.png')
    args = p.parse_args()

    gt = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    comp = jpeg_compress(gt, quality=args.quality, subsampling=2)
    base_psnr = psnr(gt, comp)
    base_ssim = ssim(gt, comp, channel_axis=-1)
    print(f'Single compression baseline: PSNR {base_psnr:.2f} dB, SSIM {base_ssim:.4f}')

    crops = list(range(1, args.max_crop + 1))
    psnr_map = np.zeros((len(crops), len(crops)))
    ssim_map = np.zeros_like(psnr_map)
    print(f'\n{"rows":<6}{"cols":<6}{"PSNR (dB)":<12}{"SSIM":<8}{"dPSNR":<8}')
    for a, i in enumerate(crops):
        for b, j in enumerate(crops):
            g = clip_image(gt, i, j)
            c = jpeg_compress(clip_image(comp, i, j), quality=args.quality, subsampling=2)
            psnr_map[a, b] = psnr(g, c)
            ssim_map[a, b] = ssim(g, c, channel_axis=-1)
            print(f'{i:<6}{j:<6}{psnr_map[a, b]:<12.2f}{ssim_map[a, b]:<8.4f}'
                  f'{psnr_map[a, b] - base_psnr:+.2f}')

    worst = np.unravel_index(np.argmin(psnr_map), psnr_map.shape)
    print(f'\nPSNR range {psnr_map.min():.2f} - {psnr_map.max():.2f} dB; '
          f'worst crop = ({crops[worst[0]]}, {crops[worst[1]]}) px')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, data, title in zip(axes, [psnr_map, ssim_map], ['PSNR (dB)', 'SSIM']):
        im = ax.imshow(data, cmap='viridis')
        ax.set_title(f'{title} after re-compression vs crop offset')
        ax.set_xlabel('crop from left (px)')
        ax.set_ylabel('crop from top (px)')
        ax.set_xticks(range(len(crops)), crops)
        ax.set_yticks(range(len(crops)), crops)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'Saved heatmaps to {args.out}')


if __name__ == '__main__':
    main()
