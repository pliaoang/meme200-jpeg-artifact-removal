"""Exp. 1 - does cropping between JPEG re-compressions make errors accumulate?

Iteration 1 compresses the clean image once. Every later iteration crops both
the GT and the current compressed image (shifting the 8x8 block grid), then
re-compresses. Without cropping, re-compression is almost idempotent and PSNR
stays flat; with cropping, quantisation errors accumulate (report Fig. 4a).

Example:
    python degradation/analysis/exp1_crop_cumulative_jpeg.py --image 0002.png \
        --iterations 10 --crop 5 4 --out exp1.png
"""

import argparse
import os
import random
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr  # noqa: E402
from skimage.metrics import structural_similarity as ssim  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import clip_image, jpeg_compress  # noqa: E402


def run(original, iterations, quality, mode, crop, rng):
    """Return a list of dicts with per-iteration metrics for one crop mode."""
    gt, comp = original.copy(), original.copy()
    rows = []
    for it in range(iterations):
        if it == 0 or mode == 'none':
            ci, cj = 0, 0
        elif mode == 'fixed':
            ci, cj = crop
        else:  # random crop of 1..7 px, i.e. any non-aligned block offset
            ci, cj = rng.randint(1, 7), rng.randint(1, 7)
        gt, comp = clip_image(gt, ci, cj), clip_image(comp, ci, cj)
        comp = jpeg_compress(comp, quality=quality, subsampling=2)
        rows.append({'iter': it + 1, 'crop': (ci, cj),
                     'psnr': psnr(gt, comp),
                     'ssim': ssim(gt, comp, channel_axis=-1),
                     'size': gt.shape[:2]})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--image', required=True)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--quality', type=int, default=85)
    p.add_argument('--mode', choices=['fixed', 'random'], default='fixed',
                   help='crop mode compared against the no-crop baseline')
    p.add_argument('--crop', type=int, nargs=2, default=[5, 4], metavar=('ROWS', 'COLS'),
                   help='top/left crop per iteration in fixed mode')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='exp1_crop_cumulative_jpeg.png')
    args = p.parse_args()

    img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    rng = random.Random(args.seed)
    results = {
        'No crop': run(img, args.iterations, args.quality, 'none', None, rng),
        f'With crop ({args.mode})': run(img, args.iterations, args.quality,
                                        args.mode, tuple(args.crop), rng),
    }

    for name, rows in results.items():
        print(f'\n=== {name} ===')
        print(f'{"Iter":<6}{"Crop":<10}{"PSNR (dB)":<12}{"SSIM":<8}{"GT size (WxH)"}')
        for r in rows:
            print(f'{r["iter"]:<6}{str(r["crop"]):<10}{r["psnr"]:<12.2f}'
                  f'{r["ssim"]:<8.4f}{r["size"][1]}x{r["size"][0]}')

    plt.figure(figsize=(10, 6))
    for (name, rows), marker in zip(results.items(), ['o', 's']):
        plt.plot([r['iter'] for r in rows], [r['psnr'] for r in rows],
                 marker=marker, label=name)
    plt.xlabel('JPEG compression #')
    plt.ylabel('PSNR (dB)')
    plt.ylim(bottom=0)
    plt.grid(True)
    plt.legend()
    plt.title('Exp. 1: cumulative JPEG compression with / without cropping')
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f'\nSaved plot to {args.out}')


if __name__ == '__main__':
    main()
