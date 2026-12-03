"""Sanity check: how much PSNR does a plain Gaussian blur buy on a degraded image?

Blurring suppresses blocking/ringing, so it already raises PSNR a little.
This is the trivial baseline a learned restorer has to beat by a wide margin.

Example:
    python degradation/analysis/blur_baseline.py --gt gt.png --degraded input.png
"""

import argparse

import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gt', required=True)
    p.add_argument('--degraded', required=True)
    p.add_argument('--kernels', type=int, nargs='+', default=[3, 5, 7, 9])
    p.add_argument('--out', default=None, help='optionally save the best blurred image')
    args = p.parse_args()

    gt = cv2.cvtColor(cv2.imread(args.gt), cv2.COLOR_BGR2RGB)
    comp = cv2.cvtColor(cv2.imread(args.degraded), cv2.COLOR_BGR2RGB)

    print(f'Degraded input: PSNR {psnr(gt, comp):.2f} dB, '
          f'SSIM {ssim(gt, comp, channel_axis=-1):.4f}')
    print(f'\n{"Kernel":<10}{"PSNR (dB)":<12}{"SSIM":<8}')
    best = None
    for k in args.kernels:
        k = k if k % 2 == 1 else k + 1  # Gaussian kernels must be odd
        blurred = cv2.GaussianBlur(comp, (k, k), 0)
        ps, ss = psnr(gt, blurred), ssim(gt, blurred, channel_axis=-1)
        print(f'{k}x{k:<8}{ps:<12.2f}{ss:<8.4f}')
        if best is None or ps > best[1]:
            best = (k, ps, blurred)

    print(f'\nBest kernel: {best[0]}x{best[0]} ({best[1]:.2f} dB)')
    if args.out:
        cv2.imwrite(args.out, cv2.cvtColor(best[2], cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    main()
