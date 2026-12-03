"""Resize study used to pick the resampling step of the pipeline.

Down-scales the clean image and up-scales it back, then reports PSNR/SSIM:
  * ``--study method``: x0.5 with NEAREST / LINEAR / CUBIC / LANCZOS4
  * ``--study scale``:  CUBIC with x1/2, x1/4, x1/8

Bicubic at x0.5 was chosen for the pipeline.

Example:
    python degradation/analysis/resize_study.py --image 0002.png --study scale
"""

import argparse

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from skimage.metrics import peak_signal_noise_ratio as psnr  # noqa: E402
from skimage.metrics import structural_similarity as ssim  # noqa: E402

METHODS = {
    'NEAREST': cv2.INTER_NEAREST,
    'LINEAR': cv2.INTER_LINEAR,
    'CUBIC': cv2.INTER_CUBIC,
    'LANCZOS4': cv2.INTER_LANCZOS4,
}
SCALES = {'1/2': 1 / 2, '1/4': 1 / 4, '1/8': 1 / 8}


def round_trip(img, scale, interp):
    h, w = img.shape[:2]
    small = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=interp)
    return small, cv2.resize(small, (w, h), interpolation=interp)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--image', required=True)
    p.add_argument('--study', choices=['method', 'scale'], default='method')
    p.add_argument('--out', default=None, help='output figure (default: resize_<study>.png)')
    args = p.parse_args()

    img = cv2.cvtColor(cv2.imread(args.image), cv2.COLOR_BGR2RGB)
    if args.study == 'method':
        cases = {name: (0.5, interp) for name, interp in METHODS.items()}
    else:
        cases = {name: (s, cv2.INTER_CUBIC) for name, s in SCALES.items()}

    results = {}
    print(f'{"Case":<10}{"PSNR (dB)":<12}{"SSIM":<8}{"Down size"}')
    for name, (scale, interp) in cases.items():
        small, up = round_trip(img, scale, interp)
        results[name] = (up, psnr(img, up), ssim(img, up, channel_axis=-1))
        print(f'{name:<10}{results[name][1]:<12.2f}{results[name][2]:<8.4f}'
              f'{small.shape[1]}x{small.shape[0]}')

    fig, axes = plt.subplots(1, len(results) + 1, figsize=(4 * (len(results) + 1), 4))
    axes[0].imshow(img)
    axes[0].set_title('Original')
    for ax, (name, (up, ps, ss)) in zip(axes[1:], results.items()):
        ax.imshow(up)
        ax.set_title(f'{name}\nPSNR {ps:.2f} dB / SSIM {ss:.4f}')
    for ax in axes:
        ax.axis('off')
    fig.tight_layout()
    out = args.out or f'resize_{args.study}.png'
    fig.savefig(out, dpi=120)
    print(f'Saved figure to {out}')


if __name__ == '__main__':
    main()
