"""Build a paired (degraded, GT) Meme200-style dataset from a folder of images.

Output layout (the format NAFNet/BasicSR's PairedImageDataset expects):

    <output_dir>/train/input/*.png   degraded images
    <output_dir>/train/target/*.png  pixel-aligned ground truth
    <output_dir>/val/input/*.png
    <output_dir>/val/target/*.png

Example:
    python degradation/make_meme200.py --input-dir data/meme200 \
        --output-dir NAFNet/datasets/meme200_iter20 --iterations 20
"""

import argparse
import os
import random
import sys

import cv2
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import degrade_file  # noqa: E402

IMG_EXTS = ('.png', '.jpg', '.jpeg')


def process_split(files, input_dir, output_dir, split, iterations, quality):
    in_dir = os.path.join(output_dir, split, 'input')
    gt_dir = os.path.join(output_dir, split, 'target')
    os.makedirs(in_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    for name in tqdm(files, desc=split):
        degraded, gt = degrade_file(os.path.join(input_dir, name),
                                    iterations=iterations, quality=quality)
        # Always store lossless PNG so no extra JPEG step sneaks in.
        stem = os.path.splitext(name)[0] + '.png'
        cv2.imwrite(os.path.join(in_dir, stem), degraded)
        cv2.imwrite(os.path.join(gt_dir, stem), gt)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input-dir', required=True, help='folder of clean images')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--iterations', type=int, default=20,
                        help='re-share cycles (each = 2 JPEG compressions)')
    parser.add_argument('--quality', type=int, default=85, help='JPEG quality factor')
    parser.add_argument('--val-ratio', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=0, help='seed for the train/val split')
    args = parser.parse_args()

    files = sorted(f for f in os.listdir(args.input_dir) if f.lower().endswith(IMG_EXTS))
    random.Random(args.seed).shuffle(files)
    val_size = int(len(files) * args.val_ratio)
    val_files, train_files = files[:val_size], files[val_size:]

    print(f'Total images: {len(files)}  (train {len(train_files)} / val {len(val_files)})')
    print(f'{args.iterations} cycles = {2 * args.iterations} JPEG compressions at QF={args.quality}')

    process_split(train_files, args.input_dir, args.output_dir, 'train',
                  args.iterations, args.quality)
    process_split(val_files, args.input_dir, args.output_dir, 'val',
                  args.iterations, args.quality)


if __name__ == '__main__':
    main()
