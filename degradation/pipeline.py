"""Multi-stage "social-media re-share" degradation used to build Meme200.

Every cycle simulates one re-share of an image (e.g. screenshot -> upload ->
platform re-encode):

    1. (from the 2nd cycle on) crop 2 px from the top/left of input and GT,
       which shifts the 8x8 JPEG block grid (screenshot misalignment)
    2. JPEG compression, QF=85, 4:2:0 chroma subsampling
    3. bicubic downscale x0.5
    4. crop 1 px (2 px at full resolution) from the top/left of the input
    5. JPEG compression, QF=85, 4:2:0
    6. bicubic upscale x2
    7. crop the GT so that it stays pixel-aligned with the degraded input

One cycle therefore contains two JPEG compressions; n cycles = 2n compressions.
"""

import io

import cv2
import numpy as np
from PIL import Image


def clip_image(img, i, j):
    """Remove ``i`` rows from the top and ``j`` columns from the left."""
    return img[i:, j:]


def jpeg_compress(img, quality=85, subsampling=2):
    """JPEG round trip in memory (Pillow). ``subsampling=2`` means 4:2:0."""
    buffer = io.BytesIO()
    Image.fromarray(img).save(buffer, format='JPEG', quality=quality,
                              subsampling=subsampling)
    buffer.seek(0)
    out = np.array(Image.open(buffer))
    buffer.close()
    return out


def degrade(img, iterations=20, quality=85, cycle_crop=2, lowres_crop=1,
            scale=2):
    """Apply ``iterations`` re-share cycles to an RGB uint8 image.

    Args:
        img: HxWx3 RGB uint8 array (the clean image).
        iterations: number of re-share cycles (2 JPEG compressions each).
        quality: JPEG quality factor used for every compression.
        cycle_crop: top/left crop applied to input and GT at the start of
            every cycle except the first one.
        lowres_crop: top/left crop applied to the downscaled input.
        scale: down/up-scaling factor.

    Returns:
        (degraded, gt): two pixel-aligned RGB uint8 arrays of equal size.
    """
    current_img = img.copy()
    current_gt = img.copy()

    for it in range(iterations):
        if it != 0:
            current_gt = clip_image(current_gt, cycle_crop, cycle_crop)
            current_img = clip_image(current_img, cycle_crop, cycle_crop)

        current_img = jpeg_compress(current_img, quality=quality, subsampling=2)

        h, w = current_img.shape[:2]
        current_img = cv2.resize(current_img, (int(w / scale), int(h / scale)),
                                 interpolation=cv2.INTER_CUBIC)

        current_img = clip_image(current_img, lowres_crop, lowres_crop)

        current_img = jpeg_compress(current_img, quality=quality, subsampling=2)

        current_img = cv2.resize(
            current_img,
            (current_img.shape[1] * scale, current_img.shape[0] * scale),
            interpolation=cv2.INTER_CUBIC)

        # Keep the GT aligned with the (smaller) degraded image.
        h1, w1 = current_gt.shape[:2]
        h2, w2 = current_img.shape[:2]
        current_gt = current_gt[h1 - h2:, w1 - w2:, :]

    return current_img, current_gt


def degrade_file(img_path, iterations=20, quality=85):
    """Read an image from disk (BGR), degrade it, return (degraded, gt) in BGR."""
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    degraded, gt = degrade(img, iterations=iterations, quality=quality)
    return (cv2.cvtColor(degraded, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(gt, cv2.COLOR_RGB2BGR))
