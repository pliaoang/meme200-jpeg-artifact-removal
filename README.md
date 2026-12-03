# Simulating Real-World JPEG Transmissions: A Dataset and Baseline for Multi-Stage Artifact Removal

Simulating repeated social-media re-sharing (Meme200), then undoing it with a fine-tuned NAFNet (+6 dB PSNR).

> Course: Computational Photography (EE6620), National Tsing Hua University, Spring 2025 | Team project (Group 8)

![Validation results](figures/val_results.jpg)
*Meme200 validation images. Top row: 20 re-share cycles (40 JPEG compressions); bottom row: 50 cycles (100 compressions). Each triplet: ground truth | degraded input | restored.*

**Built on [NAFNet](https://github.com/megvii-research/NAFNet).** This repo holds only this project's own code: the degradation pipeline, its analysis scripts, the training/test configs, and two small NAFNet extensions (a Charbonnier loss and an encoder with DarkIR EBlocks). To train or evaluate, clone upstream NAFNet and drop these files in. [Usage](#usage) has the steps.

## Overview

**Motivation.** A meme is screenshotted, re-uploaded and re-encoded many times before it reaches you. Each hop adds JPEG compression, rescaling and a few pixels of cropping. The cropping does the most damage. It moves the 8×8 JPEG block grid, so the next encoder quantizes a different set of DCT coefficients and the errors pile up instead of cancelling out (the misalignment effect described by OAPT). Common JPEG-artifact datasets (for example FBCNN) compress once or twice with a random quality factor (QF) between 10 and 95, and they never crop or resize. That is a poor match for what a re-shared meme has been through.

**What we did**
- Designed a pixel-aligned degradation pipeline that simulates *n* re-share cycles. Each cycle has two JPEG compressions at QF 85, a bicubic ×0.5 → ×2 resample and top-left crops. We also measured how much each operation contributes to the damage.
- Built **Meme200**: 200 text-heavy images (memes, anime and film frames), degraded with 20 and 50 cycles (40 and 100 JPEG compressions).
- Fine-tuned NAFNet from its REDS checkpoint (deblurring with JPEG artifacts). PSNR rose by **+6.03 dB** at 20 cycles and **+8.24 dB** at 50 cycles over the degraded input.
- Ran ablations on the loss (PSNR vs. Charbonnier), training from scratch, and swapping NAFNet's encoder for [DarkIR](https://github.com/cidautai/DarkIR) EBlocks, which work on the FFT amplitude.

**My contribution** (team of 3): I set up NAFNet and ran the restoration experiments in this repo on my own GPU (RTX 4060, WSL2 Ubuntu). That covers fine-tuning on the 20- and 50-cycle sets, the loss / from-scratch / EBlock ablation, the cross-degradation tests and inference on real-world memes.

## Method

### 1. Re-share degradation pipeline

![Degradation pipeline](figures/degradation_pipeline.png)

One cycle simulates one re-share. The input is degraded, and the ground truth (GT) is cropped in step with it so that every training pair stays pixel-aligned.

| Step | Operation | What it simulates |
|---|---|---|
| 1 | Crop 2 px from the top and left of the input **and** the GT (skipped in the first cycle) | Screenshot/re-crop that moves the 8×8 block grid |
| 2 | JPEG, QF = 85, 4:2:0 chroma subsampling | Platform re-encode (platforms rarely use very low QF) |
| 3 | Bicubic downscale ×0.5 | Thumbnail / display downscale |
| 4 | Crop 1 px from the top and left (= 2 px at full resolution) | A second grid misalignment |
| 5 | JPEG, QF = 85, 4:2:0 | Second encode |
| 6 | Bicubic upscale ×2 | Viewer upscales back to the original size |
| 7 | Crop the GT to the new input size | Keeps the pair pixel-aligned for supervised training |

Code: [`degradation/pipeline.py`](degradation/pipeline.py) for the pipeline and [`degradation/make_meme200.py`](degradation/make_meme200.py) for train/val generation. The refactored pipeline reproduces the original Meme200 pairs bit-for-bit (checked on sample validation pairs).

### 2. How much each operation hurts (single-image analysis)

All numbers below are for one 2040×1848 test image (DIV2K #0002), the same image used for the analysis in the report.

| Experiment | Finding |
|---|---|
| **Exp. 1: crop vs. no crop** ([script](degradation/analysis/exp1_crop_cumulative_jpeg.py), Fig. a) | Without a crop, re-compressing at QF 85 is almost idempotent: 34.43 → 34.25 dB after 5 compressions. With a (5, 4) px crop before each compression, PSNR falls steadily: 34.43 → 32.44 → 31.33 → 30.43 → 29.70 dB, and reaches ≈27 dB after 10. |
| **Exp. 2: crop offset** ([script](degradation/analysis/exp2_crop_offset_sweep.py), Fig. b) | Any misaligned crop drops the second compression from 34.4 dB to 32.4–32.5 dB (≈ −1.9 dB). The offset itself matters much less (32.44–32.54 dB across 1–7 px). It is worst near half a block (4–5 px) and mildest at ±1 px. |
| **Resize study** ([script](degradation/analysis/resize_study.py)) | A single ×0.5 → ×2 round trip already costs ~8 dB (26.35 dB, SSIM 0.814). Bicubic beat Lanczos4, bilinear and nearest (25.34 / 25.98 / 23.25 dB). Stronger scales are much worse (×1/4: 22.43 dB, ×1/8: 21.07 dB), so we used ×0.5. |
| **Exp. 3: interleaved resizing** (Fig. c) | With a resize between compressions, PSNR sits around 25.7 dB instead of 34.3 dB. Resampling dominates the per-cycle loss, and JPEG adds slowly accumulating error on top. |
| **Exp. 4: operation order** | The report compares four orderings of crop, compress and resize: 34.35, 26.08, 26.15 and 25.76 dB. Once a resize is involved, the order matters little, except that resizing *between* the two compressions is worst (25.76 dB, SSIM 0.826). |

| (a) Exp. 1 — cumulative JPEG, with/without crop | (b) Exp. 2 — PSNR vs. crop offset (axis index k = crop of k+1 px) | (c) Exp. 3 — with/without resize |
|---|---|---|
| ![](figures/exp1_crop_vs_nocrop.png) | ![](figures/exp2_crop_offset_heatmap.png) | ![](figures/exp3_resize_vs_noresize.png) |

**Meme200 statistics.** We generated two versions, 20 and 50 cycles, split into 180 training and 20 validation images. The report text says 80/20, but the generated data and training logs use 180/20. The tables below report PSNR/SSIM of the degraded input against the GT:

| Version | Train PSNR / SSIM | Val PSNR / SSIM |
|---|---|---|
| 20 cycles (40× JPEG) | 24.42 dB / 0.7418 | 24.43 dB / 0.7270 |
| 50 cycles (100× JPEG) | 17.94 dB / 0.4235 | 17.46 dB / 0.3902 |

### 3. Restoration network

- **Backbone:** NAFNet-width64, a U-Net of NAFBlocks with encoder blocks [1, 1, 1, 28], 1 middle block and decoder blocks [1, 1, 1, 1], 67.9 M parameters. At test time we use NAFNet's test-time local converter (`NAFNetLocal`).
- **Initialization:** `NAFNet-REDS-width64`, which was trained for deblurring with JPEG artifacts, the closest pretrained task to ours.
- **Training:** 128×128 random crops with flips and rotations, batch size 4, AdamW (lr 1e-4, weight decay 1e-4, β = (0.9, 0.9)), 1k-iteration warm-up, then cosine decay to 1e-7 over 50k iterations (~1,100 epochs). Each run took ≈4 h on one RTX 4060 (8 GB).
- **Losses:** NAFNet's default `PSNRLoss` (baseline) and a Charbonnier loss, √((y − ŷ)² + ε). See [`charbonnier_loss.py`](nafnet_overlay/basicsr/models/losses/charbonnier_loss.py).
- **Frequency-domain experiment:** We replaced every encoder NAFBlock with DarkIR's **EBlock**. EBlock keeps NAFBlock's spatial path (depthwise conv, SimpleGate, simplified channel attention) but swaps the FFN for **FreMLP**. FreMLP takes the `rfft2` of the features, runs a 1×1-conv MLP on the *amplitude* spectrum, keeps the phase, and uses the inverse FFT as a multiplicative gate. The goal was to boost the high-frequency content (text edges) that repeated JPEG and resampling remove. This adds 7.4 M parameters. See [`NAFNetEBlock_arch.py`](nafnet_overlay/basicsr/models/archs/NAFNetEBlock_arch.py), which strictly loads the original trained EBlock checkpoint.

## Results

**Main results.** Meme200 validation set (20 images), PSNR/SSIM on RGB with no border crop. Gains are relative to the degraded input.

| Setting | Degraded input | NAFNet-REDS, no fine-tuning | **Ours (fine-tuned)** |
|---|---|---|---|
| 20 cycles (40× JPEG) | 24.43 dB / 0.7270 | 22.34 dB / 0.8246 | **30.46 dB / 0.9596** (+6.03 dB / +0.233) |
| 50 cycles (100× JPEG) | 17.46 dB / 0.3902 | 16.57 dB / 0.5160 | **25.70 dB / 0.8935** (+8.24 dB / +0.503) |

The off-the-shelf REDS model raises SSIM but *lowers* PSNR, so this degradation is outside what it was trained on. Fine-tuning is essential.

**Ablation** (20 cycles):

| # | Setting | PSNR (dB) | SSIM |
|---|---|---|---|
| 1 | Baseline: fine-tune from REDS, PSNRLoss | 30.46 | 0.9596 |
| 2 | Fine-tune, Charbonnier loss | **30.51** | **0.9606** |
| 3 | From scratch, Charbonnier loss (lr 1e-3) | 29.82 | 0.9534 |
| 4 | From scratch + DarkIR EBlock encoder | 29.68 | 0.9515 |

**Cross-degradation** (from the evaluation logs, not in the report). Rows give the training data and columns the evaluation data, each cell as PSNR / SSIM:

| Trained on ↓ / evaluated on → | 20 cycles | 50 cycles |
|---|---|---|
| 20 cycles | **30.46 / 0.9596** | 22.08 / 0.7800 |
| 50 cycles | 26.91 / 0.9215 | **25.70 / 0.8935** |

Both models still beat the degraded input (+2.5 dB and +4.6 dB), but a mismatched degradation level costs ≈3.5 dB compared with the matched model. The restorer is specific to the degradation level.

**Real-world memes** (no ground truth). The model removes blocking and color noise, but the output is somewhat soft:

![Real-world results](figures/real_world_results.png)
*Top: real re-shared memes. Bottom: restored by the fine-tuned model.*

## Usage

### Degradation pipeline and analysis (CPU only)

```bash
pip install -r requirements.txt

# Build a paired dataset from any folder of images (20 cycles = 40 JPEG compressions)
python degradation/make_meme200.py --input-dir /path/to/images \
    --output-dir datasets/meme200_iter20 --iterations 20

# Single-image analysis (each script prints a table and saves a figure)
python degradation/analysis/exp1_crop_cumulative_jpeg.py --image img.png --iterations 10
python degradation/analysis/exp2_crop_offset_sweep.py   --image img.png
python degradation/analysis/resize_study.py             --image img.png --study method   # or --study scale
python degradation/analysis/blur_baseline.py            --gt gt.png --degraded input.png
```

### Training and evaluation with NAFNet

```bash
git clone https://github.com/megvii-research/NAFNet.git
cd NAFNet
git checkout 2b4af71                     # upstream commit this project was built on
pip install -r requirements.txt          # plus torch/torchvision for your CUDA version
python setup.py develop --no_cuda_ext
cd ..

# Copy the overlay (EBlock arch + Charbonnier loss), register the loss,
# and put the configs under NAFNet/options/{train,test}/meme200/
python meme200-jpeg-artifact-removal/scripts/install_into_nafnet.py NAFNet
```

Then, inside `NAFNet/`:

1. Download `NAFNet-REDS-width64.pth` into `experiments/pretrained_models/`. The link is in NAFNet's [docs/REDS.md](https://github.com/megvii-research/NAFNet/blob/main/docs/REDS.md).
2. Generate `datasets/meme200_iter20` and `datasets/meme200_iter50` with `make_meme200.py` (`--iterations 20` / `50`).
3. Train and evaluate:

```bash
python basicsr/train.py -opt options/train/meme200/meme200_iter20_finetune_psnrloss.yml
python basicsr/test.py  -opt options/test/meme200/meme200_iter20.yml

# Single-image inference on a real meme
python basicsr/demo.py -opt options/test/meme200/meme200_iter20.yml \
    --input_path meme.jpg --output_path meme_restored.png
```

NAFNet's own docs launch the same scripts through `python -m torch.distributed.launch --nproc_per_node=1 ... --launcher pytorch`, and that works too.

| Config | Purpose |
|---|---|
| `train/meme200_iter20_finetune_psnrloss.yml` | Main model, 20 cycles (ablation #1) |
| `train/meme200_iter20_finetune_charbonnier.yml` | Ablation #2 |
| `train/meme200_iter20_scratch_charbonnier.yml` | Ablation #3 |
| `train/meme200_iter20_scratch_eblock.yml` | Ablation #4 (`NAFNetEBlockLocal`) |
| `train/meme200_iter50_finetune_psnrloss.yml` | Main model, 50 cycles |
| `test/meme200_iter{20,50}.yml` | Evaluate a trained model (edit `pretrain_network_g` to choose the run) |
| `test/meme200_iter{20,50}_no_finetune.yml` | Off-the-shelf REDS NAFNet reference |

Trained weights (~270 MB each) and the Meme200 images are not included. The images are third-party memes, so the dataset is not redistributed. `make_meme200.py` rebuilds the same kind of pairs from any image folder.

## Project Structure

```
meme200-jpeg-artifact-removal/
├── degradation/
│   ├── pipeline.py                     # one re-share cycle × n, pixel-aligned GT
│   ├── make_meme200.py                 # folder of images -> train/val {input,target} pairs
│   └── analysis/
│       ├── exp1_crop_cumulative_jpeg.py  # Exp. 1: cumulative JPEG with/without crop
│       ├── exp2_crop_offset_sweep.py     # Exp. 2: crop offset vs. double-JPEG quality
│       ├── resize_study.py               # interpolation method / scale study
│       └── blur_baseline.py              # Gaussian-blur sanity baseline
├── nafnet_overlay/                     # files copied into an upstream NAFNet checkout
│   └── basicsr/models/
│       ├── archs/NAFNetEBlock_arch.py  # DarkIR EBlock + NAFNet with EBlock encoder
│       └── losses/charbonnier_loss.py  # Charbonnier loss
├── configs/
│   ├── train/                          # 5 training configs (main models + ablation)
│   └── test/                           # 4 evaluation configs
├── scripts/
│   └── install_into_nafnet.py          # copies overlay + configs, registers the loss
├── figures/                            # result figures used in this README
├── requirements.txt
└── LICENSE
```

## License

This project's own code is released under the MIT License (see [LICENSE](LICENSE)). It is meant to be used with [NAFNet](https://github.com/megvii-research/NAFNet) (MIT, © megvii-model), which builds on [BasicSR](https://github.com/XPixelGroup/BasicSR) (Apache-2.0). `Branch`, `FreMLP` and `EBlock` in `NAFNetEBlock_arch.py` are adapted from [DarkIR](https://github.com/cidautai/DarkIR) (MIT). The configs are adapted from NAFNet's REDS configs. Example images in `figures/` come from publicly shared memes and are included only to illustrate the results.
