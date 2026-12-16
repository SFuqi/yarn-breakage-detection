# YarnBreak-MWSA

GPU implementation of **Online Industrial Visual Anomaly Detection Using Temporal Aggregation Representations: A Case Study of Yarn Breakage Detection in Warp Knitting**.

The detector learns from normal yarn tiles and uses a memory bank to score test tiles. A run prints two percentages, image-level AUROC (I-AUROC) and pixel-level AUROC (P-AUROC). It writes no checkpoints, predictions, plots, or metric files.

## Data availability

The industrial dataset is currently private. This repository contains only source code and instructions. The optional demo generates artificial textures locally from a mathematical pattern. It tests the software path and cannot reproduce the industrial benchmark scores. Use your own labeled sequences for quantitative evaluation.

## Installation

The tested environment uses Python 3.10, an NVIDIA GPU, PyTorch 2.1.0 with CUDA 11.8, and torchvision 0.16.0. In a fresh Python 3.10 environment, run these commands from the repository root.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The check must return `True`. On first use, torchvision downloads the ImageNet-1K V1 weights for Wide ResNet-50-2. For offline use, put the [same checkpoint](https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth) in the `checkpoints` directory under `torch.hub.get_dir()` before running.

## Quick start

```bash
python make_demo.py demo
python run.py --dataset_path demo
```

The first command creates 12 normal training tiles and 12 labeled test tiles in an empty folder. The second trains the full detector and evaluates both metrics. For an existing dataset, run only the second command with its root path.

## Input layout

```text
data/
  train/
    0_good/
      0001.bmp
      0002.bmp
  test/
    0_good/
      0101.bmp
    1_duansha/
      0201.bmp
  ground_truth/
    1_duansha/
      0201_mask.png
```

- Supply 256 x 256 tiles in BMP, PNG, JPEG or TIFF format. Grayscale inputs are decoded as three channels.
- Use at least two normal training tiles and at least one test tile from each class. Train and test sequences must be disjoint.
- Supply one 256 x 256 binary PNG mask per defective tile. Use 0 for background and 255 or 1 for the break. The filename is the full image stem followed by `_mask.png`. For a stem ending in `_duansha`, the loader also checks the name without that suffix. Normal masks are implicit zeros.
- A missing, reused, empty or incorrectly sized defect mask stops evaluation.

```bash
python run.py --dataset_path data --batch_size 16 --seed 0 --workers 0
```

The seed controls shuffling, patch subsampling and random projection. A smaller training batch can reduce peak memory, but changes the batch statistics used to learn the fusion weights. Numerical results can vary across hardware and software versions.

## From camera frames to tiles

Skip this step for prepared tiles. For one aligned camera sequence, place frames in a directory with chronologically numbered names. Set the fixed region of interest (ROI) and Gaussian standard deviation in pixels for that camera. For example, on 1280 x 40 frames, the following command uses rows 8 through 31 inclusive and a standard deviation of 4 pixels. These values illustrate usage.

```bash
python aggregate.py frames tiles --top 8 --bottom 32 --sigma 4
```

The script sorts filenames in natural numeric order. Each column is projected to one intensity using normalized Gaussian weights centered vertically in the ROI. Groups of 256 consecutive rows form non-overlapping windows, with time running downward. Each 1280-pixel-wide window produces five square tiles. Incomplete final windows are omitted. Use a separate empty output directory per sequence. Assign all tiles from the same source sequence to the same split and annotate test defects in tile coordinates.

## Implementation

1. A frozen Wide ResNet-50-2 produces stage 2 and stage 3 features. Multiscale wavelet-based salient attention (MWSA) combines channel attention, spatial attention and gated high-frequency energy. The high-frequency branch includes the low-frequency reference and local contrast.
2. Only three shared logits are optimized. Their softmax weights start at 0.34, 0.33 and 0.33. Adam runs for two epochs at a learning rate of 0.01. The objective combines compactness around the normalized patch batch mean and a negative entropy term weighted by 0.01.
3. The pipeline collects descriptors during the second epoch before each batch update. A sparse signed projection maps 1536 dimensions to 128 for batched farthest-first selection. The bank retains 1% of the original descriptors. Inference uses the final fusion weights.
4. Each patch score is the mean Euclidean distance to its three nearest bank vectors. The maximum patch score determines the image score. Interpolation, Gaussian smoothing and a vertical line prior with weight 0.85 refine the pixel scores. The prior assumes a vertical time axis.
5. I-AUROC ranks all test tiles. P-AUROC pools all test pixels, including normal tiles. Both metrics give half credit for tied scores. Test labels and masks are used only for evaluation.

Projection, model operations, coreset selection, neighbor search, localization and AUROC run on CUDA. File decoding and data loading use the host. When GPU space is limited, the code keeps projected descriptors and reconstructs selected original vectors by replaying batches with their recorded fusion logits. No private feature cache is written to disk.

## Acknowledgments

This work builds on PatchCore and SA-PatchCore. Related implementations include [PatchCore inspection](https://github.com/amazon-science/patchcore-inspection) and [PatchCore anomaly detection](https://github.com/hcw-00/PatchCore_anomaly_detection). The backbone and pretrained weights are provided by torchvision.
