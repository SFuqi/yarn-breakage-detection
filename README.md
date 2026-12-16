# YarnBreak-MWSA

Code for **Online Industrial Visual Anomaly Detection Using Temporal Aggregation Representations: A Case Study of Yarn Breakage Detection in Warp Knitting**.

## Quick start

Use Python 3.10 and an NVIDIA GPU. The industrial dataset is private. To try the detector with synthetic images, run the following commands from the repository root.

```bash
python -m pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python make_demo.py demo
python run.py --dataset_path demo
```

The first run downloads pretrained weights. The detector reports image-level AUROC (I-AUROC) and pixel-level AUROC (P-AUROC).

## Your own data

Use 256 x 256 tiles and one binary PNG mask per defective test tile. Keep training and test sequences separate.

```text
data/
  train/0_good/              001.bmp, 002.bmp
  test/0_good/               003.bmp
  test/1_duansha/            004.bmp
  ground_truth/1_duansha/    004_mask.png
```

```bash
python run.py --dataset_path data
```

## Acknowledgments

This work builds on PatchCore and SA-PatchCore. Related code includes [patchcore-inspection](https://github.com/amazon-science/patchcore-inspection) and [PatchCore_anomaly_detection](https://github.com/hcw-00/PatchCore_anomaly_detection).
