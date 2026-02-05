# YOLO From Scratch — Object Detection Project

A small object detector inspired by YOLO, implemented in PyTorch for a course/resume project. It uses a ResNet backbone, an FPN neck, and anchor-based heads with GIoU loss. You can train on **Pascal VOC** (full dataset) or on **synthetic data** for quick tests.

---

## What’s in the project

- **Model:** Backbone (ResNet18) → FPN (3 scales) → 3 detection heads (class, objectness, bbox per scale).
- **Loss:** Anchor assignment by IoU, then GIoU for boxes, cross-entropy for class, BCE for objectness.
- **Data:** Pascal VOC (torchvision, with download) or a small synthetic dataset if no VOC path is set.
- **Training:** One script to train; config in `config/default.yaml`.
- **Utils:** IoU/GIoU, NMS, box encode/decode, and a script to draw boxes on images.

---

## Project layout

```
YOLO-From_Scartch/
  config/
    default.yaml       # data paths, batch size, epochs, loss weights
  src/
    models/            # backbone, fpn, head, detector
    data/              # dataset + VOC loader
    losses/            # detection_loss
    utils/             # boxes (IoU, NMS), visualize
    train.py           # training loop
  scripts/
    visualize.py       # draw boxes on images
    eval.py            # load model and run on val set
  checkpoints/         # saved after training (created automatically)
  data/                # optional: put voc here (or set voc_root in config)
  requirements.txt
  README.md
```

Nothing else is required; no extra repos or hidden folders.

---

## Setup

```bash
pip install -r requirements.txt
```

(Optional: use a venv: `python -m venv .venv` then activate it.)

---

## How to run

**Train (synthetic data, no download)**  
Config has `voc_root: null` by default, so training uses a small synthetic dataset:

```bash
python -m src.train --epochs 5 --batch_size 8
```

**Train (Pascal VOC, e.g. on Colab)**  
Set the VOC root in config or via CLI. Data will download on first run:

```bash
# In config/default.yaml set:  voc_root: ./data/voc
# Or:
python -m src.train --voc_root ./data/voc --epochs 50 --batch_size 16
```

**Visualize**  
Draw ground-truth (or later, predictions) on a few images:

```bash
python scripts/visualize.py --out_dir vis_out
```

**Eval**  
Run the model on the val set (needs a trained checkpoint):

```bash
python scripts/eval.py --checkpoint checkpoints/epoch_4.pt
```

---

## Google Colab (train and save to Drive)

Use the notebook **`colab_train.ipynb`**:

1. Upload `colab_train.ipynb` to Colab (or open it from Drive after uploading the project).
2. Run the cells in order. The first cell mounts Google Drive; you’ll be asked to sign in.
3. In the **Settings** cell, set:
   - `DRIVE_ROOT`: folder in Drive where checkpoints and (optionally) VOC data are stored (e.g. `"/content/drive/MyDrive/YOLO-From_Scartch"`).
   - `EPOCHS`, `BATCH_SIZE`, `USE_VOC` as you like.
   - `PROJECT_IN_DRIVE`: if the project code is already in Drive, set this to that folder path; otherwise leave `None` to clone from GitHub.
4. Run all cells. Training will save checkpoints to `DRIVE_ROOT/checkpoints/` (e.g. `epoch_0.pt`, `epoch_1.pt`, …). If `USE_VOC` is True, Pascal VOC is downloaded to `DRIVE_ROOT/data/voc/`.

After the run, your checkpoints and optional VOC data stay in Google Drive.

---

## Config (config/default.yaml)

- **model:** `num_classes` (20 for VOC), `backbone`, `fpn_channels`, anchor sizes.
- **data:** `voc_root` (or null for synthetic), `img_size`, `batch_size`, `num_workers`.
- **train:** `epochs`, `lr`, `checkpoint_dir`, `log_interval`.
- **loss:** `cls_weight`, `obj_weight`, `reg_weight`, `bbox_loss` (e.g. giou).

Change these to match your environment (e.g. smaller batch on a laptop, larger on Colab).

---

## Reference

Used in: `Computer_Vision_Deep_Learning_Resume.tex`
