# Roof Segmentation from Satellite Images

Binary segmentation of roofs in 256×256 satellite images. 25 labeled images for training, 5 unlabeled images for prediction.

## Results

5-fold cross-validation on the 25 labeled images:

| Fold | Dice | IoU |
|---|---|---|
| 0 | 0.797 | 0.665 |
| 1 | 0.701 | 0.589 |
| 2 | 0.809 | 0.683 |
| 3 | 0.849 | 0.741 |
| 4 | 0.826 | 0.706 |
| **Mean ± std** | **0.797 ± 0.057** | **0.677 ± 0.057** |

Predicted masks for the 5 test images are in `outputs/predictions/` (same format as the labels: white = roof).

![Test predictions](outputs/test_predictions.png)

## Approach

- **Model:** U-Net with an ImageNet-pretrained ResNet34 encoder (`segmentation_models_pytorch`). 25 images are too few to learn visual features from scratch.
- **Validation:** 5-fold cross-validation, since the test images have no labels and a single split of 5 images would be too noisy.
- **Augmentation:** horizontal/vertical flips, 90° rotations, slight brightness/contrast changes. Satellite images have no "up", so these stay realistic.
- **Loss:** BCE + Dice (equal weights). Roofs cover only ~17 % of the pixels; Dice counteracts this imbalance.
- **Training:** Adam, lr 1e-4, batch size 4, 50 epochs per fold (~4 min in total on an Apple GPU via MPS).
- **Model selection:** best epoch per fold by validation IoU.
- **Prediction:** ensemble of the 5 fold models (averaged probabilities, threshold 0.5).

![Augmentation](outputs/augmentation.png)

## Observations and limitations

![Validation fold 1](outputs/val_fold1.png)

- **Coarse labels:** roofs are labeled as rough quadrilaterals, so a perfect IoU is not achievable. Predictions have rounder corners than the labels.
- **Fold 1 is weaker mainly because of one image** (278.png, IoU 0.10). The model misses most of its roofs. Either the model struggles with this scene, or the label does not align well with the image. I have not verified which.
- **Typical errors:** roofs cut off at the image border are often missed; a few small false-positive specks appear.
- **Black no-data regions** in some images are correctly predicted as background.
- **Slightly optimistic scores:** the best epoch is selected on the same validation set that is reported.
- **Reproducibility:** seeds are fixed, but GPU computations are not fully deterministic, so results vary slightly between runs.

## Possible next steps

- Longer training with a learning rate scheduler (fold 4 was still improving at epoch 50).
- Post-processing: remove small regions, fit rectangles to match the label shape.
- Test-time augmentation (flips/rotations at prediction time).
- Report precision and recall to distinguish over- from under-segmentation.

## Project structure

```
src/
├── config.py       # paths and hyperparameters
├── dataset.py      # dataset, image/mask pairing, folds
├── transforms.py   # augmentation
├── model.py        # U-Net
├── losses.py       # BCE + Dice loss
├── metrics.py      # Dice, IoU
├── train.py        # cross-validation training
├── predict.py      # ensemble prediction on test images
└── visualize.py    # figures in outputs/
```

## Usage

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place the data as follows:

```
data/
├── images/   # labeled images
├── labels/   # masks with the same file names
└── test/     # unlabeled images
```

Then run:

```bash
python -m src.train       # trains 5 folds, saves checkpoints/fold_*.pt
python -m src.predict     # writes masks to outputs/predictions/
python -m src.visualize   # creates the figures in outputs/
```
