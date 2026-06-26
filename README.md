# Gender and Age Prediction — CNN

A multi-output Convolutional Neural Network that predicts a person's **gender** (classification) and **age** (regression) from a single facial image. Built with TensorFlow/Keras on the UTKFace dataset as an exercise for a Digital Image Processing course.

## Overview

The model uses a shared convolutional backbone that branches into two heads, learning both tasks jointly from the same feature representation:

- **Gender head** — binary classification (Male / Female) with a sigmoid output and binary cross-entropy loss.
- **Age head** — regression with a ReLU output and mean absolute error (MAE) loss.

A single forward pass produces both predictions at once.

## Dataset

[UTKFace](https://susanqq.github.io/UTKFace/) — a large face dataset with age, gender, and ethnicity labels encoded in each filename (`age_gender_ethnicity_*.jpg`). Labels are parsed directly from the filenames. Images are converted to grayscale, resized to 128×128, and normalized to the `[0, 1]` range before training.

## Model Architecture

```
Input (128 × 128 × 1)
  → Conv2D(32)  → MaxPool
  → Conv2D(64)  → MaxPool
  → Conv2D(128) → MaxPool
  → Conv2D(256) → MaxPool
  → Flatten
  ├─ Dense(256) → Dropout(0.4) → Dense(1, sigmoid)  → gender_out
  └─ Dense(256) → Dropout(0.4) → Dense(1, relu)     → age_out
```

- **Optimizer:** Adam
- **Losses:** binary cross-entropy (gender) + MAE (age)
- **Training:** 30 epochs, batch size 32, 20% validation split

## Workflow

1. **Data loading** — parse age and gender labels from UTKFace filenames into a DataFrame.
2. **Exploratory analysis** — visualize the age distribution, gender balance, and a grid of sample images.
3. **Feature extraction** — load images as grayscale, resize to 128×128, reshape, and normalize.
4. **Model training** — fit the multi-output CNN on both targets simultaneously.
5. **Evaluation** — plot gender accuracy/loss and age MAE curves over training.
6. **Inference** — run predictions on individual test images and compare against ground-truth labels.

## Requirements

- Python 3.x
- `tensorflow` / `keras`
- `numpy`, `pandas`
- `matplotlib`, `seaborn`
- `Pillow`, `tqdm`

## Usage

1. Download the UTKFace dataset and update `BASE_DIR` to point at the image folder.
2. Open `Gender_and_Age_Prediction_-_CNN.ipynb` and run the cells in order.
3. Adjust the `image_index` in the prediction cells to test the trained model on different samples.

## Notes

- This was a learning exercise for a Digital Image Processing class; it favors clarity over production tuning. Accuracy can be improved with RGB input, data augmentation, deeper or pretrained backbones, and class balancing.
- The feature extractor uses grayscale (single-channel) input; to switch to RGB, drop the channel-reshape step and set `input_shape` to `(128, 128, 3)`.
