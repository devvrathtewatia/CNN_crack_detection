# Metal Surface Defect Classification with CNN

A small computer vision project that uses a Convolutional Neural Network
(CNN) to classify metal surface images into six types of defects. The
goal is to make it easier to identify common surface defects from an
image.

## What this project does

-   Takes a grayscale image of a metal surface.
-   Predicts which of six defect types the image most likely belongs to.
-   Shows the predicted class and the model's confidence scores.
-   Evaluates model performance with accuracy, class-wise scores, and
    confusion matrices.
-   Uses five-fold cross-validation to check how consistently the model
    performs across different parts of the dataset.

## Defect types

The model predicts one of these six classes:

1.  **Crazing** --- a network of fine, shallow cracks.
2.  **Inclusion** --- unwanted material or particles within the metal.
3.  **Patches** --- uneven or patch-like areas on the surface.
4.  **Pitted** --- small pits or holes on the surface.
5.  **Rolled** --- marks or patterns associated with the rolling
    process.
6.  **Scratches** --- lines or grooves on the surface.

## Dataset

This project uses the **Metal Surface Defects Dataset (NEU surface
defect dataset)**, with 1,800 grayscale images in total: 300 images for
each of the six classes.

The original folder split used by the project contains:

  Split             Images   Images per class
  ------------ ----------- ------------------
  Training           1,656                276
  Validation            72                 12
  Test                  72                 12
  **Total**      **1,800**            **300**

The dataset itself is not included in this repository. Please obtain it
from its original source and place it in the folder structure expected
by the scripts. The expected directory name in this project is:

``` text
data/
└── Metal Surface Defects Data/
    ├── train/
    │   ├── Crazing/
    │   ├── Inclusion/
    │   ├── Patches/
    │   ├── Pitted/
    │   ├── Rolled/
    │   └── Scratches/
    ├── valid/
    │   ├── Crazing/
    │   ├── Inclusion/
    │   ├── Patches/
    │   ├── Pitted/
    │   ├── Rolled/
    │   └── Scratches/
    └── test/
        ├── Crazing/
        ├── Inclusion/
        ├── Patches/
        ├── Pitted/
        ├── Rolled/
        └── Scratches/
```

Folder names and class names should match exactly.

## Model

The project uses a custom CNN built with TensorFlow/Keras. The saved
model used for the reported final test evaluation has **305,446
parameters**. The model includes Batch Normalization and Dropout. The
reported test model is a fresh retrain using BatchNormalization momentum
0.90:

``` text
models/metal_defect_cnn_bn09.keras
```

`models/metal_defect_cnn_bn_calibrated.keras` is a different artifact:
the original baseline with its BN moving statistics recalculated using
training images. It reached only **26/72** on validation.

### BatchNorm train/inference gap

The baseline's inference failure is strongly associated with stale
BatchNormalization moving statistics. A fresh momentum 0.99 run stayed
at chance-level inference accuracy through epoch 8; with `train.py`'s
patience of 6, simulated early stopping selects epoch 1. At momentum
0.90, validation accuracy rose above 90% by epoch 2. The baseline's
`block1_bn1` stored variance is about 0.593, consistent with the initial
unit variance contribution remaining after 52 updates at momentum 0.99.
See `outputs/bn_probe/momentum_history.csv`,
`outputs/bn_probe/momentum_curves.png`, and
`outputs/bn_probe/bn_validation_stats.csv`. This evidence uses one seed;
the original baseline training script is unavailable, and early stopping
was simulated from recorded losses rather than rerun on that checkpoint.

Model files may be too large to include in a source repository. If the
model is not present after cloning, train or obtain the model file
separately before running prediction or evaluation.

## Results

### Five-fold cross-validation

The model was evaluated using stratified, grouped five-fold
cross-validation across all 1,800 images.

  Metric                Mean ± standard deviation
  ------------------- ---------------------------
  Accuracy                     **99.06% ± 0.87%**
  Balanced accuracy            **99.06% ± 0.87%**
  Macro F1-score               **99.06% ± 0.87%**

Each outer fold evaluated 360 images, with 60 images from each class.
Exact pixel-identical duplicate images were kept in the same fold.

**Important note:** this cross-validation run used all 1,800 images,
including images that were in the original training, validation, and
test folders. Therefore, these results are cross-validation estimates
across the full dataset, not a separate external test result. Do not
describe them as performance on an untouched test set.

### Original holdout test evaluation

Before running cross-validation, the saved model was evaluated on the
original 72-image test split:

  Metric                                   Result
  ------------------- ---------------------------
  Accuracy              **97.22% (70/72 images)**
  Balanced accuracy                    **97.22%**
  Macro F1-score                       **0.9722**

The test split contained 12 images per class. Two images were
misclassified:

-   `Pa_10.bmp`: actual class **Patches**, predicted **Crazing**.
-   `PS_108.bmp`: actual class **Pitted**, predicted **Inclusion**.

Because the later cross-validation run included these original test
images, the 72-image result should be described as the original holdout
evaluation, not as a new independent test after cross-validation.

## Requirements

The project was developed with Python and TensorFlow/Keras. The main
packages used by the scripts include:

-   TensorFlow
-   NumPy
-   Matplotlib
-   scikit-learn
-   Pillow

The exact installed versions may vary. If the repository contains a
`requirements.txt` file, use it to install the pinned dependencies.

## Setup

The commands below are for Linux. Run them from the project folder.

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

If a `requirements.txt` file is available:

``` bash
pip install -r requirements.txt
```

Otherwise, install the main packages:

``` bash
pip install tensorflow numpy matplotlib scikit-learn pillow
```

Place the dataset in the expected directory structure and make sure the
required model file is available before running evaluation or
prediction.

## Run a prediction

To classify one image, run:

``` bash
python predict.py "data/Metal Surface Defects Data/test/Patches/Pa_101.bmp"
```

The script prints the predicted class, confidence, and top three
predictions.

## Evaluate the saved model

To evaluate the model on the original test split and generate the report
and confusion matrix, run:

``` bash
python evaluate_model.py
```

This uses the saved model and does not retrain it.

## Run cross-validation

To run stratified, grouped five-fold cross-validation:

``` bash
python cross_validate.py
```

This trains a model for each fold and can take some time on a CPU. It
uses all 1,800 images, so run it when you are ready for a full
evaluation.

## Other diagnostic scripts

These scripts were used to investigate the original model's poor
inference performance:

``` bash
python diagnose_validation.py
python probe_model_modes.py
python calibrate_batchnorm.py
```

-   `diagnose_validation.py` reports validation predictions and
    class-wise performance.
-   `probe_model_modes.py` compares predictions in inference mode and
    training mode. Training-mode accuracy is diagnostic only and should
    not be used as a final score.
-   `calibrate_batchnorm.py` recalculates Batch Normalization statistics
    and saves a separate calibrated model. Keep the original checkpoint
    unchanged.

## Outputs

The scripts save evaluation reports, prediction tables, and confusion
matrices in the `outputs/` directory. The exact files depend on which
scripts have been run.

## Limitations

-   The dataset is small compared with many real-world industrial
    inspection datasets.
-   Images come from a known dataset and may not represent every metal
    type, camera, lighting condition, or factory environment.
-   Confidence scores are model estimates; they are not a guarantee that
    a prediction is correct.
-   High cross-validation scores do not prove that the model will
    achieve the same results on new images from a different factory or
    imaging setup.
-   The model classifies the whole image. It does not draw a box around
    a defect or measure its size.

## Possible next steps

-   Test the model on images collected in a different setting.
-   Add a simple interface for uploading an image and viewing the
    prediction.
-   Keep a separate set of new images for a final evaluation.
-   Review incorrect predictions and add more examples of confusing
    defect types.

## Author

**Devvrath Tewatia**

Project repository:
[CNN_crack_detection](https://github.com/devvrathtewatia/CNN_crack_detection)
