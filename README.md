<h1 align="center">ResNet-18 Animal Classification on PASCAL VOC 2012</h1>

<p align="center">
  <strong>Transfer learning for multi-label image classification of six animal classes</strong><br>
</p>

<!-- TODO: Add badges only if you have real links/statuses (license, Python version, CI, etc.). -->

## 1. Introduction

This project studies transfer learning with a ResNet-18 model pretrained on ImageNet-1K. The original 1,000-class output layer is replaced with six independent outputs for **bird, cat, cow, dog, horse, and sheep**.

The task is **multi-label image classification**: one image may contain several target species at once. The model predicts whether each species is present in the image. This project does not predict bounding boxes or segmentation masks.

**Project objective:** We evaluate the feature transferability of a pretrained ResNet-18 model adapted to six-class multi-label animal recognition using a balanced 350-image training/validation split from PASCAL VOC 2012. Specifically, we compare freezing the backbone (training only the new classification head) versus fine-tuning the entire network to understand the trade-offs between parameter efficiency, overfitting on small data, and generalization on the remaining 3,826 animal images.

**Main questions:**

- How well does a pretrained ResNet-18 classify the six animal labels?
- How does a frozen-backbone (head-only) model compare with full-network fine-tuning?
- Which classes are most often missed or falsely predicted?

## II. Experiments

The data are from [PASCAL VOC 2012](https://www.kaggle.com/datasets/huanghanchina/pascal-voc-2012). Image-level labels are read from the VOC XML annotations. The labeled pool contains **4,176 images with at least one of the six target animals**.

### 1. Dataset and split

| Class | Train positives | Validation positives | Holdout positives |
|:---|---:|---:|---:|
| Bird | 50 | 19 | 698 |
| Cat | 52 | 16 | 1,012 |
| Cow | 49 | 20 | 236 |
| Dog | 54 | 17 | 1,218 |
| Horse | 54 | 14 | 414 |
| Sheep | 49 | 19 | 258 |

A reproducible multi-label balancing procedure selected 350 images: **270 train, 70 validation, and 10 reserve**. The reserve and every other animal-containing image form the **3,836-image holdout test set**. Train, validation, and holdout image IDs do not overlap. Each image can contribute a positive label to more than one class, so class-positive counts are not mutually exclusive.

> **Evaluation note:** the holdout is sampled from the labeled Kaggle VOC pool. It is not the hidden official PASCAL VOC challenge test set.

### 2. Evaluation Metrics

To compare multi-label classification performance across the six animal classes, this experiment reports **mean Average Precision (mAP)** and **Macro F1-Score**. AP/mAP use the confidence ranking and do not depend on a decision threshold. Precision, recall, F1, and confusion counts use a fixed probability threshold of **τ = 0.5**; threshold tuning was not performed.

| Metric | Formula | Description |
|:---:|:---|:---|
| $\text{AP}_c$ | $\frac{1}{N_c^+} \sum_{k=1}^{N} P_c(k) \cdot \mathbf{1}\{y_c^{(k)} = 1\}$ | Average precision for class $c$, computed from ranked confidence scores. $N_c^+$ is the total number of positive samples; $P_c(k)$ is the precision at cutoff $k$, and $\mathbf{1}\{y_c^{(k)} = 1\}$ equals $1$ if the $k$-th ranked sample belongs to class $c$ (and $0$ otherwise). |
| mAP | $\displaystyle \frac{1}{6}\sum_{c=1}^{6} AP_c$ | Mean AP, giving each animal class equal weight. |
| Precision<sub>c</sub> | $\displaystyle \frac{TP_c}{TP_c+FP_c}$ | Of the images predicted positive for class $c$, the fraction that is positive in the VOC labels. |
| Recall<sub>c</sub> | $\displaystyle \frac{TP_c}{TP_c+FN_c}$ | Of the images labeled positive for class $c$, the fraction found by the model. |
| Macro F1 | $\displaystyle \frac{1}{6}\sum_{c=1}^{6}\frac{2P_cR_c}{P_c+R_c}$ | Average of the six per-class F1 scores; each class contributes equally. Calculated at $\tau=0.5$. |
| Confusion matrix | $\begin{bmatrix}TN_c & FP_c\\FN_c & TP_c\end{bmatrix}$ | One binary confusion matrix per class. Rows are actual labels and columns are model predictions at $\tau=0.5$. |

The holdout has unequal class supports, so Macro-F1 complements mAP by reporting threshold-based performance with equal weight for each class. `BCEWithLogitsLoss` is the training objective, not an evaluation metric. It combines sigmoid and binary cross-entropy in a numerically stable form; see the [PyTorch documentation](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).

### Example data

<p align="center">
  <img src="assets/readme_examples/bird_true_positive.jpg" width="30%" alt="VOC bird image correctly classified"><br>
  <em>Figure 1. Example labeled as bird and correctly predicted by head-only (confidence 0.9994).</em>
</p>

## III. Backbone Architecture: ResNet-18

The backbone is [Torchvision ResNet-18](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), initialized with ImageNet-1K V1 pretrained weights. Its residual blocks use skip connections; when the input and output dimensions match, the block can be expressed as:

$$y = \mathcal{F}(x, \{W_i\}) + x$$

For this image-classification task, the convolutional feature extractor is kept through Global Average Pooling (GAP). A 224×224 RGB input is reduced to a **512-dimensional feature vector** $h$ before the task-specific classifier. The six-class ResNet-18 used here has **11,179,590 parameters** after replacing its original 1,000-class layer.

<!-- Add your architecture drawing at this path, then uncomment/use the image tag. -->
<!-- Save your image as: assets/readme_examples/resnet18_architecture.png -->
<p align="center">
  <img src="assets/readme_examples/resnet18_architecture.png" width="85%" alt="ResNet-18 architecture adapted for six-class multi-label animal classification">
  <br>
  <em>Figure 2. Architecture of ResNet-18 adapted for six-class multi-label animal classification.</em>
</p>

## IV. Classification Head & Training Strategies

### 1. Task-Specific Classification Head

The ImageNet classifier `Linear(512, 1000)` is replaced by a single fully connected layer for the six target classes. For a pooled feature vector $h\in\mathbb{R}^{512}$, the head computes:

$$z = W_{head}h+b_{head},\qquad \hat{y}_c=\sigma(z_c),\qquad W_{head}\in\mathbb{R}^{6\times512}$$

The six sigmoid outputs are independent class probabilities, so an image can receive more than one positive label. The models are optimized with mean Binary Cross-Entropy with Logits over the six labels and the training batch:

$$\mathcal{L}_{BCE}=-\frac{1}{6B}\sum_{n=1}^{B}\sum_{c=1}^{6}\left[y_{nc}\log\sigma(z_{nc})+(1-y_{nc})\log(1-\sigma(z_{nc}))\right]$$

### 2. Comparison of Training Strategies

Both strategies use the same train/validation split and start from the same ImageNet-1K V1 weights. The optimizer is **AdamW** (not Adam).

| Hyperparameter / setting | Strategy 1: Head-only (frozen backbone) | Strategy 2: Full fine-tuning |
|:---|:---|:---|
| Backbone weights | Frozen  | Trainable |
| Trainable parameters | 3,078 (about 0.03% of 11,179,590) | 11,179,590 (100%) |
| Optimizer and learning rate | AdamW; classifier LR = $1\times10^{-3}$ | AdamW; backbone LR = $1\times10^{-5}$, classifier LR = $1\times10^{-3}$ |
| Weight decay | $1\times10^{-4}$ | $1\times10^{-4}$ |
| Batch size / maximum epochs | 16 / 20 | 16 / 20 |
| Early stopping | Patience 5; stopped after epoch 19 | Patience 5; stopped after epoch 8 |
| Best checkpoint | Epoch 14; validation BCE loss = 0.3988 | Epoch 3; validation BCE loss = 0.4451 |
| Main trade-off | Efficiently learns a small classifier while preserving pretrained features | Can adapt the visual features, but has more capacity to overfit a small training set |

<!-- TODO: Explain any changes you make to the transforms, optimizer, learning rates, or schedule. -->

## V. Results

| Training mode | Evaluation set | mAP | Macro F1 | AP Bird | AP Cat | AP Cow | AP Dog | AP Horse | AP Sheep |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| Head-only (frozen backbone) | Validation (70) | 0.7582 | 0.5811 | 0.6179 | 0.8968 | 0.8131 | 0.5848 | 0.7531 | 0.8835 |
| Head-only (frozen backbone) | Holdout test (3,836) | **0.8708** | **0.7808** | **0.9793** | **0.9172** | 0.7246 | **0.8651** | **0.8970** | **0.8417** |
| Fine-tune (full network) | Validation (70) | 0.7324 | 0.5004 | 0.5699 | 0.8340 | **0.8534** | **0.6470** | 0.6623 | 0.8276 |
| Fine-tune (full network) | Holdout test (3,836) | 0.8273 | 0.6860 | 0.9677 | 0.8505 | 0.6746 | 0.8253 | 0.8253 | 0.8205 |

The selected head-only checkpoint is epoch 14 (validation loss 0.3988); the selected fine-tune checkpoint is epoch 3 (validation loss 0.4451). On this split, head-only is higher on holdout mAP by 0.0435 and Macro-F1 by 0.0948.

<!-- TODO: Add your own short interpretation. State the comparison and point to evidence in the tables/plots. -->

## VI. Training Curves and Confusion Matrices

<p align="center">
  <img src="runs/voc_animals_350_fulltest/training_curves.png" width="95%" alt="Training and validation loss, validation mAP and Macro-F1 by epoch"><br>
  <em>Figure 3. Train/validation loss, validation mAP, and validation Macro-F1 by epoch. Vertical lines mark the checkpoints selected by validation loss.</em>
</p>

<p align="center">
  <img src="runs/voc_animals_350_fulltest/confusion_matrix_validation.png" width="95%" alt="Per-class validation confusion matrices"><br>
  <em>Figure 4. Validation confusion matrices, one for each class and training mode.</em>
</p>

<p align="center">
  <img src="runs/voc_animals_350_fulltest/confusion_matrix_unseen_test.png" width="95%" alt="Per-class holdout confusion matrices"><br>
  <em>Figure 5. Holdout confusion matrices, one for each class and training mode.</em>
</p>

For a multi-label problem, each class has its own confusion matrix. Rows are the actual labels and columns are predictions. A high false-negative count means the model misses actual examples; a high false-positive count means it assigns the label to images whose VOC label is negative.

## VII. Example Predictions and Error Review

<table>
  <tr>
    <th>Correct positive</th>
    <th>False negative</th>
    <th>Borderline false positive</th>
  </tr>
  <tr>
    <td><img src="assets/readme_examples/bird_true_positive.jpg" width="210" alt="Correct bird prediction"></td>
    <td><img src="assets/readme_examples/bird_small_false_negative.jpg" width="210" alt="Small bird missed by model"></td>
    <td><img src="assets/readme_examples/bird_borderline_false_positive.jpg" width="210" alt="Bird score slightly above threshold"></td>
  </tr>
  <tr>
    <td>2008_001679 · actual bird=1 · score 0.9994 · predicted 1</td>
    <td>2008_006802 · actual bird=1 · score 0.4882 · predicted 0</td>
    <td>2010_000351 · actual bird=0 · score 0.5121 · predicted 1</td>
  </tr>
</table>

The missed bird's largest VOC box covers about 0.9% of the image, which makes small object size a plausible factor to inspect. The false positive is only slightly above the 0.5 threshold. These are observations to guide image review, not explanations of the model's internal reasoning. VOC labels may also omit or treat ambiguous objects differently; check the original image and XML annotation before making a claim about the cause.

- [Browse every validation prediction with thumbnails](runs/voc_animals_350_fulltest/validation_predictions.html)
- [Browse selected correct and incorrect holdout examples](runs/voc_animals_350_fulltest/test_examples.html)
- [Per-class precision, recall, F1 and confusion counts on validation](runs/voc_animals_350_fulltest/metrics_validation.csv)
- [Per-class precision, recall, F1 and confusion counts on holdout](runs/voc_animals_350_fulltest/metrics_unseen_test.csv)

## VIII. Conclusion and Limitations

For this seed and split, the head-only model has higher holdout mAP and Macro-F1 than full fine-tuning. Fine-tuning's train loss decreases sharply while validation loss rises after its early epochs, consistent with overfitting on a small training set. This is evidence from one experiment, not proof that freezing the backbone is always preferable.

The validation set contains 70 images, so per-class metrics can vary considerably. The 3,836-image holdout is more informative for this run, but it is drawn from the same labeled Kaggle VOC pool and is not an independent external dataset. The checkpoint is selected by validation loss; its mAP/F1 need not be the best achievable during training. Prediction-error notes are heuristic and should be checked against images and annotations.

<!-- TODO: Add what you would change or test next (more data, repeated seeds, threshold tuning, etc.). -->


## IX. Project Files

```text
.
├── train_voc_animals.py                 # Shared VOC parsing, transforms, model helpers
├── experiment_voc_animals_fulltest.py   # Balanced 350-image run and full holdout evaluation
├── requirements.txt
├── README_TEMPLATE.md                   # This editable report template
└── runs/voc_animals_350_fulltest/
    ├── REPORT.md                         # Detailed results and interpretation
    ├── README.md                         # Run-specific artifact guide
    ├── model_comparison.csv              # Four model/evaluation rows
    ├── metrics_validation.csv            # Validation class metrics and confusion counts
    ├── metrics_unseen_test.csv           # Holdout class metrics and confusion counts
    ├── predictions_validation.csv        # Every validation image/class score
    ├── predictions_unseen_test.csv       # Every holdout image/class score
    ├── split_manifest.csv                # Image IDs and split assignment
    ├── training_curves.png
    ├── confusion_matrix_validation.png
    ├── confusion_matrix_unseen_test.png
    ├── validation_predictions.html       # Thumbnail prediction table
    └── test_examples.html                # Selected error/correct examples
```

## References

1. [PASCAL VOC 2012 dataset on Kaggle](https://www.kaggle.com/datasets/huanghanchina/pascal-voc-2012).
2. [PASCAL VOC 2012 challenge and dataset](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/).
3. [Torchvision ResNet-18 model and pretrained weights](https://pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html).
4. [PyTorch `BCEWithLogitsLoss`](https://pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html).
5. He, K., Zhang, X., Ren, S., and Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://doi.org/10.1109/CVPR.2016.90). CVPR.
