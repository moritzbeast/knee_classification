# Knee Osteoarthritis: KL Grade Classification

Classification of knee X-rays into the 5 Kellgren-Lawrence (KL) grades with a ResNet-18.

## Data

2,352 knee X-rays (grayscale, 224×224 px), labeled with KL grade 0-4:

| KL grade | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Images | 932 (39.6 %) | 428 (18.2 %) | 615 (26.1 %) | 306 (13.0 %) | 71 (3.0 %) |

`create_folds.py` makes a stratified 80/20 train/test split (1,881 / 471 images) and 5 stratified folds on the train part (seed 42). The data is not part of the repository; the images are expected in `data/Labeled/<grade>/`.

## Usage

```bash
pip install -r requirements.txt

python create_folds.py                              # test split + 5 folds (data/CSVs/)
python visualize_augmentation.py                    # optional: augmentation examples
python main.py -epochs 50                           # train one model per fold (final configuration)
python evaluate.py -output_dir sessions/final_model # test set, per fold + ensemble
```

Arguments of `main.py`: `-backbone` (resnet18/34/50), `-epochs`, `-bs`, `-lr`, `-wd`, `-seed`, `-no_augment`.

## Sessions

Every call of `main.py` creates its own folder, named after the start time and all arguments, e.g.
`sessions/2026-11-18_13-05-49_backbone-resnet18_epochs-50_bs-32_lr-0.0001_wd-0.01_seed-42_augment-True/`.
The arguments are also saved in `args.json`, which `evaluate.py` uses to load the right backbone. Optimizer and scheduler are not arguments, they are fixed in `trainer.py`.

Only the final run is in the repository, renamed to `sessions/final_model/`, without the model weights (`*.pth`, see `.gitignore`):

| File | Content |
|---|---|
| `metrics_fold_<k>.png` | loss, balanced accuracy, accuracy and F1 per epoch (train/val), dotted line = saved epoch |
| `confusion_matrix_fold_<k>.png` | validation images of fold k |
| `confusion_matrix_all_folds.png` | validation images of all folds together (every train image once, predicted by the model that did not train on it) |
| `test_metrics.csv` | test metrics per fold, mean, std and ensemble |
| `confusion_matrix_test.png` | test set, ensemble |
| `misclassified_examples.png` | 5 random wrong test predictions |

Confusion matrices: rows = true grade, columns = predicted grade, cells = share of the true grade (count in brackets). The diagonal is the recall per class, its mean the balanced accuracy.

## Method

| | Final configuration |
|---|---|
| Model | ResNet-18, ImageNet weights, 5 outputs |
| Input | grayscale copied to 3 channels, normalized with mean/std of the training fold |
| Augmentation (train only) | horizontal flip, rotation ±10°, translation 5 %, scale 0.9-1.1, brightness/contrast ±20 % |
| Training | cross-entropy, AdamW (lr 1e-4, weight decay 1e-2), batch size 32, 50 epochs |
| Scheduler | OneCycleLR: warmup in the first 10 % of the steps, then cosine decay |
| Model selection | best epoch per fold by validation balanced accuracy |
| Test | each fold model and the ensemble (mean of the softmax probabilities) |

Main metric is **balanced accuracy** (class imbalance). The **quadratic weighted kappa (QWK)** also takes the order of the grades into account. All decisions were made on the validation results; the test set was used once, for the final model.

## Results

Validation (balanced accuracy, mean ± std over the 5 folds):

| # | Run | Val Bal Acc | Val QWK |
|---|---|---|---|
| 0 | Baseline: Adam, constant lr 1e-4, weight decay 1e-6, 10 epochs, no augmentation | 0.507 ± 0.030 | 0.668 |
| 1 | + augmentation | 0.638 ± 0.030 | 0.762 |
| 2 | + 50 epochs | 0.676 ± 0.016 | 0.772 |
| 3 | AdamW + OneCycle instead of constant lr | 0.655 ± 0.031 | 0.769 |
| 4 | + weight decay 1e-2 (**final**) | 0.654 ± 0.028 | 0.743 |

Runs 0-2 used an earlier version of the code (Adam, constant learning rate).

Test set (final model):

| | Accuracy | Bal Acc | F1 | QWK |
|---|---|---|---|---|
| Single models (mean ± std) | 0.593 ± 0.011 | 0.616 ± 0.018 | 0.609 ± 0.029 | 0.737 ± 0.023 |
| **Ensemble** | **0.641** | **0.637** | **0.641** | **0.763** |

Recall per class (ensemble): KL0 0.75, KL1 0.24, KL2 0.66, KL3 0.82, KL4 0.71.

**Findings**

- Augmentation gave the largest improvement (+13.1 pp); without it, the model learned the training images by heart within 4 epochs.
- AdamW + OneCycle was 2.1 pp below a constant learning rate, about the size of the fold-to-fold variation; weight decay made no difference. The final model uses the standard AdamW + warmup/cosine setup that the current code reproduces.
- The ensemble beats the mean of the single models on every metric (+2.2 pp balanced accuracy).
- KL1 is the weakest class: half of the KL1 knees are predicted as KL0. 70 % of all test errors are confusions with the neighboring grade, none is more than two grades off.

## Files

`create_folds.py` splits, `dataset.py` dataset and normalization, `model.py` ResNet variants, `trainer.py` training loop, metrics and plots, `main.py` training over all folds, `evaluate.py` test evaluation, `visualize_augmentation.py` augmentation examples, `utils.py` seed and run folder, `args.py` arguments, `setup_server.sh` GPU server setup.
