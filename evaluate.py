from args import *
import os
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import cohen_kappa_score
import matplotlib.pyplot as plt
from dataset import knee_xray_dataset, compute_mean_std, read_img
from model import MyModel
from trainer import device, compute_metrics, plot_confusion_matrix, CLASS_NAMES

# usage: python evaluate.py -output_dir sessions/<run folder>
args = get_args()
run_dir = args.output_dir

# backbone of the training run, so it always matches the saved weights
with open(os.path.join(run_dir, "args.json")) as f:
    backbone = json.load(f)["backbone"]

test_set = pd.read_csv(os.path.join(args.csv_dir, "test.csv"))
print(f"Evaluating run: {run_dir}")


def compute_test_metrics(labels, preds):
    acc, bal_acc, f1 = compute_metrics(labels, preds)
    # quadratic weighted kappa: KL grades are ordered, so errors far from the true grade count more
    qwk = cohen_kappa_score(labels, preds, weights="quadratic")

    return {"acc": acc, "bal_acc": bal_acc, "f1": f1, "qwk": qwk}


def format_test_metrics(metrics):
    return f"Acc {metrics['acc']:.4f} | Bal Acc {metrics['bal_acc']:.4f} | F1 {metrics['f1']:.4f} | QWK {metrics['qwk']:.4f}"


all_fold_probs = []
fold_metrics = []

for fold in range(5):
    # same normalization as in training: mean/std of train_fold_k
    train_set = pd.read_csv(os.path.join(args.csv_dir, f"train_fold_{fold}.csv"))
    mean, std = compute_mean_std(train_set)
    test_loader = DataLoader(knee_xray_dataset(test_set, mean, std), batch_size=args.bs, shuffle=False)

    model = MyModel(backbone=backbone)
    model.load_state_dict(torch.load(os.path.join(run_dir, f"best_model_fold_{fold}.pth"), map_location=device))
    model.to(device)
    model.eval()

    # softmax probabilities of the test images
    probs = []
    labels = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(batch["xray"].to(device))
            probs.append(torch.softmax(outputs, dim=1).cpu().numpy())
            labels.append(batch["target"].numpy())

    probs = np.concatenate(probs)
    labels = np.concatenate(labels)

    metrics = compute_test_metrics(labels, probs.argmax(axis=1))
    print(f"Fold {fold}   | {format_test_metrics(metrics)}")

    all_fold_probs.append(probs)
    fold_metrics.append({"fold": fold, **metrics})

# ensemble: average the probabilities of the 5 fold models
ensemble_probs = np.mean(all_fold_probs, axis=0)   # (5, 471, 5) -> (471, 5)
ensemble_preds = ensemble_probs.argmax(axis=1)
ensemble_metrics = compute_test_metrics(labels, ensemble_preds)
print(f"Ensemble | {format_test_metrics(ensemble_metrics)}")

# save metrics (per fold, mean, std, ensemble) to the run folder
results = pd.DataFrame(fold_metrics)
metric_cols = ["acc", "bal_acc", "f1", "qwk"]
summary = pd.DataFrame([
    {"fold": "mean", **results[metric_cols].mean().to_dict()},
    {"fold": "std", **results[metric_cols].std().to_dict()},
    {"fold": "ensemble", **ensemble_metrics},
])
results = pd.concat([results, summary], ignore_index=True)
results.to_csv(os.path.join(run_dir, "test_metrics.csv"), index=False)

# confusion matrix of the ensemble
plot_confusion_matrix(labels, ensemble_preds, "Test set - ensemble of the 5 fold models",
                      os.path.join(run_dir, "confusion_matrix_test.png"))

# 5 random misclassified test images
wrong_idx = np.where(ensemble_preds != labels)[0]
print(f"Misclassified: {len(wrong_idx)} of {len(labels)}")

rng = np.random.default_rng(42)
chosen = rng.choice(wrong_idx, size=min(5, len(wrong_idx)), replace=False)

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
for ax in axes.flat:
    ax.axis("off")

for ax, idx in zip(axes.flat, chosen):
    pred = ensemble_preds[idx]
    ax.imshow(read_img(test_set["image_path"].iloc[idx]), cmap="gray")
    ax.set_title(f"true: {CLASS_NAMES[labels[idx]]}\n"
                 f"pred: {CLASS_NAMES[pred]} ({ensemble_probs[idx, pred]:.2f})", fontsize=9)

fig.tight_layout()
fig.savefig(os.path.join(run_dir, "misclassified_examples.png"), dpi=150)
plt.close(fig)
