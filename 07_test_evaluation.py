"""Week 6: final evaluation of the selected model (small 1D CNN) on the TEST fold.

The model was chosen on the VALIDATION set (week 5: CNN 0.933 vs ResNet-1D 0.927).
The test fold (strat_fold 10) is used here ONCE, with no further tuning afterwards.

Input : data_prepared/X_test.npy, Y_test.npy
        results/1d_cnn_seed<N>_best.pt   (saved by 06_resnet_multiseed.py)
        results/week5_multiseed.csv      (validation numbers, for the comparison)
Output: results/week6_test_per_seed.csv, results/week6_test_summary.csv
        figures/semaine6_roc_test.png, figures/semaine6_matrices_confusion.png

Educational project, not for clinical use.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not (DATA_DIR / "X_test.npy").exists():
    raise SystemExit("Cannot find data_prepared/X_test.npy. Run 02_preprocessing.py first.")

fichiers = sorted(RES_DIR.glob("1d_cnn_seed*_best.pt"))
if not fichiers:
    raise SystemExit("No saved CNN weights found in results/. Run 06_resnet_multiseed.py first.")
print("Device:", device)
print("Models found:", [f.name for f in fichiers])


# --------------------------------------------------------------------------
# Same architecture as in weeks 4-5
# --------------------------------------------------------------------------
def bloc(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class PetitCNN1D(nn.Module):
    def __init__(self, n_leads=12, n_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            bloc(n_leads, 32, 7), bloc(32, 64, 7), bloc(64, 128, 5), bloc(128, 128, 5)
        )
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(256, n_classes)

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.out(self.dropout(h))


X = torch.from_numpy(np.load(DATA_DIR / "X_test.npy")).permute(0, 2, 1).contiguous().to(device)
Y = np.load(DATA_DIR / "Y_test.npy").astype(int)
print("Test set:", tuple(X.shape))


@torch.no_grad()
def predire(chemin, batch=512):
    model = PetitCNN1D().to(device)
    model.load_state_dict(torch.load(chemin, map_location=device))
    model.eval()
    logits = torch.cat([model(X[i : i + batch]) for i in range(0, len(X), batch)])
    return torch.sigmoid(logits).cpu().numpy()


def auc_par_classe(P):
    return np.array([roc_auc_score(Y[:, k], P[:, k]) for k in range(len(CLASSES))])


def f1_par_classe(P):
    return np.array([f1_score(Y[:, k], (P[:, k] >= 0.5).astype(int), zero_division=0)
                     for k in range(len(CLASSES))])


# --------------------------------------------------------------------------
# 1) One evaluation per seed
# --------------------------------------------------------------------------
lignes, toutes_P = [], []
for f in fichiers:
    seed = int(f.name.split("seed")[1].split("_")[0])
    P = predire(f)
    toutes_P.append(P)
    auc, f1 = auc_par_classe(P), f1_par_classe(P)
    print(f"  seed {seed} | test macro-AUROC {auc.mean():.4f} | macro-F1 {f1.mean():.3f}")
    for k, c in enumerate(CLASSES):
        lignes.append({"seed": seed, "class": c, "AUROC": auc[k], "F1": f1[k]})
    lignes.append({"seed": seed, "class": "MACRO", "AUROC": auc.mean(), "F1": f1.mean()})
df = pd.DataFrame(lignes)
df.to_csv(RES_DIR / "week6_test_per_seed.csv", index=False)

# --------------------------------------------------------------------------
# 2) Summary: mean +/- std over seeds, and comparison with validation
# --------------------------------------------------------------------------
n = len(fichiers)
macro = df[df["class"] == "MACRO"]
a, f = macro["AUROC"].to_numpy(), macro["F1"].to_numpy()
sd = (lambda v: v.std(ddof=1) if len(v) > 1 else float("nan"))
print(f"\n=== TEST fold, 1D CNN, mean +/- std over {n} seed(s) ===")
print(f"  macro-AUROC {a.mean():.3f} +/- {sd(a):.3f} | macro-F1 {f.mean():.3f} +/- {sd(f):.3f}")

val = None
if (RES_DIR / "week5_multiseed.csv").exists():
    v = pd.read_csv(RES_DIR / "week5_multiseed.csv")
    val = v[v["model"] == "1D CNN"]
    va = val[val["class"] == "MACRO"]["AUROC"].to_numpy()
    print(f"  (validation macro-AUROC was {va.mean():.3f} +/- {sd(va):.3f})")

print("\nPer-class (mean over seeds):")
tab = df[df["class"] != "MACRO"].groupby("class")[["AUROC", "F1"]].mean().loc[CLASSES]
tab_std = df[df["class"] != "MACRO"].groupby("class")[["AUROC", "F1"]].std().loc[CLASSES]
for c in CLASSES:
    print(f"  {c:5s} AUROC {tab.loc[c, 'AUROC']:.3f} +/- {tab_std.loc[c, 'AUROC']:.3f} "
          f"| F1 {tab.loc[c, 'F1']:.3f}")

# Bonus: average the probabilities of the seeds (ensemble). Reported separately.
P_ens = np.mean(toutes_P, axis=0)
auc_e, f1_e = auc_par_classe(P_ens), f1_par_classe(P_ens)
print(f"\nBonus - ensemble of the {n} models (probabilities averaged): "
      f"macro-AUROC {auc_e.mean():.3f} | macro-F1 {f1_e.mean():.3f}")

resume = pd.DataFrame(
    {"AUROC_mean": tab["AUROC"], "AUROC_std": tab_std["AUROC"], "F1_mean": tab["F1"]}
)
resume.loc["MACRO"] = [a.mean(), sd(a), f.mean()]
resume.to_csv(RES_DIR / "week6_test_summary.csv")

# --------------------------------------------------------------------------
# 3) Figure: ROC curves (ensemble) + validation vs test per class
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for k, c in enumerate(CLASSES):
    fpr, tpr, _ = roc_curve(Y[:, k], P_ens[:, k])
    axes[0].plot(fpr, tpr, label=f"{c} (AUC {auc_e[k]:.3f})")
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Chance")
axes[0].set_xlabel("False positive rate")
axes[0].set_ylabel("True positive rate")
axes[0].set_title(f"ROC curves, test fold (average of {n} models)")
axes[0].legend(loc="lower right")
axes[0].grid(alpha=0.3)

x = np.arange(len(CLASSES))
if val is not None:
    v_means = [val[val["class"] == c]["AUROC"].mean() for c in CLASSES]
    axes[1].bar(x - 0.2, v_means, width=0.4, label="Validation", alpha=0.8)
axes[1].bar(x + 0.2, tab["AUROC"].to_numpy(), width=0.4, label="Test", alpha=0.8)
axes[1].set_xticks(x)
axes[1].set_xticklabels(CLASSES)
axes[1].set_ylim(0.85, 1.0)
axes[1].set_ylabel("AUROC (mean over seeds)")
axes[1].set_title("AUROC per class: validation vs test")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)
fig.suptitle("PTB-XL: small 1D CNN, final evaluation")
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine6_roc_test.png", dpi=150)

# --------------------------------------------------------------------------
# 4) Figure: confusion matrix per class (ensemble, threshold 0.5)
# --------------------------------------------------------------------------
fig, axes = plt.subplots(1, 5, figsize=(16, 3.6))
for k, c in enumerate(CLASSES):
    cm = confusion_matrix(Y[:, k], (P_ens[:, k] >= 0.5).astype(int), labels=[0, 1])
    axes[k].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            axes[k].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black")
    axes[k].set_xticks([0, 1])
    axes[k].set_yticks([0, 1])
    axes[k].set_xticklabels(["pred no", "pred yes"])
    axes[k].set_yticklabels(["true no", "true yes"])
    axes[k].set_title(c)
fig.suptitle("Confusion matrices per class, test fold (threshold 0.5)")
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine6_matrices_confusion.png", dpi=150)
print("\nFigures saved in:", FIG_DIR)