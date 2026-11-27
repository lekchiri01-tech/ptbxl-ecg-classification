"""Week 4: first small 1D CNN (PyTorch) for multi-label ECG classification.

Input : data_prepared/X_train.npy, Y_train.npy, X_val.npy, Y_val.npy (from 02_preprocessing.py)
Output: results/cnn1d_best.pt, results/cnn1d_val.csv, figures/semaine4_courbes_cnn.png

Loss: BCEWithLogitsLoss (multi-label). Metric to follow: macro-AUROC on validation.
The TEST set is NOT used here (kept for the final evaluation in week 6).

Educational project, not for clinical use.
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

# --------------------------------------------------------------------------
# Settings (you can change these and re-run)
# --------------------------------------------------------------------------
SEED = 0
EPOCHS = 30       # max number of passes over the training set
BATCH = 128       # ECGs per update step
LR = 1e-3         # learning rate
PATIENCE = 10     # stop if val AUROC does not improve for this many epochs

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

if not (DATA_DIR / "X_train.npy").exists():
    raise SystemExit(
        "Cannot find data_prepared/X_train.npy. Run 02_preprocessing.py first "
        "and keep 'data_prepared' next to this script."
    )

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU only (training will be slow)")


# --------------------------------------------------------------------------
# 1) Load data. PyTorch wants (batch, channels=12 leads, time=1000)
# --------------------------------------------------------------------------
def charger(nom):
    X = np.load(DATA_DIR / f"X_{nom}.npy")   # (n, 1000, 12)
    Y = np.load(DATA_DIR / f"Y_{nom}.npy")   # (n, 5)
    X = torch.from_numpy(X).permute(0, 2, 1).contiguous().to(device)  # (n, 12, 1000)
    Y = torch.from_numpy(Y).float().to(device)
    return X, Y


X_train, Y_train = charger("train")
X_val, Y_val = charger("val")
Y_val_np = Y_val.cpu().numpy().astype(int)
print("Train:", tuple(X_train.shape), "| Val:", tuple(X_val.shape))


# --------------------------------------------------------------------------
# 2) The model: 4 convolution blocks + global pooling + 1 output layer
# --------------------------------------------------------------------------
def bloc(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),  # slides filters along time
        nn.BatchNorm1d(c_out),                                  # stabilizes training
        nn.ReLU(),
        nn.MaxPool1d(2),                                        # halves the time length
    )


class PetitCNN1D(nn.Module):
    def __init__(self, n_leads=12, n_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            bloc(n_leads, 32, 7),   # 1000 -> 500
            bloc(32, 64, 7),        # 500 -> 250
            bloc(64, 128, 5),       # 250 -> 125
            bloc(128, 128, 5),      # 125 -> 62
        )
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(256, n_classes)  # 128 (avg) + 128 (max)

    def forward(self, x):
        h = self.features(x)                                   # (batch, 128, 62)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)   # (batch, 256)
        return self.out(self.dropout(h))                       # raw scores (logits)


model = PetitCNN1D().to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {n_params:,}")

criterion = nn.BCEWithLogitsLoss()  # multi-label: one yes/no per class
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


# --------------------------------------------------------------------------
# 3) Evaluation helper (validation set)
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluer(X, Y, batch=512):
    model.eval()
    logits = torch.cat([model(X[i : i + batch]) for i in range(0, len(X), batch)])
    loss = criterion(logits, Y).item()
    probas = torch.sigmoid(logits).cpu().numpy()
    return loss, probas


def macro_auroc(Y_np, P):
    return float(np.mean([roc_auc_score(Y_np[:, k], P[:, k]) for k in range(len(CLASSES))]))


# --------------------------------------------------------------------------
# 4) Training loop
# --------------------------------------------------------------------------
historique = {"train_loss": [], "val_loss": [], "val_auroc": []}
meilleur_auroc, meilleure_epoque, attente = 0.0, 0, 0
t_debut = time.time()

for epoque in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train()
    ordre = torch.randperm(len(X_train), device=device)  # shuffle every epoch
    total = 0.0
    for i in range(0, len(ordre), BATCH):
        idx = ordre[i : i + BATCH]
        optimizer.zero_grad(set_to_none=True)
        perte = criterion(model(X_train[idx]), Y_train[idx])
        perte.backward()
        optimizer.step()
        total += perte.item() * len(idx)
    scheduler.step()

    train_loss = total / len(ordre)
    val_loss, P_val = evaluer(X_val, Y_val)
    auroc = macro_auroc(Y_val_np, P_val)
    historique["train_loss"].append(train_loss)
    historique["val_loss"].append(val_loss)
    historique["val_auroc"].append(auroc)

    marque = ""
    if auroc > meilleur_auroc:
        meilleur_auroc, meilleure_epoque, attente = auroc, epoque, 0
        torch.save(model.state_dict(), RES_DIR / "cnn1d_best.pt")
        marque = "  <- best so far (saved)"
    else:
        attente += 1

    print(
        f"Epoch {epoque:2d}/{EPOCHS} | train loss {train_loss:.4f} | val loss {val_loss:.4f} "
        f"| val macro-AUROC {auroc:.4f} | {time.time() - t0:.1f} s{marque}"
    )
    if attente >= PATIENCE:
        print(f"No improvement for {PATIENCE} epochs: stopping early.")
        break

print(f"\nTraining time: {time.time() - t_debut:.0f} s")
print(f"Best val macro-AUROC: {meilleur_auroc:.4f} (epoch {meilleure_epoque})")

# --------------------------------------------------------------------------
# 5) Final evaluation of the best model on the validation set
# --------------------------------------------------------------------------
model.load_state_dict(torch.load(RES_DIR / "cnn1d_best.pt", map_location=device))
_, P_val = evaluer(X_val, Y_val)
auc = np.array([roc_auc_score(Y_val_np[:, k], P_val[:, k]) for k in range(len(CLASSES))])
f1 = np.array(
    [f1_score(Y_val_np[:, k], (P_val[:, k] >= 0.5).astype(int), zero_division=0)
     for k in range(len(CLASSES))]
)

print("\n=== 1D CNN (best epoch, validation set) ===")
lignes = []
for k, c in enumerate(CLASSES):
    print(f"  {c:5s} AUROC = {auc[k]:.3f} | F1 = {f1[k]:.3f}")
    lignes.append({"model": "1D CNN", "class": c, "AUROC": auc[k], "F1": f1[k]})
print(f"  MACRO AUROC = {auc.mean():.3f} | MACRO F1 = {f1.mean():.3f}")
lignes.append({"model": "1D CNN", "class": "MACRO", "AUROC": auc.mean(), "F1": f1.mean()})
pd.DataFrame(lignes).to_csv(RES_DIR / "cnn1d_val.csv", index=False)

# Compare with the week 3 baseline, if its results file exists
baseline_auroc = None
fichier_base = RES_DIR / "baseline_val.csv"
if fichier_base.exists():
    base = pd.read_csv(fichier_base)
    ligne = base[(base["model"] == "Logistic regression") & (base["class"] == "MACRO")]
    if len(ligne):
        baseline_auroc = float(ligne["AUROC"].iloc[0])
        print(f"\nBaseline (logistic regression) macro-AUROC: {baseline_auroc:.3f}")
        print(f"1D CNN macro-AUROC:                         {auc.mean():.3f}")
        print(f"Difference:                                 {auc.mean() - baseline_auroc:+.3f}")

# --------------------------------------------------------------------------
# 6) Learning curves figure
# --------------------------------------------------------------------------
epoques = np.arange(1, len(historique["train_loss"]) + 1)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(epoques, historique["train_loss"], label="Train loss")
axes[0].plot(epoques, historique["val_loss"], label="Validation loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss (BCE)")
axes[0].set_title("Loss")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epoques, historique["val_auroc"], color="tab:green", label="1D CNN")
if baseline_auroc is not None:
    axes[1].axhline(baseline_auroc, color="gray", linestyle="--", label="Baseline (week 3)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Macro-AUROC (validation)")
axes[1].set_title("Validation macro-AUROC")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.suptitle("PTB-XL: small 1D CNN, learning curves")
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine4_courbes_cnn.png", dpi=150)
print("\nFigure saved:", FIG_DIR / "semaine4_courbes_cnn.png")
plt.show()
