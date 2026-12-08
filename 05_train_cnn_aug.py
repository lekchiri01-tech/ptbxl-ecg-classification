"""Week 5 (part 1): same small 1D CNN, with data augmentation + stronger regularization.

Changes compared with 04_train_cnn.py (everything else is identical):
  1. Data augmentation, applied on the TRAIN batches only:
       - random amplitude scaling (x0.9 to x1.1)
       - small Gaussian noise
       - random time shift (up to +/- 0.5 s)
  2. Dropout 0.3 -> 0.5
  3. Weight decay 1e-4 -> 1e-2
  4. Up to 40 epochs

Usage (optional seed, used later for multi-seed runs):
    python 05_train_cnn_aug.py        -> seed 0
    python 05_train_cnn_aug.py 1      -> seed 1

Input : data_prepared/X_train.npy, Y_train.npy, X_val.npy, Y_val.npy
Output: results/cnn1d_aug_seed<N>_best.pt, results/cnn1d_aug_seed<N>_val.csv,
        figures/semaine5_courbes_cnn_aug.png (seed 0 only)

The TEST set is NOT used here (kept for the final evaluation in week 6).
Educational project, not for clinical use.
"""

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score, roc_auc_score

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
EPOCHS = 40
BATCH = 128
LR = 1e-3
PATIENCE = 10
WEIGHT_DECAY = 1e-2
DROPOUT = 0.5

# Augmentation strengths
AMP_RANGE = 0.10     # amplitude multiplied by a factor in [0.9, 1.1]
NOISE_STD = 0.03     # in z-score units (the signals are normalized)
MAX_SHIFT = 50       # samples at 100 Hz = 0.5 s

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
TAG = f"cnn1d_aug_seed{SEED}"

if not (DATA_DIR / "X_train.npy").exists():
    raise SystemExit(
        "Cannot find data_prepared/X_train.npy. Run 02_preprocessing.py first "
        "and keep 'data_prepared' next to this script."
    )

torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU only (training will be slow)")
print("Seed:", SEED)


# --------------------------------------------------------------------------
# 1) Load data -> (batch, 12 leads, 1000 time steps)
# --------------------------------------------------------------------------
def charger(nom):
    X = np.load(DATA_DIR / f"X_{nom}.npy")
    Y = np.load(DATA_DIR / f"Y_{nom}.npy")
    X = torch.from_numpy(X).permute(0, 2, 1).contiguous().to(device)
    Y = torch.from_numpy(Y).float().to(device)
    return X, Y


X_train, Y_train = charger("train")
X_val, Y_val = charger("val")
Y_val_np = Y_val.cpu().numpy().astype(int)
print("Train:", tuple(X_train.shape), "| Val:", tuple(X_val.shape))


# --------------------------------------------------------------------------
# 2) Data augmentation (on GPU, per batch, train only)
# --------------------------------------------------------------------------
def augmenter(x):
    n, c, t = x.shape
    # a) amplitude: each ECG multiplied by a random factor close to 1
    facteur = 1 + (torch.rand(n, 1, 1, device=x.device) * 2 - 1) * AMP_RANGE
    x = x * facteur
    # b) noise: small random value added to every sample
    x = x + NOISE_STD * torch.randn_like(x)
    # c) time shift: each ECG slid left/right by a random number of samples
    decal = torch.randint(-MAX_SHIFT, MAX_SHIFT + 1, (n,), device=x.device)
    pos = (torch.arange(t, device=x.device)[None, :] - decal[:, None]) % t   # (n, t)
    return torch.gather(x, 2, pos[:, None, :].expand(-1, c, -1))


# --------------------------------------------------------------------------
# 3) Model (same architecture as week 4, only the dropout rate changes)
# --------------------------------------------------------------------------
def bloc(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class PetitCNN1D(nn.Module):
    def __init__(self, n_leads=12, n_classes=5, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            bloc(n_leads, 32, 7),
            bloc(32, 64, 7),
            bloc(64, 128, 5),
            bloc(128, 128, 5),
        )
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(256, n_classes)

    def forward(self, x):
        h = self.features(x)
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.out(self.dropout(h))


model = PetitCNN1D(dropout=DROPOUT).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


@torch.no_grad()
def evaluer(X, Y, batch=512):
    model.eval()
    logits = torch.cat([model(X[i : i + batch]) for i in range(0, len(X), batch)])
    return criterion(logits, Y).item(), torch.sigmoid(logits).cpu().numpy()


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
    ordre = torch.randperm(len(X_train), device=device)
    total = 0.0
    for i in range(0, len(ordre), BATCH):
        idx = ordre[i : i + BATCH]
        xb = augmenter(X_train[idx])          # <- the only change in the loop
        optimizer.zero_grad(set_to_none=True)
        perte = criterion(model(xb), Y_train[idx])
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
        torch.save(model.state_dict(), RES_DIR / f"{TAG}_best.pt")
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
# 5) Final evaluation of the best model (validation set)
# --------------------------------------------------------------------------
model.load_state_dict(torch.load(RES_DIR / f"{TAG}_best.pt", map_location=device))
_, P_val = evaluer(X_val, Y_val)
auc = np.array([roc_auc_score(Y_val_np[:, k], P_val[:, k]) for k in range(len(CLASSES))])
f1 = np.array(
    [f1_score(Y_val_np[:, k], (P_val[:, k] >= 0.5).astype(int), zero_division=0)
     for k in range(len(CLASSES))]
)

nom_modele = "1D CNN + augmentation"
print(f"\n=== {nom_modele} (best epoch, validation set, seed {SEED}) ===")
lignes = []
for k, c in enumerate(CLASSES):
    print(f"  {c:5s} AUROC = {auc[k]:.3f} | F1 = {f1[k]:.3f}")
    lignes.append({"model": nom_modele, "seed": SEED, "class": c, "AUROC": auc[k], "F1": f1[k]})
print(f"  MACRO AUROC = {auc.mean():.3f} | MACRO F1 = {f1.mean():.3f}")
lignes.append({"model": nom_modele, "seed": SEED, "class": "MACRO", "AUROC": auc.mean(), "F1": f1.mean()})
pd.DataFrame(lignes).to_csv(RES_DIR / f"{TAG}_val.csv", index=False)

# Compare with the week 4 CNN (no augmentation), if available
cnn4_auroc = None
fichier_cnn4 = RES_DIR / "cnn1d_val.csv"
if fichier_cnn4.exists():
    c4 = pd.read_csv(fichier_cnn4)
    ligne = c4[c4["class"] == "MACRO"]
    if len(ligne):
        cnn4_auroc = float(ligne["AUROC"].iloc[0])
        print(f"\nWeek 4 CNN (no augmentation) macro-AUROC: {cnn4_auroc:.3f}")
        print(f"With augmentation:                         {auc.mean():.3f}")
        print(f"Difference:                                {auc.mean() - cnn4_auroc:+.3f}")
        print("(one seed only: a small difference can be just luck)")

# --------------------------------------------------------------------------
# 6) Learning curves figure (seed 0 only, to avoid overwriting)
# --------------------------------------------------------------------------
if SEED == 0:
    epoques = np.arange(1, len(historique["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(epoques, historique["train_loss"], label="Train loss (augmented)")
    axes[0].plot(epoques, historique["val_loss"], label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss (BCE)")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epoques, historique["val_auroc"], color="tab:green", label="1D CNN + augmentation")
    if cnn4_auroc is not None:
        axes[1].axhline(cnn4_auroc, color="gray", linestyle="--", label="1D CNN without augmentation")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro-AUROC (validation)")
    axes[1].set_title("Validation macro-AUROC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("PTB-XL: 1D CNN with data augmentation, learning curves")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "semaine5_courbes_cnn_aug.png", dpi=150)
    print("\nFigure saved:", FIG_DIR / "semaine5_courbes_cnn_aug.png")