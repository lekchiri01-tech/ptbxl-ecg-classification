"""Week 5 (part 2): ResNet-1D vs small 1D CNN, 5 seeds each, mean +/- std.

Fair comparison: the training recipe is the same for both models
(AdamW lr 1e-3, weight decay 1e-4, cosine schedule, batch 128, max 30 epochs,
early stopping with patience 10, NO augmentation). Only the architecture changes.

Usage:
    python 06_resnet_multiseed.py          -> full run (2 models x 5 seeds)
    python 06_resnet_multiseed.py test     -> quick check (1 seed, 2 epochs)

Input : data_prepared/X_train.npy, Y_train.npy, X_val.npy, Y_val.npy
Output: results/week5_multiseed.csv           (one row per model/seed/class)
        results/week5_summary.csv             (mean +/- std per model)
        results/<model>_seed<N>_best.pt       (best weights of each run)
        figures/semaine5_comparaison_modeles.png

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
TEST_MODE = len(sys.argv) > 1 and sys.argv[1] == "test"
SEEDS = [0] if TEST_MODE else [0, 1, 2, 3, 4]
EPOCHS = 2 if TEST_MODE else 30
BATCH = 128
LR = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 10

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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU only (training will be slow)")
if TEST_MODE:
    print(">>> TEST MODE: 1 seed, 2 epochs (just to check that everything runs)")


# --------------------------------------------------------------------------
# 1) Data -> (batch, 12 leads, 1000 time steps)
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
# 2) The two models
# --------------------------------------------------------------------------
def bloc(c_in, c_out, k):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
        nn.BatchNorm1d(c_out),
        nn.ReLU(),
        nn.MaxPool1d(2),
    )


class PetitCNN1D(nn.Module):
    """Week 4 model: 4 conv blocks + avg/max pooling + 1 output layer."""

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


class BlocResiduel(nn.Module):
    """Residual block: output = ReLU( F(x) + shortcut(x) ).
    F(x) = conv-BN-ReLU-conv-BN. The shortcut lets the signal (and the gradient)
    skip the two convolutions, which makes deeper networks easier to train."""

    def __init__(self, c_in, c_out, k=7, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.relu = nn.ReLU()
        if stride != 1 or c_in != c_out:   # adapt the shortcut when the shape changes
            self.shortcut = nn.Sequential(
                nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out)
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.relu(h + self.shortcut(x))


class ResNet1D(nn.Module):
    """Stem + 4 residual blocks + avg/max pooling + 1 output layer."""

    def __init__(self, n_leads=12, n_classes=5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(n_leads, 32, 7, stride=2, padding=3, bias=False),  # 1000 -> 500
            nn.BatchNorm1d(32),
            nn.ReLU(),
        )
        self.blocs = nn.Sequential(
            BlocResiduel(32, 32, 7, 1),     # 500
            BlocResiduel(32, 64, 7, 2),     # 250
            BlocResiduel(64, 128, 7, 2),    # 125
            BlocResiduel(128, 128, 7, 2),   # 63
        )
        self.dropout = nn.Dropout(0.3)
        self.out = nn.Linear(256, n_classes)

    def forward(self, x):
        h = self.blocs(self.stem(x))
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.out(self.dropout(h))


MODELES = {"1D CNN": PetitCNN1D, "ResNet-1D": ResNet1D}
criterion = nn.BCEWithLogitsLoss()


@torch.no_grad()
def evaluer(model, X, Y, batch=512):
    model.eval()
    logits = torch.cat([model(X[i : i + batch]) for i in range(0, len(X), batch)])
    return criterion(logits, Y).item(), torch.sigmoid(logits).cpu().numpy()


def aurocs(P):
    return np.array([roc_auc_score(Y_val_np[:, k], P[:, k]) for k in range(len(CLASSES))])


# --------------------------------------------------------------------------
# 3) Train one model with one seed
# --------------------------------------------------------------------------
def entrainer(nom, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MODELES[nom]().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    chemin = RES_DIR / f"{nom.replace(' ', '_').replace('-', '').lower()}_seed{seed}_best.pt"

    meilleur, meilleure_ep, attente = 0.0, 0, 0
    t0 = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        ordre = torch.randperm(len(X_train), device=device)
        for i in range(0, len(ordre), BATCH):
            idx = ordre[i : i + BATCH]
            optimizer.zero_grad(set_to_none=True)
            criterion(model(X_train[idx]), Y_train[idx]).backward()
            optimizer.step()
        scheduler.step()

        _, P = evaluer(model, X_val, Y_val)
        a = float(aurocs(P).mean())
        if a > meilleur:
            meilleur, meilleure_ep, attente = a, ep, 0
            torch.save(model.state_dict(), chemin)
        else:
            attente += 1
        if attente >= PATIENCE:
            break

    # reload the best epoch and compute the final numbers
    model.load_state_dict(torch.load(chemin, map_location=device))
    _, P = evaluer(model, X_val, Y_val)
    auc = aurocs(P)
    f1 = np.array(
        [f1_score(Y_val_np[:, k], (P[:, k] >= 0.5).astype(int), zero_division=0)
         for k in range(len(CLASSES))]
    )
    print(
        f"  {nom:10s} seed {seed} | params {n_params:,} | best epoch {meilleure_ep:2d} "
        f"| macro-AUROC {auc.mean():.4f} | macro-F1 {f1.mean():.3f} | {time.time() - t0:.0f} s"
    )
    return n_params, auc, f1


# --------------------------------------------------------------------------
# 4) Run everything
# --------------------------------------------------------------------------
lignes, params = [], {}
t_total = time.time()
for seed in SEEDS:
    print(f"\n--- Seed {seed} ---")
    for nom in MODELES:
        n_params, auc, f1 = entrainer(nom, seed)
        params[nom] = n_params
        for k, c in enumerate(CLASSES):
            lignes.append({"model": nom, "seed": seed, "class": c, "AUROC": auc[k], "F1": f1[k]})
        lignes.append({"model": nom, "seed": seed, "class": "MACRO", "AUROC": auc.mean(), "F1": f1.mean()})

df = pd.DataFrame(lignes)
df.to_csv(RES_DIR / "week5_multiseed.csv", index=False)
print(f"\nTotal time: {time.time() - t_total:.0f} s")

# --------------------------------------------------------------------------
# 5) Summary: mean +/- std over seeds
# --------------------------------------------------------------------------
print(f"\n=== Validation results, mean +/- std over {len(SEEDS)} seed(s) ===")
resume = []
for nom in MODELES:
    macro = df[(df["model"] == nom) & (df["class"] == "MACRO")]
    a, f = macro["AUROC"].to_numpy(), macro["F1"].to_numpy()
    sd_a = a.std(ddof=1) if len(a) > 1 else float("nan")
    sd_f = f.std(ddof=1) if len(f) > 1 else float("nan")
    print(f"  {nom:10s} ({params[nom]:>7,} params) | macro-AUROC {a.mean():.3f} +/- {sd_a:.3f} "
          f"| macro-F1 {f.mean():.3f} +/- {sd_f:.3f}")
    resume.append({"model": nom, "params": params[nom], "AUROC_mean": a.mean(), "AUROC_std": sd_a,
                   "F1_mean": f.mean(), "F1_std": sd_f})
pd.DataFrame(resume).to_csv(RES_DIR / "week5_summary.csv", index=False)

print("\nPer-class AUROC (mean over seeds):")
tab = (df[df["class"] != "MACRO"].groupby(["model", "class"])["AUROC"].mean().unstack("class")[CLASSES])
print(tab.round(3).to_string())

# --------------------------------------------------------------------------
# 6) Figure: macro-AUROC per model (each dot = one seed, bar = mean)
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.5, 4.5))
noms = list(MODELES)
for i, nom in enumerate(noms):
    v = df[(df["model"] == nom) & (df["class"] == "MACRO")]["AUROC"].to_numpy()
    ax.bar(i, v.mean(), width=0.5, alpha=0.6, color=["tab:blue", "tab:orange"][i])
    ax.scatter(np.full(len(v), i) + np.linspace(-0.1, 0.1, len(v)), v, color="black", s=18, zorder=3)
    ax.text(i, v.max() + 0.002, f"{v.mean():.3f}", ha="center", fontsize=10)
ax.set_xticks(range(len(noms)))
ax.set_xticklabels(noms)
ax.set_ylabel("Macro-AUROC (validation)")
lo = df[df["class"] == "MACRO"]["AUROC"].min()
ax.set_ylim(max(0.9, lo - 0.01), min(1.0, df[df["class"] == "MACRO"]["AUROC"].max() + 0.01))
ax.set_title(f"PTB-XL: 1D CNN vs ResNet-1D ({len(SEEDS)} seeds, dots = individual runs)")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine5_comparaison_modeles.png", dpi=150)
print("\nFigure saved:", FIG_DIR / "semaine5_comparaison_modeles.png")