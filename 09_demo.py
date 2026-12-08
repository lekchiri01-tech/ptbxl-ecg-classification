"""Week 7: small demo. Pick an ECG from the demo samples, get the model's 5 probabilities.

Usage:
    python 09_demo.py          -> ECG number 0
    python 09_demo.py 5        -> ECG number 5 (0 to 11)
    python 09_demo.py 5 show   -> also opens the figure window

Needs only: demo_samples.npz, results/1d_cnn_seed0_best.pt (no dataset download).
The 12 ECGs are random test-fold recordings, already filtered and normalized (see 02_preprocessing.py),
so errors are included on purpose.

Educational project. NOT a medical device, NOT for clinical use.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
FS = 100

echantillons = HERE / "demo_samples.npz"
poids = HERE / "results" / "1d_cnn_seed0_best.pt"
if not echantillons.exists() or not poids.exists():
    raise SystemExit("Missing demo_samples.npz or results/1d_cnn_seed0_best.pt.")

d = np.load(echantillons)
X_all, Y_all, idx_all = d["X"], d["Y"], d["idx"]
numero = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 0
if not 0 <= numero < len(X_all):
    raise SystemExit(f"Choose a number between 0 and {len(X_all) - 1}.")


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


model = PetitCNN1D()
model.load_state_dict(torch.load(poids, map_location="cpu"))
model.eval()

x = X_all[numero]                      # (1000, 12)
vrai = Y_all[numero]
with torch.no_grad():
    proba = torch.sigmoid(model(torch.from_numpy(x).T[None].float()))[0].numpy()

print(f"\nECG #{numero} (test fold index {idx_all[numero]})")
print(f"{'Class':6s} {'Model probability':>18s}   {'True label':>10s}")
for k, c in enumerate(CLASSES):
    print(f"{c:6s} {proba[k]:18.2f}   {'YES' if vrai[k] else 'no':>10s}")
print("\nNot a medical device. Educational use only.")

# Figure: 12 leads on the left, probabilities on the right
fig = plt.figure(figsize=(13, 6.5))
gs = fig.add_gridspec(12, 2, width_ratios=[2.3, 1])
t = np.arange(x.shape[0]) / FS
for j in range(12):
    ax = fig.add_subplot(gs[j, 0])
    ax.plot(t, x[:, j], color="black", linewidth=0.7)
    ax.set_ylabel(LEADS[j], rotation=0, labelpad=14, fontsize=8, va="center")
    ax.set_yticks([])
    ax.set_xlim(0, t[-1])
    if j < 11:
        ax.set_xticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
ax.set_xlabel("Time (s)")

axb = fig.add_subplot(gs[:, 1])
couleurs = ["tab:green" if v else "lightgray" for v in vrai]
axb.barh(CLASSES[::-1], proba[::-1], color=couleurs[::-1], edgecolor="black", linewidth=0.5)
axb.axvline(0.5, color="gray", linestyle="--", linewidth=0.8)
axb.set_xlim(0, 1)
axb.set_xlabel("Model probability")
axb.set_title("Green = true label")
fig.suptitle(f"ECG #{numero}: educational demo, not for clinical use", fontsize=11)
plt.tight_layout()
sortie = FIG_DIR / f"demo_ecg_{numero}.png"
plt.savefig(sortie, dpi=140)
print("Figure saved:", sortie)
if len(sys.argv) > 2 and sys.argv[2] == "show":
    plt.show()