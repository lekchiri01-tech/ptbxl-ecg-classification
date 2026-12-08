"""Week 7: what does the CNN look at? (Grad-CAM for 1D signals) + demo samples.

Grad-CAM asks: "which moments of the ECG pushed the score of class C up?"
We take the last convolution block (128 channels x 62 time steps), weight each channel by
how much it influences the score of class C (average gradient), sum, keep the positive part,
and stretch the result back to the 1000 time steps of the ECG.

Important: this map is over TIME (all 12 leads are mixed by the first convolution), it is
drawn here on lead II only for readability. It shows where the model looks, not why it is right.

Input : data_prepared/X_test.npy, Y_test.npy, results/1d_cnn_seed0_best.pt
Output: figures/semaine7_explicabilite.png, demo_samples.npz (12 random test ECGs for the demo)

Educational project, not for clinical use.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
FS = 100
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

poids = RES_DIR / "1d_cnn_seed0_best.pt"
if not (DATA_DIR / "X_test.npy").exists() or not poids.exists():
    raise SystemExit("Missing data_prepared/X_test.npy or results/1d_cnn_seed0_best.pt "
                     "(run 02_preprocessing.py and 06_resnet_multiseed.py first).")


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


model = PetitCNN1D().to(device)
model.load_state_dict(torch.load(poids, map_location=device))
model.eval()

X_np = np.load(DATA_DIR / "X_test.npy")             # (n, 1000, 12)
Y = np.load(DATA_DIR / "Y_test.npy").astype(int)
X = torch.from_numpy(X_np).permute(0, 2, 1).contiguous().to(device)

with torch.no_grad():
    P = torch.sigmoid(torch.cat([model(X[i : i + 512]) for i in range(0, len(X), 512)])).cpu().numpy()


def gradcam(x, classe):
    """x: (1, 12, 1000). Returns a (1000,) array between 0 and 1."""
    A = model.features(x)              # (1, 128, 62)
    A.retain_grad()
    h = torch.cat([A.mean(dim=2), A.amax(dim=2)], dim=1)
    score = model.out(h)[0, classe]
    model.zero_grad()
    score.backward()
    w = A.grad.mean(dim=2, keepdim=True)                  # importance of each channel
    cam = torch.relu((w * A).sum(dim=1, keepdim=True))    # (1, 1, 62)
    cam = F.interpolate(cam, size=x.shape[2], mode="linear", align_corners=False)[0, 0]
    cam = cam.detach()
    return (cam / (cam.max() + 1e-8)).cpu().numpy()


# --------------------------------------------------------------------------
# 1) For each class: the most confident correct example among ECGs with that single label
# --------------------------------------------------------------------------
fig, axes = plt.subplots(len(CLASSES), 1, figsize=(12, 2.6 * len(CLASSES)), sharex=True)
t = np.arange(X_np.shape[1]) / FS
for k, c in enumerate(CLASSES):
    candidats = np.where((Y[:, k] == 1) & (Y.sum(axis=1) == 1))[0]
    if len(candidats) == 0:
        axes[k].set_title(f"{c}: no single-label example found")
        continue
    i = candidats[np.argmax(P[candidats, k])]
    cam = gradcam(X[i : i + 1], k)
    sig = X_np[i, :, 1]  # lead II
    ax = axes[k]
    ax.imshow(cam[None, :], aspect="auto", cmap="Reds", alpha=0.55, vmin=0, vmax=1,
              extent=[t[0], t[-1], sig.min() - 0.3, sig.max() + 0.3])
    ax.plot(t, sig, color="black", linewidth=0.9)
    ax.set_ylabel("lead II (z-score)")
    ax.set_title(f"{c} - model score {P[i, k]:.2f} (test ECG #{i}, true label: {c})", fontsize=10)
    ax.set_xlim(t[0], t[-1])
axes[-1].set_xlabel("Time (s)")
fig.suptitle("Where does the CNN look? Grad-CAM (red = more influence on the score)", y=0.995)
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine7_explicabilite.png", dpi=150)
print("Figure saved:", FIG_DIR / "semaine7_explicabilite.png")

# --------------------------------------------------------------------------
# 2) Demo samples: 12 RANDOM test ECGs (not hand-picked, so errors are included)
# --------------------------------------------------------------------------
rng = np.random.default_rng(42)
choix = np.sort(rng.choice(len(X_np), size=12, replace=False))
np.savez_compressed(HERE / "demo_samples.npz", X=X_np[choix], Y=Y[choix], idx=choix)
print("Demo samples saved:", HERE / "demo_samples.npz", "| test indices:", choix.tolist())