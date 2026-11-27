"""Week 2, tasks 2-4: split by folds, band-pass filter, normalize (train stats only).

Input : data_prepared/X.npy, Y.npy, folds.npy (made by prepare_data.py)
Output: data_prepared/X_train.npy ... Y_test.npy, norm_stats.npz
        figures/semaine2_avant_apres_filtrage.png

Educational project, not for clinical use.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

# --- Paths: everything is relative to this file, so it works from any terminal ---
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
FS = 100  # sampling rate (Hz)

if not (DATA_DIR / "X.npy").exists():
    raise SystemExit(
        f"Cannot find {DATA_DIR / 'X.npy'}.\n"
        "Move the 'data_prepared' folder (created by prepare_data.py) "
        "next to this script, then run again."
    )

# --------------------------------------------------------------------------
# 1) Load the arrays made by prepare_data.py
# --------------------------------------------------------------------------
X = np.load(DATA_DIR / "X.npy")          # (n_ecg, 1000, 12)
Y = np.load(DATA_DIR / "Y.npy")          # (n_ecg, 5)
folds = np.load(DATA_DIR / "folds.npy")  # (n_ecg,)  values 1..10
print("Loaded X:", X.shape, "| Y:", Y.shape, "| folds:", folds.shape)

# --------------------------------------------------------------------------
# 2) Split with the official folds (already split by patient)
#    folds 1-8 = train, 9 = validation, 10 = test
# --------------------------------------------------------------------------
train = folds <= 8
val = folds == 9
test = folds == 10
print(f"\nSplit sizes -> train: {train.sum()} | val: {val.sum()} | test: {test.sum()}")

# --------------------------------------------------------------------------
# 3) Band-pass filter 0.5-40 Hz (removes baseline drift and high-freq noise)
#    sosfiltfilt = zero-phase filtering (does not shift the peaks in time)
# --------------------------------------------------------------------------
sos = butter(3, [0.5, 40], btype="bandpass", fs=FS, output="sos")


def filtrer(signaux, batch=2000):
    """Filter along the time axis (axis=1), in batches to save memory."""
    sortie = np.empty_like(signaux)
    for i in range(0, len(signaux), batch):
        bloc = signaux[i : i + batch].astype(np.float64)
        sortie[i : i + batch] = sosfiltfilt(sos, bloc, axis=1).astype(np.float32)
    return sortie


print("\nFiltering all ECGs (0.5-40 Hz)...")
X_filt = filtrer(X)

# --------------------------------------------------------------------------
# 4) Before/after figure (for the LinkedIn post)
#    We pick the ECG whose lead II changed the most, to make the effect visible.
# --------------------------------------------------------------------------
lead_II = 1
changement = np.abs(X[:, :, lead_II] - X_filt[:, :, lead_II]).mean(axis=1)
idx = int(np.argmax(changement))
temps = np.arange(X.shape[1]) / FS

fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
axes[0].plot(temps, X[idx, :, lead_II], linewidth=0.9)
axes[0].set_title("Before: raw signal (lead II)")
axes[0].set_ylabel("Amplitude (mV)")
axes[0].grid(alpha=0.3)
axes[1].plot(temps, X_filt[idx, :, lead_II], linewidth=0.9, color="tab:green")
axes[1].set_title("After: band-pass filter 0.5-40 Hz")
axes[1].set_ylabel("Amplitude (mV)")
axes[1].set_xlabel("Time (s)")
axes[1].grid(alpha=0.3)
fig.suptitle("PTB-XL: effect of filtering (ECG chosen for its strong baseline drift)")
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine2_avant_apres_filtrage.png", dpi=150)
print("Figure saved:", FIG_DIR / "semaine2_avant_apres_filtrage.png")

del X  # free memory (about 1 GB)

# --------------------------------------------------------------------------
# 5) Normalization: mean/std per lead, computed on the TRAIN set only.
#    Computing them on all data would leak information from val/test.
# --------------------------------------------------------------------------
X_train_f = X_filt[train]
mean = X_train_f.mean(axis=(0, 1), keepdims=True, dtype=np.float64)  # (1,1,12)
std = X_train_f.std(axis=(0, 1), keepdims=True, dtype=np.float64) + 1e-8
mean = mean.astype(np.float32)
std = std.astype(np.float32)
del X_train_f

X_norm = (X_filt - mean) / std

# --------------------------------------------------------------------------
# 6) Sanity checks
# --------------------------------------------------------------------------
print("\nMissing values after processing:", int(np.isnan(X_norm).sum()))
print("Train mean per lead (should be ~0):", np.round(X_norm[train].mean(axis=(0, 1), dtype=np.float64), 3))
print("Train std per lead  (should be ~1):", np.round(X_norm[train].std(axis=(0, 1), dtype=np.float64), 3))

for nom, masque in [("train", train), ("val", val), ("test", test)]:
    totaux = dict(zip(CLASSES, Y[masque].sum(axis=0).astype(int)))
    print(f"Class counts in {nom}: {totaux}")

# --------------------------------------------------------------------------
# 7) Save
# --------------------------------------------------------------------------
np.save(DATA_DIR / "X_train.npy", X_norm[train])
np.save(DATA_DIR / "Y_train.npy", Y[train])
np.save(DATA_DIR / "X_val.npy", X_norm[val])
np.save(DATA_DIR / "Y_val.npy", Y[val])
np.save(DATA_DIR / "X_test.npy", X_norm[test])
np.save(DATA_DIR / "Y_test.npy", Y[test])
np.savez(DATA_DIR / "norm_stats.npz", mean=mean, std=std)
print("\nSaved train/val/test arrays in:", DATA_DIR)

plt.show()