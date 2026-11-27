"""Week 3: baseline models on hand-crafted features (no deep learning yet).

Goal: get a reference score that the 1D CNN must beat later.
Input : data_prepared/X_train.npy, Y_train.npy, X_val.npy, Y_val.npy (from 02_preprocessing.py)
Output: results/baseline_val.csv, figures/semaine3_baseline_auroc.png

The TEST set is NOT used here. It is kept for the final evaluation (week 6).

Educational project, not for clinical use :)
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data_prepared"
FIG_DIR = HERE / "figures"
RES_DIR = HERE / "results"
FIG_DIR.mkdir(exist_ok=True)
RES_DIR.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
FS = 100
BANDES = [(0.5, 5), (5, 15), (15, 40)]  # frequency bands in Hz

if not (DATA_DIR / "X_train.npy").exists():
    raise SystemExit(
        "Cannot find data_prepared/X_train.npy. Run 02_preprocessing.py first "
        "and keep 'data_prepared' next to this script."
    )

# --------------------------------------------------------------------------
# 1) Load train and validation sets (test is left untouched)
# --------------------------------------------------------------------------
X_train = np.load(DATA_DIR / "X_train.npy")
Y_train = np.load(DATA_DIR / "Y_train.npy").astype(int)
X_val = np.load(DATA_DIR / "X_val.npy")
Y_val = np.load(DATA_DIR / "Y_val.npy").astype(int)
print("Train:", X_train.shape, Y_train.shape, "| Val:", X_val.shape, Y_val.shape)


# --------------------------------------------------------------------------
# 2) Hand-crafted features: 16 simple numbers per lead -> 192 per ECG
# --------------------------------------------------------------------------
def caracteristiques(X, batch=2000):
    morceaux = []
    for i in range(0, len(X), batch):
        b = X[i : i + batch].astype(np.float64)  # (n, 1000, 12)
        n = b.shape[1]
        feats = [
            b.std(axis=1),                       # spread of the signal
            b.min(axis=1),                       # lowest value
            b.max(axis=1),                       # highest value
            b.max(axis=1) - b.min(axis=1),       # peak-to-peak amplitude
            np.abs(b).mean(axis=1),              # mean absolute value
            np.diff(b, axis=1).std(axis=1),      # roughness (how fast it changes)
            skew(b, axis=1),                     # asymmetry of the distribution
            kurtosis(b, axis=1),                 # "peakedness" (sharp QRS -> high)
        ]
        for p in np.percentile(b, [5, 25, 50, 75, 95], axis=1):
            feats.append(p)                      # 5 percentiles of the amplitude
        puissance = np.abs(np.fft.rfft(b, axis=1)) ** 2 / n
        freqs = np.fft.rfftfreq(n, d=1 / FS)
        for bas, haut in BANDES:                 # log power in 3 frequency bands
            masque = (freqs >= bas) & (freqs < haut)
            feats.append(np.log(puissance[:, masque, :].sum(axis=1) + 1e-8))
        morceaux.append(np.concatenate(feats, axis=1))  # (n, 16 * 12)
    return np.nan_to_num(np.concatenate(morceaux, axis=0)).astype(np.float32)


t0 = time.time()
F_train = caracteristiques(X_train)
F_val = caracteristiques(X_val)
print(f"Features: train {F_train.shape} | val {F_val.shape} ({time.time() - t0:.0f} s)")

# --------------------------------------------------------------------------
# 3) Two classical models (multi-label: one yes/no decision per class)
# --------------------------------------------------------------------------
modeles = {
    "Logistic regression": make_pipeline(
        StandardScaler(),
        OneVsRestClassifier(LogisticRegression(max_iter=2000, class_weight="balanced")),
    ),
    "Random forest": RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=0,
    ),
}


def probas(modele, F):
    """Return an (n, 5) array of probabilities, whatever the model type."""
    p = modele.predict_proba(F)
    if isinstance(p, list):  # random forest returns one array per class
        p = np.column_stack([q[:, 1] for q in p])
    return p


def evaluer(Y_vrai, P):
    auc = np.array([roc_auc_score(Y_vrai[:, k], P[:, k]) for k in range(len(CLASSES))])
    f1 = np.array(
        [f1_score(Y_vrai[:, k], (P[:, k] >= 0.5).astype(int), zero_division=0)
         for k in range(len(CLASSES))]
    )
    return auc, f1


# --------------------------------------------------------------------------
# 4) Train and evaluate on the VALIDATION set
# --------------------------------------------------------------------------
lignes = []
auc_par_modele = {}
for nom, modele in modeles.items():
    t0 = time.time()
    modele.fit(F_train, Y_train)
    P = probas(modele, F_val)
    auc, f1 = evaluer(Y_val, P)
    auc_par_modele[nom] = auc
    print(f"\n=== {nom} (trained in {time.time() - t0:.0f} s) ===")
    for k, c in enumerate(CLASSES):
        print(f"  {c:5s} AUROC = {auc[k]:.3f} | F1 = {f1[k]:.3f}")
        lignes.append({"model": nom, "class": c, "AUROC": auc[k], "F1": f1[k]})
    print(f"  MACRO AUROC = {auc.mean():.3f} | MACRO F1 = {f1.mean():.3f}")
    lignes.append({"model": nom, "class": "MACRO", "AUROC": auc.mean(), "F1": f1.mean()})

print("\nReference: a model that guesses at random has an AUROC of 0.5.")

pd.DataFrame(lignes).to_csv(RES_DIR / "baseline_val.csv", index=False)
print("Results saved in:", RES_DIR / "baseline_val.csv")

# --------------------------------------------------------------------------
# 5) Figure: AUROC per class for both models
# --------------------------------------------------------------------------
x = np.arange(len(CLASSES))
largeur = 0.38
fig, ax = plt.subplots(figsize=(10, 5))
for j, (nom, auc) in enumerate(auc_par_modele.items()):
    ax.bar(x + (j - 0.5) * largeur, auc, largeur, label=f"{nom} (macro {auc.mean():.3f})")
ax.axhline(0.5, color="gray", linestyle="--", label="Chance (0.5)")
ax.set_xticks(x)
ax.set_xticklabels(CLASSES)
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("AUROC (validation set)")
ax.set_title("PTB-XL baseline models on hand-crafted features")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "semaine3_baseline_auroc.png", dpi=150)
print("Figure saved:", FIG_DIR / "semaine3_baseline_auroc.png")
plt.show()
