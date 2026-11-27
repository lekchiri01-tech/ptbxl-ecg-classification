"""Week 2, task 1: load all PTB-XL signals (100 Hz) and labels, save them as .npy arrays.

Educational project, not for clinical use.
"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

# --- TO EDIT: folder that contains ptbxl_database.csv and records100/ ---
DATA_PATH = Path(r"CHEMIN/VERS/ptb-xl")

OUT_PATH = Path("data_prepared")  # output folder (ignored by git)
OUT_PATH.mkdir(exist_ok=True)

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# 1) Metadata table and diagnostic superclasses
df = pd.read_csv(DATA_PATH / "ptbxl_database.csv", index_col="ecg_id")
df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

agg_df = pd.read_csv(DATA_PATH / "scp_statements.csv", index_col=0)
agg_df = agg_df[agg_df["diagnostic"] == 1]


def agreger(codes):
    classes = set()
    for code in codes:
        if code in agg_df.index:
            classes.add(agg_df.loc[code, "diagnostic_class"])
    return list(classes)


df["classes"] = df["scp_codes"].apply(agreger)

# 2) Remove ECGs that have none of the 5 superclasses
avant = len(df)
df = df[df["classes"].str.len() > 0]
print(f"ECGs removed (no class): {avant - len(df)} | remaining: {len(df)}")

# 3) Targets: one row of 5 numbers (0/1) per ECG
Y = np.array(
    [[1 if c in liste else 0 for c in CLASSES] for liste in df["classes"]],
    dtype=np.float32,
)

# 4) Signals: array of shape (n_ecg, 1000 samples, 12 leads)
X = np.zeros((len(df), 1000, 12), dtype=np.float32)
for i, chemin in enumerate(df["filename_lr"]):
    signal, _ = wfdb.rdsamp(str(DATA_PATH / chemin))
    X[i] = signal
    if (i + 1) % 2000 == 0:
        print(f"  {i + 1} / {len(df)} ECGs loaded")

# 5) Sanity checks
print("\nShape of X:", X.shape)
print("Shape of Y:", Y.shape)
print("Missing values in X:", int(np.isnan(X).sum()))
print("Total per class:", dict(zip(CLASSES, Y.sum(axis=0).astype(int))))

# 6) Save
np.save(OUT_PATH / "X.npy", X)
np.save(OUT_PATH / "Y.npy", Y)
np.save(OUT_PATH / "folds.npy", df["strat_fold"].to_numpy())
np.save(OUT_PATH / "ecg_ids.npy", df.index.to_numpy())
print("\nSaved in:", OUT_PATH.resolve())