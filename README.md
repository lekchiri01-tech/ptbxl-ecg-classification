# ptbxl-ecg-classification

Multi-label classification of 12-lead ECGs with deep learning, built in public on the open PTB-XL dataset. One step per week, with the code, the figures and the mistakes.

> **Educational project. Not a medical device and not for clinical use.**

## Goal

Train and evaluate a 1D CNN (PyTorch) that predicts diagnostic superclasses from 10-second, 12-lead ECG recordings:

| Code | Meaning |
|------|---------|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T changes |
| CD | Conduction disturbance |
| HYP | Hypertrophy |

One ECG can carry several labels at once, so this is a **multi-label** problem.

## Dataset

[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet), a large public ECG dataset annotated by cardiologists. Please read the dataset page for its license and citation requirements.

The data is **not included** in this repository. Download it from PhysioNet and set `DATA_PATH` at the top of `prepare_data.py`.

I use the 100 Hz recordings and the official `strat_fold` column, which splits patients across folds: folds 1-8 for training, 9 for validation, 10 for testing.

## Progress

- [x] **Week 1 - Data exploration:** P/QRS/T waves, the 12 leads, diagnostic labels, class distribution
- [x] **Week 2 - Data preparation:** load all signals, folds split, band-pass filter, normalization
- [x] **Week 3 - Baseline models** on hand-crafted features
- [x] **Week 4 - First small 1D CNN** (PyTorch)
- [ ] Week 5 - Reduce overfitting, try a ResNet-1D, repeat with several seeds
- [ ] Week 6 - Final evaluation on the test fold, error analysis, explainability
- [ ] Week 7 - Small demo app
- [ ] Week 8 - Write-up

## Results so far

Macro-AUROC and macro-F1 on the **validation fold (fold 9)**. The test fold has not been used yet.

| Model | Macro-AUROC | Macro-F1 |
|-------|-------------|----------|
| Logistic regression (192 hand-crafted features) | 0.894 | 0.688 |
| Random forest (192 hand-crafted features) | 0.888 | 0.652 |
| Small 1D CNN (~140k parameters), single run | ~0.93 | - |

Caveats: the best CNN epoch was chosen on the same validation fold, so the score is slightly optimistic. It comes from a single training run. The final number will be measured on the test fold in week 6.

## Week 1: understanding the data

- Each recording has 1000 samples for 12 leads (10 s at 100 Hz).
- The same heartbeat looks different in each lead (for example, the R peak points down in V1).
- Classes are imbalanced: NORM is the largest class, HYP the smallest.
- Many ECGs carry more than one label.

![Normal ECG](figures/etape1_ecg_normal.png)
![Three leads](figures/etape2_derivations.png)
![Class distribution](figures/etape4_repartition_classes.png)

## Week 2: data preparation

- 21,388 ECGs kept (411 removed because they have none of the 5 superclasses).
- Split with the official folds: 17,084 train / 2,146 validation / 2,158 test.
- Band-pass filter 0.5-40 Hz (zero-phase) to remove baseline drift and high-frequency noise.
- Per-lead normalization computed on the **training set only**, to avoid leaking information from validation and test.

![Before and after filtering](figures/semaine2_avant_apres_filtrage.png)

*The ECG shown was chosen for its strong baseline drift, to make the effect visible. It is not a typical case.*

## Week 3: baseline

192 simple features per ECG (amplitude statistics, shape of the distribution, log-power in three frequency bands), then a logistic regression and a random forest. This sets the score the CNN has to beat.

![Baseline AUROC](figures/semaine3_baseline_auroc.png)

## Week 4: first 1D CNN

Four convolution blocks (Conv1d, BatchNorm, ReLU, MaxPool), global average and max pooling, one linear layer. Loss: `BCEWithLogitsLoss`. Optimizer: AdamW with cosine learning-rate decay. Best epoch selected on validation macro-AUROC.

The training loss keeps decreasing while the validation loss stays flat: the model starts to overfit. This is the main thing to address in week 5.

![CNN learning curves](figures/semaine4_courbes_cnn.png)

## Files

| File | Purpose |
|------|---------|
| `01_exploration.py` | Load the metadata, plot ECGs, inspect labels and class counts |
| `prepare_data.py` | Load all signals and labels and save them as `.npy` arrays |
| `02_preprocessing.py` | Folds split, band-pass filter, normalization, before/after figure |
| `03_baseline.py` | Hand-crafted features, logistic regression and random forest |
| `04_train_cnn.py` | Small 1D CNN in PyTorch with validation tracking |

Run them in this order. `data_prepared/` is created locally and is not tracked by git.

## Setup

```bash
pip install wfdb pandas numpy matplotlib scipy scikit-learn
```

PyTorch (with CUDA if you have an NVIDIA GPU): see [pytorch.org](https://pytorch.org/get-started/locally/).

## Limitations

This is a learning project on a single public dataset. Scores are on the validation fold, from a single run, and have not been validated on external data. Results must not be used for any medical decision.

## Author

Mohammed Lekchiri - L3 Engineering Sciences (Sciences pour l'Ingénieur), Université de Lorraine. Background in biomedical sciences. Looking for an alternance in medical AI / medical imaging.
