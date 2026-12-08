# ptbxl-ecg-classification

Multi-label classification of 12-lead ECGs with deep learning, built in public on the open PTB-XL dataset. One step at a time, with the code, the figures and the mistakes.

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

[PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) (PhysioNet), a large public ECG dataset annotated by cardiologists (Wagner et al., *Scientific Data*, 2020). Please read the dataset page for its license and citation requirements.

The data is **not included** in this repository. Download it from PhysioNet and set `DATA_PATH` at the top of `prepare_data.py`.

I use the 100 Hz recordings and the official `strat_fold` column, which splits patients across folds: folds 1-8 for training, 9 for validation, 10 for testing.

## Progress

- [x] Data exploration
- [x] Data preparation (folds split, band-pass filter, normalization)
- [x] Baseline models on hand-crafted features
- [x] First small 1D CNN
- [x] Overfitting experiments, ResNet-1D, 5 seeds per model
- [x] Final evaluation on the test fold
- [x] Explainability (Grad-CAM) and a small demo
- [x] Write-up

## Final results

Macro-AUROC is the main metric (macro = average over the 5 classes). Mean +/- standard deviation over 5 training seeds.

| Model | Parameters | Validation macro-AUROC | Validation macro-F1 | **Test macro-AUROC** | Test macro-F1 |
|-------|-----------:|-----------------------:|--------------------:|---------------------:|--------------:|
| Logistic regression (192 hand-crafted features) | - | 0.894 | 0.688 | not evaluated | not evaluated |
| Random forest (192 hand-crafted features) | - | 0.888 | 0.652 | not evaluated | not evaluated |
| ResNet-1D | 491,461 | 0.927 +/- 0.001 | 0.729 +/- 0.012 | not evaluated | not evaluated |
| **Small 1D CNN (selected)** | 142,245 | **0.933 +/- 0.001** | 0.735 +/- 0.008 | **0.927 +/- 0.001** | 0.729 +/- 0.017 |

The baselines (single run) were only measured on the validation fold. The test fold was used **once**, for the model selected on validation (the small CNN).

Per-class results of the small CNN on the test fold (mean over 5 seeds):

| Class | AUROC | F1 (threshold 0.5) |
|-------|------:|-------------------:|
| NORM | 0.945 | 0.860 |
| MI | 0.923 | 0.692 |
| STTC | 0.938 | 0.763 |
| CD | 0.921 | 0.742 |
| HYP | 0.908 | 0.589 |

Averaging the probabilities of the 5 CNNs (an ensemble, a different method) gives a test macro-AUROC of 0.932. It is reported separately and is not the headline number.

For context, published benchmarks on this task report macro-AUROC around 0.92-0.93 on the test fold (for example Strodthoff et al., 2021). The setups differ, so this is only an approximate comparison.

### What I found

- **The smaller model won.** The 142k-parameter CNN beat the 491k-parameter ResNet-1D on every one of the 5 seeds (0.933 vs 0.927 validation macro-AUROC). With about 17,000 training ECGs, a bigger network overfits earlier (its best epoch is around 10, versus 15-19 for the CNN). I did not tune the ResNet's hyperparameters, so this holds for this training recipe only.
- **Light data augmentation did not help.** Amplitude scaling, small noise and time shifts, plus stronger regularization, changed the validation macro-AUROC by about +0.001, which is within the noise.
- **Test is slightly below validation** (0.927 vs 0.933), as expected: the model and its best epoch were chosen on the validation fold.
- **Hypertrophy (HYP) is the hardest class** (AUROC 0.908, F1 0.589).
- **F1 is noisier than AUROC**, because it depends on a fixed 0.5 threshold and on rare classes.

- **At the 0.5 threshold, the model is cautious on the rarer classes.** On the test fold (confusion matrices below, average of the 5 models), it finds 125 of the 262 true HYP cases (about 48%) and 358 of the 550 true MI cases (about 65%), but when it does predict them it is right about 80% of the time. A lower threshold chosen on the validation fold would trade some precision for recall. I did not do this.

### Figures

![CNN vs ResNet-1D, 5 seeds](figures/semaine5_comparaison_modeles.png)
![ROC curves and validation vs test](figures/semaine6_roc_test.png)
![Confusion matrices per class](figures/semaine6_matrices_confusion.png)

*In the ROC figure, the left panel uses the average of the 5 models (so its AUCs are slightly higher), while the right panel and the tables use the mean of the single models.*

## How it works

1. **Preparation.** 21,388 ECGs kept (411 removed because they have none of the 5 superclasses). Split with the official folds: 17,084 train / 2,146 validation / 2,158 test.
2. **Filtering.** Zero-phase Butterworth band-pass 0.5-40 Hz to remove baseline drift and high-frequency noise.
3. **Normalization.** Per-lead z-score with the mean and standard deviation computed on the **training set only**, to avoid leaking information from validation and test.
4. **Baselines.** 192 simple features per ECG (amplitude statistics, distribution shape, log-power in three frequency bands), then logistic regression (one-vs-rest, balanced class weights) and a random forest (200 trees).
5. **CNN.** Four blocks of Conv1d, BatchNorm, ReLU, MaxPool, then global average + max pooling and one linear layer. Loss: `BCEWithLogitsLoss` (one sigmoid per class, because labels are not exclusive). Optimizer: AdamW with cosine learning-rate decay. Early stopping on validation macro-AUROC.
6. **ResNet-1D.** Same training recipe, with residual blocks (the input is added to the output of two convolutions) instead of plain blocks.

![Before and after filtering](figures/semaine2_avant_apres_filtrage.png)

*The ECG shown was chosen for its strong baseline drift, to make the effect visible. It is not a typical case.*

![Baseline AUROC](figures/semaine3_baseline_auroc.png)
![CNN learning curves](figures/semaine4_courbes_cnn.png)

## Explainability

`08_explainability.py` computes a Grad-CAM map for the CNN: it highlights the moments of the ECG that most increased the score of a class. The map is over time (the 12 leads are mixed by the first convolution) and is drawn on lead II for readability.

![Grad-CAM examples](figures/semaine7_explicabilite.png)

For each class, the example is the most confidently predicted ECG that has only that label (all five have a score of 1.00), so these are easy cases, not typical ones.

What I see, with caution:
- The highlighted bands repeat with the heartbeat, so the model uses the beat structure along the whole recording rather than one isolated event.
- In the CD example, the darkest bands cover the wide QRS complexes, which fits the idea of a conduction disturbance.
- In the other examples the maps are more diffuse. In the STTC example, several bands fall just after the QRS (where the ST segment and T wave are), but the maps are coarse (about 0.16 s per cell) and I cannot say more than that.

This shows where the model looks, not that its reasoning is medically correct. I have not validated these maps with a cardiologist, and they should not be read as clinical evidence.

## Demo

No dataset download needed: the repository includes 12 random test-fold ECGs (`demo_samples.npz`, not hand-picked, so mistakes are included) and the trained weights.

```bash
python 09_demo.py          # ECG number 0
python 09_demo.py 5        # ECG number 5 (0 to 11)
python 09_demo.py 5 show   # also opens the figure window
```

It prints the 5 probabilities next to the true labels and saves a figure with the 12 leads.

## Files

| File | Purpose |
|------|---------|
| `01_exploration.py` | Load the metadata, plot ECGs, inspect labels and class counts |
| `prepare_data.py` | Load all signals and labels and save them as `.npy` arrays |
| `02_preprocessing.py` | Folds split, band-pass filter, normalization, before/after figure |
| `03_baseline.py` | Hand-crafted features, logistic regression and random forest |
| `04_train_cnn.py` | Small 1D CNN in PyTorch with validation tracking |
| `05_train_cnn_aug.py` | Same CNN with data augmentation and stronger regularization |
| `06_resnet_multiseed.py` | CNN vs ResNet-1D, 5 seeds each, mean +/- std on validation |
| `07_test_evaluation.py` | Final evaluation of the selected CNN on the test fold |
| `08_explainability.py` | Grad-CAM figure and demo samples |
| `09_demo.py` | Small demo on 12 sample ECGs |

Run them in this order. `data_prepared/` is created locally and is not tracked by git.

## Setup

```bash
pip install -r requirements.txt
```

PyTorch with CUDA support (for an NVIDIA GPU): see [pytorch.org](https://pytorch.org/get-started/locally/). Training each model takes under a minute on an RTX 3060 laptop GPU.

## Limitations

- One public dataset, with no external validation: results may not transfer to other hospitals, devices or populations.
- Only the 5 diagnostic superclasses, at 100 Hz, with default thresholds (0.5) and no calibration.
- The model and its best epoch were selected on the validation fold, so validation scores are slightly optimistic.
- The baselines were run once and not evaluated on the test fold.
- The ResNet-1D was not tuned, so the comparison holds for one training recipe only.
- Grad-CAM maps are a visual aid, not a clinical explanation.
- Results must not be used for any medical decision.

## Author

Mohammed Lekchiri - L3 Engineering Sciences (Sciences pour l'Ingénieur), Université de Lorraine. Background in biomedical sciences. Looking for an alternance in medical AI / medical imaging.
