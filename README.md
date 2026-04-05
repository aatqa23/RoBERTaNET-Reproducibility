# RoBERTaNET — Reproducibility Study
### Reproducing: *Enhanced RoBERTa Transformer Based Model for Cyberbullying Detection With GloVe Features* (Jamjoom et al., IEEE Access 2024)

**Course:** DS/AI — FAST NUCES  
**Instructor:** Dr. Qurat ul Ain  
**Due Date:** April 5, 2026

---

## Table of Contents
- [Project Overview](#project-overview)
- [Repository Structure](#repository-structure)
- [Results Summary](#results-summary)
- [Setup & Installation](#setup--installation)
- [How to Run](#how-to-run)
- [Dataset](#dataset)
- [Hardware Used](#hardware-used)
- [Key Findings](#key-findings)
- [References](#references)

---

## Project Overview

This repository contains a full from-scratch reproduction of the RoBERTaNET paper. The original paper proposes combining RoBERTa with GloVe word embeddings to detect cyberbullying in tweets across 6 categories, achieving 95% accuracy.

We reproduced the complete experimental pipeline including:
- Data preprocessing (two versions: with and without stopword removal)
- ML baselines: RF, SVM, KNN, NB, LR with TF-IDF and GloVe features
- Deep learning models: BiLSTM and ConvLSTM
- Proposed model: RoBERTa + GloVe (RoBERTaNET)
- Extension: RoBERTa + GloVe + LSTM hybrid (inspired by Tan et al., 2022)
- 5-fold cross-validation

---

## Repository Structure

```
RoBERTaNET-Reproducibility/
│
├── notebooks/
│   ├── Step1_Preprocessing.ipynb          # Data cleaning, tokenization, splitting
│   ├── Step2_ML_Baselines.ipynb           # RF, SVM, KNN, NB, LR with GloVe/TF-IDF
│   └── Step3_DeepLearning_RoBERTa.ipynb   # BiLSTM, ConvLSTM, RoBERTaNET
│
├── scripts/
│   ├── preprocessing.py                   # Standard preprocessing (with stopword removal)
│   ├── preprocessing_roberta.py           # RoBERTa preprocessing (no stopword removal)
│   ├── step2_glove_ml.py                  # GloVe + ML baselines (original)
│   ├── step2_improved_fast.py             # Improved ML baselines with tuning
│   ├── rf_rerun.py                        # RF rerun on TF-IDF sparse features
│   ├── step4_bilstm_convlstm.py           # BiLSTM + ConvLSTM training
│   ├── step5_roberta.py                   # RoBERTaNET (original preprocessing)
│   ├── step5_roberta_v2.py                # RoBERTaNET (no stopwords preprocessing)
│   └── roberta_resume.py                  # Resume RoBERTa from checkpoint
│
├── results/
│   ├── glove_ml_results.csv               # ML baseline results
│   ├── improved_results_fast.csv          # Tuned ML results
│   ├── step4_dl_results.csv               # BiLSTM + ConvLSTM results
│   ├── roberta_result.csv                 # RoBERTa v1 results
│   ├── roberta_v2_result.csv              # RoBERTa v2 results
│   ├── roberta_resumed_result.csv         # RoBERTa resumed results
│   ├── BiLSTM_history.csv                 # BiLSTM training curves
│   ├── ConvLSTM_history.csv               # ConvLSTM training curves
│   ├── roberta_history.csv                # RoBERTa training curves
│   └── label_mapping.csv                  # Class label encoding
│
├── logs/
│   ├── step2_glove_ml.log
│   ├── step2_fast.log
│   ├── rf_rerun.log
│   ├── step4_dl.log
│   ├── step5_roberta.log
│   ├── step5_roberta_v2.log
│
├── checkpoints/                           # Saved model weights (not tracked by git)
│   ├── BiLSTM_best.keras
│   ├── ConvLSTM_best.keras
│   └── roberta_best.pt
│
├── report/
│   └── RoBERTaNET_Reproducibility_Report.docx
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Results Summary

### ML Baselines (GloVe Features — Table 3 Reproduction)

| Classifier | Paper Acc | Our Acc | Gap |
|---|---|---|---|
| RF | 94% | 81.20% | -12.80% |
| KNN | 67% | 66.44% | **-0.56%** ✅ |
| NB | 85% | 76.75% | -8.25% |
| SVM | 82% | 81.96% | **-0.04%** ✅ |
| LR (bonus) | N/A | 82.16% | — |

### Deep Learning Models

| Model | Paper Acc | Our Acc | Gap |
|---|---|---|---|
| BiLSTM | 86% | 83.10% | -2.90% |
| ConvLSTM | 85% | 83.38% | -1.62% |

### Proposed RoBERTaNET Model

| Model | Paper Acc | Our Acc | Gap |
|---|---|---|---|
| RoBERTa + GloVe (v1) | 95% | 85.31% | -9.69% |
| RoBERTa + GloVe (v2, no stopwords) | 95% | 85.68% | -9.32% |
| RoBERTa + GloVe + LSTM | — | **86.70%** | — |

### 5-Fold Cross-Validation

| Model | Mean Acc | Std Dev |
|---|---|---|
| Paper RoBERTa | 95.07% | ±0.64% |
| Our SVM | 81.91% | **±0.31%** |
| Our LR | 81.82% | **±0.33%** |

> Low standard deviation confirms pipeline stability and consistent results across folds.

---

## Setup & Installation

### Prerequisites
- Python **3.12** (PyTorch does not support Python 3.14)
- NVIDIA GPU with CUDA 12.1+ (recommended) or CPU

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/RoBERTaNET-Reproducibility.git
cd RoBERTaNET-Reproducibility
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Download pretrained embeddings

**GloVe vectors** (required for ML baselines and deep learning):
```
Download: https://nlp.stanford.edu/data/glove.6B.zip
Extract and place in project root:
  glove.6B.100d.txt   ← used for BiLSTM/ConvLSTM embedding matrix
  glove.6B.300d.txt   ← used for ML baseline features
```

**Dataset** (required):
```
Download from Kaggle:
https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
Place cyberbullying_tweets.csv in project root
```

---

## How to Run

Run scripts in order. Each step saves outputs to `results/` and logs to `logs/`.

### Step 1 — Preprocessing
```bash
# Standard preprocessing (for ML + DL baselines)
python scripts/preprocessing.py

# RoBERTa-specific preprocessing (no stopword removal)
python scripts/preprocessing_roberta.py
```
**Outputs:** `train.csv`, `test.csv`, `train_roberta.csv`, `test_roberta.csv`, `label_mapping.csv`

### Step 2 — ML Baselines
```bash
# Tuned ML baselines (RF on TF-IDF, SVM/NB/LR on TF-IDF)
python scripts/step2_improved_fast.py

# RF rerun on TF-IDF sparse (fixing earlier mistake)
python scripts/rf_rerun.py
```
**Outputs:** `results/improved_results_fast.csv`, `results/RF_tfidf_result.csv`

### Step 3 — Deep Learning (BiLSTM + ConvLSTM)
```bash
python scripts/step4_bilstm_convlstm.py
```
**Outputs:** `results/step4_dl_results.csv`, `checkpoints/BiLSTM_best.keras`, `checkpoints/ConvLSTM_best.keras`

### Step 4 — RoBERTaNET (Proposed Model)

Install PyTorch first (CUDA version):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate sentencepiece
```

```bash
# v1: with stopword removal
python scripts/step5_roberta.py

# v2: without stopword removal (better for RoBERTa)
python scripts/step5_roberta_v2.py
```
**Outputs:** `results/roberta_result.csv`, `results/roberta_v2_result.csv`, `checkpoints/roberta_best.pt`

---

## Dataset

The dataset is sourced from Kaggle:  
**Cyberbullying Classification Dataset** by AndrewMVD  
https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification

| Property | Value |
|---|---|
| Total tweets | ~47,000 |
| Classes | 6 (Gender, Age, Religion, Ethnicity, Other, Not cyberbullying) |
| Balance | ~8,000 samples per class |
| Split | 80% train / 20% test (stratified) |

---

## Hardware Used

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Laptop (6GB VRAM) |
| CUDA | 12.1 |
| Driver | 591.86 |
| RAM | 16GB |
| OS | Windows 11 |
| Python | 3.12.10 |

> **Note:** Windows WDDM display driver permanently allocates ~500MB VRAM. Background processes (Teams, Edge WebView, wallpaper apps) can consume 3-4GB additional VRAM. Closing all background GPU processes before training is strongly recommended.

---

## Key Findings

1. **SVM and KNN reproduced almost exactly** (-0.04% and -0.56% gaps), confirming the data pipeline is correct.

2. **Stopword removal hurts RoBERTa.** Removing stopwords before feeding text to RoBERTa destroys grammatical context the model relies on. A dedicated no-stopword preprocessing pipeline should always be used for transformer models.

3. **GPU environment matters significantly.** The paper used Colab with 16GB RAM. Our 6GB laptop GPU with Windows background process interference caused epoch times to vary from 5 minutes to 65+ minutes, demonstrating that consumer hardware reproducibility is fundamentally limited.

4. **RoBERTa overfits on 37k samples.** Val accuracy peaked at epoch 2-3 in all runs, suggesting the paper may have used data augmentation or regularization not described in the methodology.

5. **RoBERTa-LSTM hybrid improved accuracy by +1%** over the CLS-only approach, showing that sequential modeling over all token embeddings captures additional patterns in short social media text.

---

## References

1. Jamjoom et al., "RoBERTaNET: Enhanced RoBERTa Transformer Based Model for Cyberbullying Detection With GloVe Features," *IEEE Access*, 2024.
2. Tan et al., "RoBERTa-LSTM: A Hybrid Model for Sentiment Analysis With Transformer and Recurrent Neural Network," *IEEE Access*, 2022.
3. Saifullah et al., "Cyberbullying Text Identification: A Deep Learning and Transformer-based Language Modeling Approach," *EAI Endorsed Transactions*, 2024.
4. Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach," arXiv:1907.11692, 2019.
5. Pennington et al., "GloVe: Global Vectors for Word Representation," EMNLP, 2014.