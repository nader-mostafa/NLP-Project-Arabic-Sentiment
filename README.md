# Arabic Sentiment Analysis on ArSAS

Three-class sentiment classification (Negative, Neutral, Positive) of Arabic tweets. We build a classical baseline (TF-IDF + Logistic Regression) and compare it with five fine-tuned BERT-based models, all trained and evaluated on the same data split.

> AI Skills course project, NLP track, Idea 8.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Repository Structure](#repository-structure)
- [Methodology](#methodology)
- [Setup](#setup)
- [Results](#results)
- [Team](#team)
- [References](#references)

## Project Overview
The goal is to predict the sentiment of an Arabic tweet. Every team member fine-tunes a different pre-trained transformer on one shared, cleaned split, so the models can be compared fairly.

| Model | Notebook | Owner |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | `01_data_and_baseline` | Nader Mostafa |
| AraBERT | `02_arabert` | Nader Mostafa |
| MARBERT | `03_marbert` | add name |
| CAMeLBERT | `04_camelbert` | add name |
| mBERT | `05_mbert` | add name |
| XLM-R | `06_xlmr` | add name |
| Final comparison on the test set | `07_final_comparison` | add name |

## Dataset
**ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets** (18,678 tweets, three sentiment labels).
Source: [Hugging Face, `Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets`](https://huggingface.co/datasets/Qanadil/ArSAS_An_Arabic_Speech-Act_and_Sentiment_Corpus_of_Tweets).
The original file is kept untouched in `data/raw/arsas_raw.csv`.

Class distribution of the original data:

| Negative | Neutral | Positive |
|---|---|---|
| 7,384 | 6,894 | 4,400 |

### Cleaned splits
Stratified 80 / 10 / 10 split, saved in `data/`:

| Split | Rows | Negative | Neutral | Positive |
|---|---|---|---|---|
| `train.csv` | 14,872 | 5,872 | 5,496 | 3,504 |
| `validation.csv` | 1,831 | 728 | 668 | 435 |
| `test.csv` | 1,842 | 726 | 680 | 436 |

Main columns: `Tweet_text` (original tweet), `clean` (cleaned text used by the models), `Sentiment_label` (target).

## Repository Structure
```
.
├── data/
│   ├── raw/arsas_raw.csv        # original dataset, unchanged
│   ├── train.csv                # cleaned training split
│   ├── validation.csv           # cleaned validation split
│   └── test.csv                 # cleaned test split (held out)
├── notebooks/
│   ├── 01_data_and_baseline.ipynb
│   └── 02_arabert.ipynb
├── models/                      # per-model results files (weights are not committed)
│   └── arabert_results.json
├── docs/                        # project documents
├── requirements.txt
└── README.md
```
Notebooks `03` to `07` are added by the other team members.

## Methodology
1. **Data cleaning.** Checked for missing values (none), removed duplicate tweets, and cleaned the text into a new `clean` column while keeping the original tweet.
2. **Split.** One stratified 80 / 10 / 10 split shared by every model, with overlap between splits removed.
3. **Baseline.** TF-IDF (10,000 unigram features) with Logistic Regression.
4. **BERT models.** Each member fine-tunes one pre-trained model on `train.csv` and evaluates it on `validation.csv`.
5. **Final comparison.** The test set stays untouched until the last notebook, where all models are evaluated on it once.

Metrics: accuracy and macro F1 (macro F1 treats the three classes equally, which matters because Positive is the smallest class).

## Setup
Requirements: Python 3.10 or newer. The BERT notebooks are meant to run on Google Colab with a **T4 GPU** (Runtime > Change runtime type).

```bash
git clone https://github.com/nader-mostafa/NLP-Project-Arabic-Sentiment.git
cd NLP-Project-Arabic-Sentiment
pip install -r requirements.txt
```

Run the notebooks in order from the `notebooks/` folder. `02_arabert.ipynb` asks for `train.csv` and `validation.csv` from `data/`.

## Results
Validation set results. Rows marked "pending" have not been run yet.

| Model | Accuracy | Macro F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.773 | 0.753 |
| AraBERT | 0.8422 | 0.8282 |
| MARBERT | pending | pending |
| CAMeLBERT | pending | pending |
| mBERT | pending | pending |
| XLM-R | pending | pending |

### AraBERT per-class report (validation, 1,831 tweets)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.90 | 0.89 | 0.89 | 728 |
| Neutral | 0.81 | 0.89 | 0.85 | 668 |
| Positive | 0.80 | 0.70 | 0.75 | 435 |

Confusion matrix (rows = true label, columns = predicted):

| True \ Predicted | Negative | Neutral | Positive |
|---|---|---|---|
| Negative | 646 | 47 | 35 |
| Neutral | 36 | 593 | 39 |
| Positive | 37 | 95 | 303 |

AraBERT settings: `aubmindlab/bert-base-arabertv02`, 3 epochs, batch size 32, learning rate 2e-5, max length 128, best epoch picked by validation macro F1. Training took about 4 minutes on a Colab T4 GPU.

Observations: AraBERT beats the TF-IDF baseline by about 7 points on both accuracy and macro F1. Positive is the weakest class, and its most common mistake is being predicted as Neutral (95 tweets).

Test set results will be added after `07_final_comparison`.

## Team
| Member | Role |
|---|---|
| Nader Mostafa | add role (AraBERT, data cleaning, baseline) |
| add name | add role |
| add name | add role |
| add name | add role |
| add name | add role |

## References
- ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets. LREC 2018 workshop paper (linked from the dataset card). http://lrec-conf.org/workshops/lrec2018/W30/pdf/22_W30.pdf
- AraBERT: `aubmindlab/bert-base-arabertv02` on Hugging Face.
