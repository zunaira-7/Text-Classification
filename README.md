# News Article Text Classification — Roll No. MSDS25049

## Overview
This project classifies news article text into model-predicted `REAL` and `FAKE` classes. It includes an EmbeddingBag baseline, an LSTM classifier, sequence-length experiments, and a local inference script.

Important: this is a text classifier, not a fact-checking service. Predictions reflect patterns learned from the training data and do not verify current events.

## Project files
- `txt_classifier.py` — training/evaluation script.
- `inference_049.py` — local inference script.
- `length_histogram.png` — raw article-length histogram generated during Task 3.1.
- `requirements.txt` — Python package requirements.
- `Text_Classification_Report_Roll_MSDS25049.docx` — editable report.
- Model checkpoints (`.pth`) — keep the chosen checkpoint in the inference folder or provide its full path.

## Dataset
The training script expects CSV files with an `article` column and a `label_idx` column. In the original Kaggle environment, the files were `txt_train.csv`, `txt_val.csv`, and `txt_test.csv`. Update paths in the script to match your environment. Do not upload restricted data unless permitted.

## Environment
Training results were recorded in Kaggle (reported Tesla T4 GPU). Local inference was tested on Windows with Python 3.12 and VS Code.

## Install
Create and activate a virtual environment in PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run inference interactively
Put `inference_049.py` and your chosen `.pth` checkpoint in the same directory, then:
```powershell
python inference_049.py
```
Press Enter at the checkpoint prompt to use `final_lstm_15epochs.pth` if it is in the current directory. Then paste the complete article on one line and press Enter. If the checkpoint is elsewhere, enter its full path.

Command-line alternative:
```powershell
python inference_049.py --checkpoint final_lstm_15epochs.pth --text "Paste a complete article here."
```

## Recorded results
- Batch 1, `max_len=-1`: test loss 0.0794, accuracy 97.30%, runtime 14.358 s.
- Batch 1, `max_len=1024`: test loss 0.0790, accuracy 97.30%, runtime 15.986 s.
- Batch 32, `max_len=1024`: test loss 0.1873, accuracy 93.24%, runtime 5.092 s.
- Batch 32, `max_len=-1`: expected tensor-stacking error because article sequences had different lengths (reported 140 and 517 tokens). No completed test metrics were produced.
- LSTM + Adam, 15 epochs: test loss 0.6461, accuracy 83.78%, runtime 6.282 s.
- Pakistan news inference example: prediction REAL; Real probability 99.53%, Fake probability 0.47%. This is not factual verification.
- Earlier 5-epoch optimizer comparison: SGD accuracy 83.78%, Adam accuracy 91.89%. The 15-epoch optimizer logs were duplicated/ambiguous and should be rerun separately for a valid comparison.

## Why Experiment 4 failed
With `batch_size=32` and `max_len=-1`, articles retain different token lengths. The batching code calls `torch.stack()`, which requires equal tensor dimensions. A 140-token sequence and a 517-token sequence cannot be stacked. Fixed-length or dynamic padding resolves this; batch size 1 also avoids this specific mismatch. In this assignment configuration, the error demonstrates why padding is required.

## Submission checklist
- Confirm source and inference scripts are included.
- Include the histogram and required figures.
- Verify checkpoint architecture/configuration and add the Google Drive shareable checkpoint URL here: **[https://drive.google.com/drive/folders/1WTgS-KAgf_RDrBrk8PD6uK0opR3Yboe-?usp=drive_link]**.
- Include the ChatGPT conversation link if the assignment requires disclosure of AI assistance.
- Use a private GitHub repository and meaningful commits if required; add the TA as collaborator.
- Ensure filenames in the report, README, and repository match.
chatgpt: **https://chatgpt.com/share/6ad910be-36dc-83ee-9ad8-d0ecff00da8e**
