# ECE_592_Project
# Adaptive Retrieval for Scientific Claim Verification

This project explores improving RAG by adapting the number of retrieved documents based on model confidence instead of using a fixed k.



## Repository Structure


The Notebook (ipynb) contains the full pipeline and experiments

The Outputs folder stores final results, detailed predictions, and plots!



## Overview

Standard RAG retrieves a fixed number of documents for every query.
This project implements an adaptive retrieval strategy that increases k only when the model is uncertain.

Pipeline:
- Dense retrieval using SentenceTransformers + FAISS
- Claim verification using NLI (BART-MNLI)
- Aggregation using calibrated thresholds
- Adaptive retrieval with k = 3 → 5 → 10



## Dataset

- SciFact (~1400 claims, ~5000 abstracts)
- Labels: SUPPORT, CONTRADICT, NOT_ENOUGH_INFO
- Downloaded automatically in the notebook



## Running Instructions


Run on Google Colab.

Dependencies (installed in notebook):

transformers

sentence-transformers

faiss-cpu

scikit-learn

pandas

matplotlib




The notebook:

1. Downloads dataset
2. Builds retrieval index
3. Runs NLI scoring
4. Tunes thresholds
5. Evaluates fixed-k vs adaptive-k
6. Saves outputs



## Inputs

* SciFact JSONL files (claims_train, claims_dev, corpus)
* Each claim contains text and evidence annotations



## Outputs

Saved in the folder Outputs:

* final_results.csv → overall metrics
* adaptive_best_details.csv → per-claim predictions
* Plots → performance comparison figures



## Results

* Adaptive retrieval slightly improves macro F1 over best fixed-k
* Average k is much lower (~3–4 vs 10)
* Most queries stop early at k = 3



## Summary

Adaptive retrieval reduces computation while maintaining performance, showing it is a useful extension to standard RAG.
