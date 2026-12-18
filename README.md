# 🖐️ Fingerprint Pattern Classification

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](PUT-YOUR-STREAMLIT-LINK-HERE)

A Pattern Recognition project that classifies fingerprint images into three pattern classes: **Arch, Loop, and Whorl**, with an interactive Streamlit dashboard.

**🔗 Live demo:** https://bur5ecuhymm4kevzkyzyhj.streamlit.app/

## Dashboard

| Predict | Evaluation | K-Means |
|---|---|---|
| ![Predict](screenshots/predict.png) | ![Evaluation](screenshots/evaluation.png) | ![K-Means](screenshots/kmeans.png) |

## Features
- **Predict:** upload a fingerprint image or pick a random test image, then classify it with SVM or KNN.
- **Evaluation:** Accuracy, Precision, Recall, F1-score, confusion matrices, classification reports, and 5-fold cross-validation.
- **K-Means:** unsupervised clustering of the HOG features, visualized with PCA.

## Method
1. Convert each image to grayscale and resize to 128×128.
2. Extract **HOG** features (8100 features per image).
3. Standardize the features, then train **KNN** (k=5) and **SVM** (RBF kernel, C=10).
4. Exact duplicate images between train and test are removed to reduce data leakage.

## Dataset
[NIST DB4 Fingerprint Pattern](https://www.kaggle.com/datasets/baracuda0118/nist-db4-fingerprint-pattern) (Kaggle): 1679 training images and 242 test images after duplicate removal.

## Results (test set, macro-averaged)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| KNN | 0.7727 | 0.7962 | 0.7728 |
| SVM | 0.8843 | 0.8863 | 0.8843 |

SVM outperforms KNN, which is expected with 8100-dimensional HOG features where distance-based KNN struggles.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
The dataset is downloaded automatically with `kagglehub` on first run.

## Tech stack
Python · Streamlit · scikit-learn · scikit-image · OpenCV · pandas · matplotlib
