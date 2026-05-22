# Parkinson's Disease EEG Diagnostic System

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Machine_Learning-Scikit_Learn-orange.svg)
![Flask](https://img.shields.io/badge/Backend-Flask-green.svg)
![Vanilla JS](https://img.shields.io/badge/Frontend-Vanilla_JS-yellow.svg)
![Accuracy](https://img.shields.io/badge/Accuracy-90.83%25-brightgreen.svg)

An end-to-end Machine Learning pipeline that predicts the likelihood of Parkinson's Disease directly from raw human electroencephalogram (EEG) signals. Trained on the OpenNeuro ds007526 dataset (144 subjects, 46,610 epochs).

---

## Architecture & Features

- **Stacking Ensemble Method:** The predictive engine utilizes a Scikit-Learn Stacking Ensemble. It synthesizes probabilities from a Support Vector Machine (SVM), Bagging Classifier (Decision Trees), and a Random Forest Classifier, passing them to a Logistic Regression Meta-Classifier to achieve 90.83% validation accuracy.
- **Unsupervised Learning (K-Means):** The architecture utilizes a K-Means clustering layer to segment and group patient biomarkers into distinct phenotypes.
- **Biomarker Extraction (PSD):** The pipeline slices raw EEG signals into 2-second overlapping epochs, computing statistical power features using Welch's Method for standard brainwave frequencies (Delta, Theta, Alpha, Beta, Gamma). It extracts 95 numerical features per epoch.
- **Explainable AI (XAI):** The system dynamically leverages the Random Forest estimator from the ensemble to compute `feature_importances_`, presenting a transparent feature map in the web interface.
- **Web Interface:** A responsive dashboard styled in CSS that takes uploaded files, interacts with the Flask backend, and presents the prediction results.

---

## Quickstart Guide

### 1. Clone & Install
Ensure you have Python installed, then create the virtual environment and install dependencies:
```bash
python -m venv .venv
.\.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Launch the Web Server
Launch the Flask backend server:
```bash
python app.py
```

### 3. Diagnose a Patient
- Open your browser to `http://localhost:5000`
- Upload an EEG file (such as `.set`, `.fif`, or `.edf`).
- Click "Run Analysis" to view the patient metrics and analytical graphs.

---

## Developer Commands

**Train the Stacking Model from scratch:**
```bash
python src/train.py
```
