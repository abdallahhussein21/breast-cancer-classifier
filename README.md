# Breast Cancer Tumor Classification

A supervised machine learning pipeline to classify breast tumors as 
malignant or benign using the Wisconsin Diagnostic dataset.

## Tools & Technologies
- Python 3
- scikit-learn
- NumPy / pandas

## Dataset
- Source: UCI Machine Learning Repository (via sklearn)
- 569 samples, 30 numerical features, 2 classes (Malignant / Benign)

## Project Structure
- `main.py` — entry point and workflow orchestration
- `data_utils.py` — data loading, stratified split, StandardScaler preprocessing
- `models.py` — model definitions (Neural Network, Naive Bayes, Decision Tree)
- `evaluation.py` — 5-fold cross-validation and test set evaluation

## How to Run
```bash
