# Credit Card Fraud Detection:

A machine learning pipeline designed to detect fraudulent credit card transactions by addressing extreme class imbalance (0.17% fraud rate) through advanced resampling techniques.

## Project Overview

This project tackles the inherent challenge of highly skewed financial datasets by implementing and comparing multiple sampling strategies. The objective is to establish a representative training environment for a Logistic Regression classifier, maximizing recall for the minority class without introducing excessive noise or completely deteriorating precision.

## Technical Architecture and Methodology

*   **Data Pipeline and Auditing:** Analyzes a high-dimensional dataset of 284,807 PCA-transformed transactions. Implements strict stratified splitting, ensures accurate target class label mapping for fraud and non-fraud classifications, and isolates StandardScaler transformations to prevent data leakage during temporal and monetary feature scaling.
*   **Baseline Evaluation:** Establishes a baseline Logistic Regression model on the raw imbalanced data, demonstrating the failure of accuracy as a metric and utilizing logarithmic distribution charting to visualize the severity of the 99.8% to 0.17% split.
*   **Naive Oversampling (SMOTE):** Employs the Synthetic Minority Over-sampling Technique to synthetically balance the dataset, evaluating the trade-off between increased fraud detection capability and the generation of noisy boundaries.
*   **Clustering-Based Oversampling (CBO):** Utilizes K-Means clustering specifically on the minority class to identify latent fraud sub-groups. Applies the Elbow Method to determine optimal K, followed by cluster-specific oversampling to ensure all distinct fraud typologies are proportionally represented without generating data in empty feature space.
*   **Clustering-Based Undersampling (CBU):** Implements an alternative strategy by clustering the majority class (non-fraud) and strategically down-sampling proportionally from each cluster. This preserves the original geometric distribution of legitimate transactions while achieving parity with the minority class.

## Execution and Usage

**Dependencies**

*   Python 3.x
*   Pandas
*   NumPy
*   Matplotlib
*   Scikit-Learn

**Running the Model**

1. Clone the repository to your local machine.
2. Make sure to install the dataset as credicard.csv in the same repository from kaggle: https://www.kaggle.com/datasets/saurabhbadole/credit-card-dataset
3. Open the main Jupyter Notebook (`Model.ipynb`) and run.