# Human Activity Recognition using PCA and SVM

## Overview
This project implements a **Human Activity Recognition (HAR)** system using **Principal Component Analysis (PCA)** for dimensionality reduction and a **Support Vector Machine (SVM)** for classification. The model is trained and evaluated on sensor data collected from smartphone accelerometers and gyroscopes.

The primary goal is to demonstrate that high-dimensional sensor data (561 features) can be drastically reduced via PCA—retaining 95% of the variance—without a significant drop in classification accuracy, paving the way for lighter models suitable for resource-constrained environments.

---

## Dataset
The project uses the **UCI Human Activity Recognition** dataset.

| Property              | Value                                      |
|-----------------------|--------------------------------------------|
| **Training samples**  | 7,352                                      |
| **Test samples**      | 2,947                                      |
| **Features**          | 561 (time and frequency domain variables)  |
| **Classes**           | 6                                          |
| **Class labels**      | `LAYING`, `SITTING`, `STANDING`, `WALKING`, `WALKING_DOWNSTAIRS`, `WALKING_UPSTAIRS` |

### Files
- `train.csv` — Labeled training data
- `test.csv` — Labeled test data (used as unseen hold-out set)

---

## Workflow

1. **Data Loading**  
   Training and test datasets are loaded from CSV files.

2. **Preprocessing**  
   - The `subject` identifier column is dropped  
   - Features (`x`) are separated from the `Activity` label (`y`)  
   - No missing values are found (verified via `isnull().sum().sum() == 0`)  
   - Features are standardized using `StandardScaler`

3. **Dimensionality Reduction with PCA**  
   - PCA is applied with `n_components=0.95` to retain 95% of the total variance  
   - The PCA model is fitted on the training data and used to transform both training and test sets

4. **Model Training (SVM)**  
   - **Baseline model:** `SVC(kernel="linear")` trained on PCA-reduced data  
   - **Hyperparameter tuning:** `RandomizedSearchCV` with 5‑fold cross‑validation over `C ∈ {1, 10, 20}`, `kernel ∈ {linear, rbf}`, and `gamma ∈ {scale, auto}`  
   - **Final model:** `SVC(C=10, kernel="linear", gamma="auto")`

5. **Evaluation**  
   - Accuracy, Precision, Recall, and F1‑score are computed  
   - Confusion matrices are generated both numerically and visually

---

## Results

### Baseline Model (train-test split)
**Accuracy:** `96.69%`

| Activity              | Precision | Recall | F1‑score | Support |
|-----------------------|-----------|--------|----------|---------|
| LAYING                | 1.00      | 1.00   | 1.00     | 537     |
| SITTING               | 0.95      | 0.90   | 0.92     | 491     |
| STANDING              | 0.91      | 0.95   | 0.93     | 532     |
| WALKING               | 0.98      | 1.00   | 0.99     | 496     |
| WALKING_DOWNSTAIRS    | 1.00      | 0.97   | 0.99     | 420     |
| WALKING_UPSTAIRS      | 0.99      | 0.99   | 0.99     | 454     |

### Final Model (on unseen test.csv)
**Accuracy:** `92.60%`

| Activity              | Precision | Recall | F1‑score | Support |
|-----------------------|-----------|--------|----------|---------|
| LAYING                | 1.00      | 1.00   | 1.00     | 537     |
| SITTING               | 0.90      | 0.88   | 0.89     | 496     |
| STANDING              | 0.89      | 0.91   | 0.90     | 518     |
| WALKING               | 0.96      | 1.00   | 0.98     | 499     |
| WALKING_DOWNSTAIRS    | 1.00      | 0.93   | 0.96     | 394     |
| WALKING_UPSTAIRS      | 0.95      | 0.95   | 0.95     | 500     |

> **Key takeaway:** Even with ~80% feature reduction (≈100 principal components), the model maintains **>92% overall accuracy**.  
> Static activities (`LAYING`, `WALKING`) are recognized almost perfectly, while slightly more confusion occurs between `SITTING` and `STANDING`.

---

## Requirements

- Python 3.7+
- `numpy`
- `pandas`
- `matplotlib`
- `seaborn`
- `scikit-learn`

Install with:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn

---

## Usage

1. Clone the repository and place `train.csv` and `test.csv` in the project folder.
2. Run the preprocessing and baseline model notebook.
3. Execute the hyperparameter tuning and final evaluation notebook.
4. View the generated confusion matrices and classification reports.

---

## Project Structure (Suggested)


.
├── README.md
├── train.csv
├── test.csv
├── notebook_1_preprocessing.ipynb      # Data exploration & PCA
└── notebook_2_modeling_evaluation.ipynb # SVM training, tuning & results

---

## Limitations & Future Work

- **No inference‑time metrics** (latency, memory usage, model size) were measured in this study.  
- The model’s suitability for **real‑time edge deployment** on IoT devices remains to be evaluated quantitatively.  
- Future work may explore **lighter classifiers** (e.g., Decision Trees, k‑NN) or **embedded feature selection** to further reduce computational cost while preserving accuracy.

---

## Acknowledgements

- **Dataset:** [UCI Machine Learning Repository — Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones)  
- **Original authors:** Anguita, D., Ghio, A., Oneto, L., Parra, X., & Reyes-Ortiz, J. L. (2013)

---

## License
This project is intended for educational and research purposes. Please refer to the original dataset license for redistribution constraints.


---