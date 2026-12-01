# Student Performance & Lifestyle System

A machine learning project that predicts student outcomes from demographic, academic, and lifestyle data. It covers two tasks on the same dataset:

- **Regression**: predict a student's `exam_score` (0–100)
- **Classification**: predict whether a student `passed` (1) or failed (0)

The notebook walks through preprocessing, linear regression, manual gradient descent, polynomial regression, Lasso, ElasticNet, and logistic regression, and ends with a comparison table.

## Dataset

- **File:** `students.csv`
- **Size:** 102,000 rows × 28 columns, no missing values
- **Source:** Kaggle dataset `bscs0053mubirhussain/student-record`
- **Class balance:** 79.9% passed (81,476) vs 20.1% failed (20,524)
- **Exam score:** mean 70.85, std 13.01, range 22–100

### Features (24 after dropping targets and ID)

| Type | Columns |
|---|---|
| Categorical (8) | `gender`, `school_type`, `school_location`, `parental_education`, `family_income`, `motivation_level`, `teacher_quality`, `peer_influence` |
| Numeric (16) | `grade_level`, `age`, `internet_access`, `distance_to_school_km`, `study_hours_per_week`, `attendance_pct`, `part_time_job`, `screen_time_hours_per_day`, `social_media_hours_per_day`, `sleep_hours_per_night`, `physical_activity_hours_per_week`, `extracurricular_activities`, `tutoring_sessions_per_month`, `learning_disability`, `stress_level`, `previous_score` |

**Targets:** `exam_score` (regression), `passed` (classification).
**Dropped:** `student_id`, `final_grade` (to avoid leakage).

## Project Structure

```
.
├── student-performance-and-lifestyle-system.ipynb
├── students.csv          # place next to the notebook
└── README.md
```

## Setup

### Requirements

- Python 3.8+
- pandas, numpy, matplotlib, seaborn, scikit-learn

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

### Running

1. Put `students.csv` in the same folder as the notebook (or on Colab at `/content/students.csv`, or the Kaggle path above).
2. Launch Jupyter and run all cells:
   ```bash
   jupyter notebook student-performance-and-lifestyle-system.ipynb
   ```

The notebook checks `/content/students.csv`, `students.csv`, and the Kaggle input path in that order, so it runs on Colab, Kaggle, or locally.

## Methodology

1. **Preprocessing**
   - Numeric columns scaled with `StandardScaler`
   - Categorical columns one-hot encoded with `OneHotEncoder(drop='first')`
   - Combined with `ColumnTransformer` → **34 features**
   - 80/20 train/test split (`random_state=42`), with the preprocessor fit on the training set only to prevent data leakage
   - The same split is reused for both regression and classification
2. **Linear Regression**: baseline model with coefficient interpretation
3. **Gradient Descent**: manual batch implementation (lr=0.01, 1500 epochs) with loss curve, compared against scikit-learn
4. **Polynomial Regression**: degrees 1 and 2 (34 → 629 features)
5. **Lasso**: alpha sweep from 0.001 to 10, tracking non-zero coefficients
6. **ElasticNet**: `l1_ratio` sweep from 0.1 to 0.9 at alpha=0.1
7. **Logistic Regression**: pass/fail classifier with confusion matrix, precision, recall, and F1 (including manual verification)

## Results

### Regression (target: `exam_score`)

| Model | Test R² | RMSE |
|---|---|---|
| Linear Regression | 0.8755 | 4.6171 |
| Manual Gradient Descent | 0.6828 | 7.3687 |
| Polynomial (degree 2) | 0.8761 | – |
| Lasso (best, alpha=0.001) | 0.8755 | – |
| ElasticNet (best, l1_ratio=0.9) | 0.8686 | – |

Linear regression also reached MAE ≈ 3.98.

### Classification (target: `passed`)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.9122 | 0.9370 | 0.9537 | 0.9452 |

Confusion matrix on the 20,400 test rows: TP = 15,460, TN = 3,149, FP = 1,040, FN = 751.

Per-class F1: Pass 0.95, Fail 0.78.

## Key Findings

- **Strongest predictors** (both tasks): `previous_score`, low `teacher_quality`, low `motivation_level`, positive `peer_influence`, and `study_hours_per_week`. Attendance and learning disability have smaller effects in the classifier.
- **Linear is enough**: degree-2 polynomial features add only ~0.0006 R² (0.8755 → 0.8761) while growing features from 34 to 629, so the relationship is essentially linear.
- **Little overfitting**: train and test R² are nearly identical (0.8735 vs 0.8755).
- **Lasso** at alpha=0.001 matches linear regression and removes only 3 features (`school_type_Private`, `school_location_Suburban`, `school_location_Urban`), suggesting school type and location add little. Alpha ≥ 1 hurts performance, and alpha=10 shrinks every coefficient to zero.
- **Manual gradient descent** underperforms (R² 0.68 vs 0.88), meaning it had not fully converged after 1500 epochs at lr=0.01. More epochs or a higher learning rate should close the gap.
- **Classifier weakness**: the model finds failing students less reliably (recall 0.75) than passing ones (0.95), partly due to class imbalance.

## Possible Improvements

- Train gradient descent longer or tune the learning rate
- Use cross-validation and `GridSearchCV` for hyperparameters
- Handle class imbalance (class weights, SMOTE, threshold tuning)
- Try tree-based models (Random Forest, Gradient Boosting) and compare
- Add ROC-AUC and feature-importance plots

## Notes

- An earlier version one-hot encoded numeric columns, creating ~1,500 features (and ~1.1M after polynomial expansion) and crashing with out-of-memory. This was fixed by encoding only text columns.
