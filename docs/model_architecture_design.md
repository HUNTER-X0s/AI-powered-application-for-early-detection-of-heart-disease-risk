# Model Architecture Design

## 2.1 Shared data spec (input/output)

**Inputs:** Cleaned tabular features  

- **Continuous:** `age`, `trestbps`, `chol`, `thalach/thalch`, `oldpeak`, …  
- **Categorical:** `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`  
- **Derived features (optional):** `risk_score`, `BMI`, other engineered interactions  

**Preprocessing:**  
- Missing values handled upstream by `clean_dataset`.  
- Categoricals → one-hot encoding via `encode_all_categoricals`.  
- Scaling: standardize numeric features for **LR / SVM / NN**; **RF** does not require scaling.  
- Train/val/test split stratified by target (and optionally by important covariates).  

**Output:**  
- **Option A (clinical screening):** Binary target — `y = (num > 0)`  
- **Option B (research / graded severity):** Multiclass target — `num ∈ {0,1,2,3,4}` (use macro-averaged metrics)  

---

## 2.2 Pipeline diagrams (Mermaid)

**Logistic Regression**

flowchart LR
  A[Cleaned DataFrame] --> B[One-Hot Encode Categoricals]
  B --> C[StandardScaler on Numerics]
  C --> D[Logistic Regression (class_weight='balanced')]
  D --> E[Calibrated Probabilities / Metrics]

**SVM (RBF)**
flowchart LR
  A[Cleaned DataFrame] --> B[One-Hot Encode]
  B --> C[StandardScaler]
  C --> D[SVC(kernel='rbf', C, gamma, class_weight)]
  D --> E[Platt Calibration (CalibratedClassifierCV)]
  E --> F[Metrics]

**Random Forest**
flowchart LR
  A[Cleaned DataFrame] --> B[Minimal Encoding for categoricals]
  B --> C[RandomForestClassifier(n_estimators, max_depth, class_weight)]
  C --> D[Feature Importances + Metrics]

  **Feed-Forward NN**
  flowchart LR
  A[Cleaned DataFrame] --> B[One-Hot Encode + Standardize]
  B --> C[Dense(d) -> ReLU -> Dropout -> Dense(d/2) -> ReLU -> Dropout]
  C --> D[Output: Sigmoid (binary) or Softmax (multiclass)]
  D --> E[Weighted Loss + Metrics]

## 2.3 Initial Hyperparameter Starting Points

### Logistic Regression (LR)
- `penalty = 'l2'`  
- `C = 1.0`  
- `solver = 'liblinear'` (binary) or `'lbfgs'` (multiclass)  
- `class_weight = 'balanced'`  
- `max_iter = 200`  

---

### SVM (RBF)
- `C ∈ {0.1, 1, 10}`  
- `gamma ∈ {'scale', 'auto'}`  
- `kernel = 'rbf'`  
- `class_weight = 'balanced'`  
- Use `CalibratedClassifierCV` (Platt scaling) for probabilities  

---

### Random Forest (RF)
- `n_estimators = 300`  
- `max_depth = None` (or try 6–12 to control variance)  
- `min_samples_leaf = 2–5`  
- `class_weight = 'balanced'`  
- Evaluate **feature importances** and **permutation importance**  

---

### Neural Network (NN)
- **Architecture:** 2–3 hidden layers (example: `64 → 32`)  
- **Dropout:** 0.2–0.5  
- **BatchNorm:** optional between layers  
- **Optimizer:** `Adam(lr=1e-3)`  
- **Weight decay (L2):** `1e-4`  
- **Loss:**  
  - `binary_crossentropy` (binary)  
  - `categorical_crossentropy` (multiclass) with sample/class weights if imbalance  

