# Heart Disease Prediction Pipeline

Pipeline for early detection of heart disease. It integrates data cleaning, OCR-based medical value extraction, feature engineering, stratified dataset splitting, and a risk categorization system to prepare data and deliver explainable predictions for predictive modeling.

---

## 🔹 Features

- Cleaned and standardized datasets  
- OCR extraction from medical images (e.g., blood pressure, cholesterol values)  
- Engineered features (BMI calculation, age groups, risk scores)  
- Stratified train/validation/test splits (70% / 15% / 15%)  
- Comprehensive model evaluation (confusion matrix, ROC-AUC, statistical tests)  
- Risk Categorization System with calibrated thresholds  
- Model interpretability with SHAP explanations  
- Final prediction pipeline ready for deployment

---

## Tech Stack

- **Python 3.8+**  
- **Pandas, NumPy** – Data manipulation  
- **Matplotlib, Seaborn** – Data visualization  
- **Scikit-learn** – Machine learning models & evaluation  
- **TensorFlow (Keras)** – Neural network modeling  
- **SciKeras** – Keras + Scikit-learn wrapper  
- **Joblib** – Model serialization  
- **Tesseract OCR** – Text extraction from images  

---

## 🚀 Getting Started

### ✅ Prerequisites

Install dependencies:  
```bash
pip install -r requirements.txt
```

---

### ✅ Workflow

- Place raw data (CSV files and images) in `data/raw/`
- Execute the following in order:
  - **EDA** → `notebooks/02_dataset_exploration.ipynb`
  - **Data Cleaning** → `notebooks/03_data_cleaning.ipynb`
  - **OCR-based feature extraction** → `notebooks/04_OCR_pipeline.ipynb`
  - **Feature Engineering** → `notebooks/05_feature_engineering.ipynb`
  - **Data Splitting** → `notebooks/06_data_splitting_integrating.ipynb`
  - **Train optimized models** → `notebooks/08_train_models.ipynb`
  - **Perform cross-validation & ensemble methods** → `notebooks/09_crossval_ensemble.ipynb`
  - **Comprehensive Model Evaluation & Risk Categorization** → `notebooks/10_model_evaluation_and_risk.ipynb`
- Final prediction pipeline available in `scripts/pipeline.py`

---

## 🤝 Contributing 

- Fork the repository
- Create a feature branch
- Commit your changes
- Push and open a Pull Request

---

